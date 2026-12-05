"""
Task 14 - software proof of concept #2: can the Rev A model actually run on the ESP32-S3?

Rebuilds the exact architecture of scripts/train_multitask.py (4 conv blocks 32-64-128-256,
GAP, Dense256, two heads) at a chosen number of time frames, then measures:
  * parameter count            (Brief s.8 says 522,763)
  * multiply-accumulates (MAC) per classification   (pulmoscan_sim.py ASSUMES 60 MMAC)
  * activation tensor sizes -> TFLite-Micro arena   (pulmoscan_sim.py ASSUMES 300 kB)
  * int8 TFLite flatbuffer size
  * host-CPU latency of the int8 model (sanity only - NOT ESP32 timing)
Random weights are used: size / MAC / shape results do not depend on trained values.
"""
import os, sys, json, time
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import tensorflow as tf

L = tf.keras.layers
N_MELS = 128


def build_model(frames, widths=(32, 64, 128, 256), dense=256, head=128, separable=False):
    inp = tf.keras.Input(shape=(N_MELS, frames, 1))
    x = inp
    for i, w in enumerate(widths):
        if separable and i > 0:
            x = L.SeparableConv2D(w, 3, padding="same", activation="relu")(x)
        else:
            x = L.Conv2D(w, 3, padding="same", activation="relu")(x)
        x = L.BatchNormalization()(x)
        if i < len(widths) - 1:
            x = L.MaxPooling2D(2)(x)
    x = L.GlobalAveragePooling2D()(x)
    shared = L.Dense(dense, activation="relu")(x)
    shared = L.Dropout(0.5)(shared)
    s = L.Dense(head, activation="relu")(shared); s = L.Dropout(0.3)(s)
    so = L.Dense(4, activation="softmax", name="sound")(s)
    d = L.Dense(head, activation="relu")(shared); d = L.Dropout(0.3)(d)
    do = L.Dense(7, activation="softmax", name="diagnosis")(d)
    return tf.keras.Model(inp, [so, do])


def layer_stats(model):
    """MACs and int8 activation bytes per layer (BatchNorm folds into conv at export)."""
    rows, total_mac = [], 0
    for ly in model.layers:
        out = ly.output.shape if not isinstance(ly.output, list) else ly.output[0].shape
        out = tuple(int(v) for v in out[1:] if v is not None)
        mac = 0
        if isinstance(ly, L.Conv2D) and not isinstance(ly, L.SeparableConv2D):
            kh, kw = ly.kernel_size; cin = ly.input.shape[-1]
            mac = out[0] * out[1] * out[2] * kh * kw * cin
        elif isinstance(ly, L.SeparableConv2D):
            kh, kw = ly.kernel_size; cin = ly.input.shape[-1]
            mac = out[0] * out[1] * cin * kh * kw + out[0] * out[1] * out[2] * cin
        elif isinstance(ly, L.Dense):
            mac = int(ly.input.shape[-1]) * out[-1]
        total_mac += mac
        rows.append(dict(name=ly.name, kind=type(ly).__name__, out=out,
                         act_kb=float(np.prod(out)) / 1024.0, mmac=mac / 1e6))
    return rows, total_mac


def arena_estimate(rows, in_shape):
    """Naive peak = max over layers of (input tensor + output tensor) at int8; BN/ReLU fused."""
    prev = float(np.prod(in_shape)) / 1024.0
    peak, where = 0.0, ""
    for r in rows:
        if r["kind"] in ("InputLayer", "BatchNormalization", "Dropout"):
            continue
        need = prev + r["act_kb"]
        if need > peak:
            peak, where = need, r["name"]
        prev = r["act_kb"]
    return peak, where


def tflite_int8(model, frames):
    def rep():
        rng = np.random.default_rng(0)
        for _ in range(20):
            yield [rng.standard_normal((1, N_MELS, frames, 1)).astype(np.float32)]
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def host_latency(buf, frames, n=15):
    it = tf.lite.Interpreter(model_content=buf, num_threads=1)
    it.allocate_tensors()
    d = it.get_input_details()[0]
    x = np.random.default_rng(1).integers(-128, 127, size=d["shape"]).astype(np.int8)
    it.set_tensor(d["index"], x); it.invoke()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); it.set_tensor(d["index"], x); it.invoke(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1000.0


def run(tag, frames, **kw):
    m = build_model(frames, **kw)
    rows, mac = layer_stats(m)
    peak, where = arena_estimate(rows, (N_MELS, frames, 1))
    buf = tflite_int8(m, frames)
    lat = host_latency(buf, frames)
    res = dict(tag=tag, frames=frames, params=int(m.count_params()),
               mmac=mac / 1e6, tflite_int8_kb=len(buf) / 1024.0,
               arena_peak_kb=peak, arena_layer=where, host_ms=lat, layers=rows)
    return res, buf


if __name__ == "__main__":
    out = {}
    variants = [
        ("A  63f  (Sem6 reference)", 63, {}),
        ("B 192f  (Rev A, adopted)", 192, {}),
        ("L1 192f width x0.5", 192, dict(widths=(16, 32, 64, 128), dense=128, head=64)),
        ("L2 192f width x0.5, separable conv", 192, dict(widths=(16, 32, 64, 128), dense=128, head=64, separable=True)),
        ("L3 192f width x0.25", 192, dict(widths=(8, 16, 32, 64), dense=64, head=32)),
    ]
    for tag, fr, kw in variants:
        print(f"... {tag}", flush=True)
        r, buf = run(tag, fr, **kw)
        out[tag] = r
        print(f"    params={r['params']:,}  MMAC={r['mmac']:.1f}  int8={r['tflite_int8_kb']:.1f} kB  "
              f"arena~{r['arena_peak_kb']:.0f} kB @{r['arena_layer']}  host={r['host_ms']:.1f} ms", flush=True)
        if tag.startswith("B "):
            open(os.path.join(os.path.dirname(__file__), "..", "logs", "model_B_192f_int8.tflite"), "wb").write(buf)
    with open(os.path.join(os.path.dirname(__file__), "..", "logs", "t14_model_validation.json"), "w") as f:
        json.dump(out, f, indent=1)
