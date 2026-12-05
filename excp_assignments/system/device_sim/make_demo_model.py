"""Build the on-device model stand-in: architecture L1 (Task 14: 4 conv blocks 16-32-64-128, GAP, Dense 128, two heads),
192-frame input, full-integer int8 TFLite.

*** The weights are RANDOM. *** No trained checkpoint exists in the repository (Sem 7 brief, section 7.2), so this file
only exercises the data path (shape, quantisation, latency, outputs). Its probabilities carry no clinical meaning.
Replace models/L1_192f_int8_untrained.tflite by the trained, quantised model when it exists - nothing else changes.

    python make_demo_model.py            # writes models/L1_192f_int8_untrained.tflite
"""
import os
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

L = tf.keras.layers
N_MELS, FRAMES = 128, 192
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "L1_192f_int8_untrained.tflite")


def build(widths=(16, 32, 64, 128), dense=128, head=64):
    inp = tf.keras.Input(shape=(N_MELS, FRAMES, 1))
    x = inp
    for i, w in enumerate(widths):
        x = L.Conv2D(w, 3, padding="same", activation="relu")(x)
        x = L.BatchNormalization()(x)
        if i < len(widths) - 1:
            x = L.MaxPooling2D(2)(x)
    x = L.GlobalAveragePooling2D()(x)
    shared = L.Dropout(0.5)(L.Dense(dense, activation="relu")(x))
    s = L.Dropout(0.3)(L.Dense(head, activation="relu")(shared))
    d = L.Dropout(0.3)(L.Dense(head, activation="relu")(shared))
    return tf.keras.Model(inp, [L.Dense(4, activation="softmax", name="sound")(s), L.Dense(7, activation="softmax", name="diagnosis")(d)])


def main():
    tf.keras.utils.set_random_seed(0)
    m = build()
    print("parameters:", m.count_params())

    def rep():
        rng = np.random.default_rng(0)
        for _ in range(30):
            yield [rng.standard_normal((1, N_MELS, FRAMES, 1)).astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    buf = conv.convert()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(buf)
    it = tf.lite.Interpreter(model_content=buf)
    it.allocate_tensors()
    i = it.get_input_details()[0]
    print(f"wrote {OUT}  {len(buf) / 1024:.1f} kB  input {i['shape']} {i['dtype'].__name__} scale {i['quantization'][0]:.5f} zp {i['quantization'][1]}")
    for o in it.get_output_details():
        print("  output", o["name"], o["shape"], o["dtype"].__name__)


if __name__ == "__main__":
    main()
