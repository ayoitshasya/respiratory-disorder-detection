"""Re-run the PulmoScan Rev A analytical model (python/pulmoscan_sim.py) with the MEASURED model figures
from t14_model_validation.py instead of the 60 MMAC / 300 kB placeholders."""
import sys, json, io, contextlib
sys.path.insert(0, r"D:\LY_Project_hardware\python")
import pulmoscan_sim as S

meas = json.load(open(r"D:\respiratory-disorder-detection-main\excp_assignments\logs\t14_model_validation.json"))
cases = {
 "Rev A as documented (placeholder 60 MMAC, 300 kB arena)": dict(),
 "Measured model B (346.9 MMAC, 960 kB arena, 534.5 kB)": dict(model_mmac=meas["B 192f  (Rev A, adopted)"]["mmac"], tflm_arena_kb=meas["B 192f  (Rev A, adopted)"]["arena_peak_kb"], model_int8_kb=meas["B 192f  (Rev A, adopted)"]["tflite_int8_kb"]),
 "Candidate L1 width x0.5 (88.5 MMAC, 480 kB arena, 144 kB)": dict(model_mmac=meas["L1 192f width x0.5"]["mmac"], tflm_arena_kb=meas["L1 192f width x0.5"]["arena_peak_kb"], model_int8_kb=meas["L1 192f width x0.5"]["tflite_int8_kb"]),
}
res = {}
for name, kw in cases.items():
    p = S.Params(**kw)
    r = S.simulate(p)
    res[name] = r
    print("=" * 78); print(name)
    t = r["timing"] if "timing" in r else None
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("timing", "memory")})

# explicit throughput sweep for the measured model (the one number that is still an assumption)
print("\nThroughput sensitivity (window = 3.072 s, 50% overlap -> new window every 1.536 s)")
print(f"{'model':32s}{'MMAC':>8s}{'MMAC/s':>8s}{'t_infer[s]':>12s}{'duty@50%ovl':>13s}{'duty@0%ovl':>12s}")
rows = []
for nm, mm in (("B  (Rev A, adopted)", meas["B 192f  (Rev A, adopted)"]["mmac"]),
               ("L1 (width x0.5)", meas["L1 192f width x0.5"]["mmac"]),
               ("L2 (x0.5 + separable)", meas["L2 192f width x0.5, separable conv"]["mmac"])):
    for thr in (50, 100, 150, 250):
        t = mm / thr
        d50 = t / 1.536; d0 = t / 3.072
        rows.append((nm, mm, thr, t, d50, d0))
        print(f"{nm:32s}{mm:8.1f}{thr:8d}{t:12.2f}{d50*100:12.0f}%{d0*100:11.0f}%")
json.dump(rows, open(r"D:\respiratory-disorder-detection-main\excp_assignments\logs\t14_throughput_sweep.json", "w"))
