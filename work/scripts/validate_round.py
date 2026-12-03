#!/usr/bin/env python3
"""Validate the recovered round cascade constants against the extracted traces."""
import sys, json
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np

t = json.loads(Path("/workspace/work/out/traces.json").read_text(encoding="utf-8"))
T0 = 1.1

def frac(x, a, b):
    x = np.maximum(np.asarray(x, float), 0.0)
    return 1 - (a*np.exp(-x/a) - b*np.exp(-x/b))/(a-b)

round_const = {"left": (0.10, 0.17), "right": (0.14, 0.25)}
for region, (a, k) in round_const.items():
    print(f"=== {region}: a_gas={a} s, k_unit_film={k} s ===")
    allres = []
    for name in ["run-11", "run-12", "plate-21", "plate-61"]:
        rec = t[name]; d = rec["relative_thickness"]
        ts = np.array([r["state_time_s"] for r in rec["step_series"]])
        y = np.array([r[region]["median_kpa"] for r in rec["step_series"]])
        rows = rec["upstream_tap1_step"]
        p0 = np.median([r["pressure_kpa"] for r in rows if r["time_s"] < T0])
        p1 = np.median([r["pressure_kpa"] for r in rows if r["time_s"] > T0])
        yhat = p0 + (p1-p0)*frac(ts-T0, a, k*d*d)
        res = y-yhat
        allres.append(res)
        print(f"  {name:8s} d={d:<4} b_film={k*d*d:.4f} p0={p0:.2f} p1={p1:.2f} "
              f"rmse={np.sqrt(np.mean(res**2)):.3f} max|err|={np.max(np.abs(res)):.2f}")
    allres = np.concatenate(allres)
    print(f"  OVERALL rmse={np.sqrt(np.mean(allres**2)):.3f} kPa over {allres.size} points")

print("\nplate-21 LEFT adopted chain detail (a=0.10, k=0.17, d=0.80, b=0.1088):")
rec = t["plate-21"]; region = "left"
ts = np.array([r["state_time_s"] for r in rec["step_series"]])
y = np.array([r[region]["median_kpa"] for r in rec["step_series"]])
rows = rec["upstream_tap1_step"]
p0 = np.median([r["pressure_kpa"] for r in rows if r["time_s"] < T0])
p1 = np.median([r["pressure_kpa"] for r in rows if r["time_s"] > T0])
yhat = p0 + (p1-p0)*frac(ts-T0, 0.10, 0.17*0.8**2)
for i, (tt, yy, yh) in enumerate(zip(ts, y, yhat)):
    print(f"  step-{i:<2d} t={tt:.2f} x={tt-T0:+.2f} obs={yy:6.2f} model={yh:6.2f} resid={yy-yh:+.2f}")
