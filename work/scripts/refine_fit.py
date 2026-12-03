#!/usr/bin/env python3
"""Refined joint cascade estimates over ALL four installation/pair originals
(run-11 d=1.0, run-12 d=1.5, plate-21 d=0.8, plate-61 d=1.35), per region,
using the thickness^2 film law and tap-1 plateaus. Compares model variants and
bootstrap uncertainty for the plate film constants against the 0.145 s cap.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from scipy.optimize import least_squares

T = Path("/workspace/work/out/traces.json")
OUT = Path("/workspace/work/out/cascade_refined.json")
T0 = 1.1
A_LO, A_HI = 0.03, 0.7
K_LO, K_HI = 0.04, 0.9
NAMES = ["run-11", "run-12", "plate-21", "plate-61"]


def frac(x, a, b):
    x = np.maximum(np.asarray(x, float), 0.0)
    if abs(a - b) < 1e-10:
        return 1 - np.exp(-x / a) * (1 + x / a)
    return 1 - (a * np.exp(-x / a) - b * np.exp(-x / b)) / (a - b)


def series(rec, region):
    ts = np.array([r["state_time_s"] for r in rec["step_series"]], float)
    ys = np.array([r[region]["median_kpa"] for r in rec["step_series"]], float)
    rows = rec["upstream_tap1_step"]
    pre = np.median([r["pressure_kpa"] for r in rows if r["time_s"] < T0])
    post = np.median([r["pressure_kpa"] for r in rows if r["time_s"] > T0])
    return ts, ys, pre, post


def build_data(recs, region):
    D = []
    for name in NAMES:
        rec = recs[name]
        t, y, p0, p1 = series(rec, region)
        D.append(dict(name=name, d=rec["relative_thickness"], t=t, y=y, p0=p0, p1=p1, x=t - T0))
    return D


def fit_per_region(D):
    """M1: independent (a, k) for this region; b_i = k*d_i^2 for all four plates."""
    def resid(th):
        a, k = th
        out = []
        for d in D:
            yhat = d["p0"] + (d["p1"] - d["p0"]) * frac(d["x"], a, k * d["d"] ** 2)
            out.append(yhat - d["y"])
        return np.concatenate(out)
    best = None
    for s in [(0.1, 0.2), (0.06, 0.12), (0.2, 0.4), (0.3, 0.6), (0.12, 0.25), (0.08, 0.18)]:
        r = least_squares(resid, s, bounds=([A_LO, K_LO], [A_HI, K_HI]), max_nfev=60000)
        if best is None or r.cost < best.cost:
            best = r
    a, k = best.x
    n = sum(len(d["y"]) for d in D)
    rmse = float(np.sqrt(np.mean(best.fun ** 2)))
    J = best.jac
    cov = np.linalg.inv(J.T @ J) * max(1.0, 2 * best.cost / max(n - 2, 1))
    se = np.sqrt(np.diag(cov)); corr = cov[0, 1] / (se[0] * se[1])
    fits = {}
    for d in D:
        b = k * d["d"] ** 2
        yhat = d["p0"] + (d["p1"] - d["p0"]) * frac(d["x"], a, b)
        fits[d["name"]] = {"d": d["d"], "b_s": float(b), "rmse": float(np.sqrt(np.mean((yhat - d["y"]) ** 2))),
                           "yhat": yhat.tolist()}
    return {"a_s": float(a), "k_s": float(k), "se_a": float(se[0]), "se_k": float(se[1]),
            "corr_a_k": float(corr), "rmse_all_kpa": rmse, "n_points": n, "plates": fits}


def fit_common_a(Dleft, Dright):
    """M2: one shared gas a; per-region kL, kR."""
    def resid(th):
        a, kL, kR = th
        out = []
        for d in Dleft:
            yhat = d["p0"] + (d["p1"] - d["p0"]) * frac(d["x"], a, kL * d["d"] ** 2)
            out.append(yhat - d["y"])
        for d in Dright:
            yhat = d["p0"] + (d["p1"] - d["p0"]) * frac(d["x"], a, kR * d["d"] ** 2)
            out.append(yhat - d["y"])
        return np.concatenate(out)
    best = None
    for s in [(0.12, 0.17, 0.25), (0.08, 0.12, 0.2), (0.2, 0.3, 0.5)]:
        r = least_squares(resid, s, bounds=([A_LO, K_LO, K_LO], [A_HI, K_HI, K_HI]), max_nfev=60000)
        if best is None or r.cost < best.cost:
            best = r
    a, kL, kR = best.x
    return {"a_common_s": float(a), "k_left_s": float(kL), "k_right_s": float(kR),
            "rmse_all_kpa": float(np.sqrt(np.mean(best.fun ** 2))),
            "b_plate21_left": float(kL * 0.8 ** 2), "b_plate61_left": float(kL * 1.35 ** 2),
            "b_plate21_right": float(kR * 0.8 ** 2), "b_plate61_right": float(kR * 1.35 ** 2)}


def bootstrap_plate_b(D, a_hat, k_hat, region, B=400, seed=25605):
    """Residual bootstrap of the joint (a,k) fit; report plate film b CIs."""
    rng = np.random.default_rng(seed)
    # residuals per point from the M1 fit
    resid_all = []
    for d in D:
        b = k_hat * d["d"] ** 2
        yhat = d["p0"] + (d["p1"] - d["p0"]) * frac(d["x"], a_hat, b)
        resid_all.append(d["y"] - yhat)
    b21, b61 = [], []
    for _ in range(B):
        yboot = []
        for d, res in zip(D, resid_all):
            yboot.append(d["y"] + rng.choice(res, size=len(res), replace=True))
        def rfn(th):
            a, k = th; out = []
            for d, yb in zip(D, yboot):
                yhat = d["p0"] + (d["p1"] - d["p0"]) * frac(d["x"], a, k * d["d"] ** 2)
                out.append(yhat - yb)
            return np.concatenate(out)
        try:
            r = least_squares(rfn, [a_hat, k_hat],
                              bounds=([A_LO, K_LO], [A_HI, K_HI]), method="trf", max_nfev=20000)
            a, k = r.x
            b21.append(k * 0.8 ** 2); b61.append(k * 1.35 ** 2)
        except Exception:
            pass
    b21 = np.array(b21); b61 = np.array(b61)
    return {
        "B_ok": int(len(b21)),
        "plate21_b_left_s": {"median": float(np.median(b21)), "q025": float(np.quantile(b21, .025)),
                             "q975": float(np.quantile(b21, .975)), "max": float(b21.max()),
                             "prob_le_0.145": float(np.mean(b21 <= 0.145))},
        "plate61_b_left_s": {"median": float(np.median(b61)), "q025": float(np.quantile(b61, .025)),
                             "q975": float(np.quantile(b61, .975)), "min": float(b61.min()),
                             "prob_le_0.145": float(np.mean(b61 <= 0.145))},
    }


def main():
    recs = json.loads(T.read_text(encoding="utf-8"))
    DL = build_data(recs, "left"); DR = build_data(recs, "right")
    m1L = fit_per_region(DL); m1R = fit_per_region(DR)
    m2 = fit_common_a(DL, DR)
    bootL = bootstrap_plate_b(DL, m1L["a_s"], m1L["k_s"], "left")
    bootR = bootstrap_plate_b(DR, m1R["a_s"], m1R["k_s"], "right", seed=25606)
    report = {"M1_per_region": {"left": m1L, "right": m1R},
              "M2_common_a": m2,
              "bootstrap_left_plate_film": bootL,
              "bootstrap_right_plate_film": bootR,
              "criterion_left_max_b_s": 0.145,
              "criterion_right_min_adu": 800}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("M1 LEFT ", json.dumps({k: v for k, v in m1L.items() if k != "plates"}, ensure_ascii=False))
    print("  plates:", {n: round(v["b_s"], 4) for n, v in m1L["plates"].items()})
    print("M1 RIGHT", json.dumps({k: v for k, v in m1R.items() if k != "plates"}, ensure_ascii=False))
    print("  plates:", {n: round(v["b_s"], 4) for n, v in m1R["plates"].items()})
    print("M2 common-a:", json.dumps(m2, ensure_ascii=False))
    print("BOOT left plate21:", json.dumps(bootL["plate21_b_left_s"]))
    print("BOOT left plate61:", json.dumps(bootL["plate61_b_left_s"]))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
