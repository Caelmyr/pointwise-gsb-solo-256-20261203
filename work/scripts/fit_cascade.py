#!/usr/bin/env python3
"""Two-stage cascade fit per work-card law:

    a * dPgas/dt   = Pup - Pgas
    b * dPopt/dt   = Pgas - Popt,   b = k * d^2

Times are the same-file camera state clocks; the inlet step epoch is
observation.json drive_clock.upstream_step_s (1.1 s, bench-clock-a).
Observations are per-state medians over valid native sites in each work-card
region (already produced by extract_traces.py with the QuenchMap ordinary
lifetime+calibration+T/O2 pressure pipeline).

We fit:
  * each single archive/region alone with free (a,b)  -> shows the a/b ridge;
  * the run-11(d=1.0)+run-12(d=1.5) swap pair jointly, per region, with the
    shared gas constant a_region and the thickness^2 film law;
  * global variants (shared k across regions vs k per region);
  * plate-21/plate-61 own traces with the pair gas constant fixed, recovering
    each plate's actual film constant from its own thickness/clock/gates.
"""
import sys, json
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np
from scipy.optimize import least_squares, differential_evolution

OUT_T = Path("/workspace/work/out/traces.json")
OUT_F = Path("/workspace/work/out/cascade_fit.json")

T0 = 1.1
P_PRE_NOM = 36.0
P_POST_NOM = 68.0
A_BOUNDS = (0.03, 0.7)
K_BOUNDS = (0.04, 0.9)


def cascade_fraction(x, a, b):
    """Normalized optical step response o in [0,1] of the series cascade.

    Stage1 gas tau=a driven by a step; stage2 film tau=b driven by gas.
    Handles a==b (double pole) and negative/zero age.
    """
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    if abs(a - b) < 1e-9:
        return 1.0 - np.exp(-x / a) * (1.0 + x / a)
    return 1.0 - (a * np.exp(-x / a) - b * np.exp(-x / b)) / (a - b)


def trace_xy(rec, region):
    series = rec["step_series"]
    t = np.array([row["state_time_s"] for row in series], dtype=float)
    y = np.array([row[region]["median_kpa"] for row in series], dtype=float)
    return t, y


def tap_plateaus(rec):
    """Robust pre/post inlet plateaus from the physical tap-1 monitor rows."""
    rows = rec["upstream_tap1_step"]
    pre = np.array([r["pressure_kpa"] for r in rows if r["time_s"] < T0])
    post = np.array([r["pressure_kpa"] for r in rows if r["time_s"] > T0])
    return float(np.median(pre)), float(np.median(post)), pre, post


def fit_two_params(t, y, p0, p1, a0=0.12, b0=0.25, a_bounds=A_BOUNDS,
                   b_bounds=(0.02, 2.5), include_pre=True):
    """Fit cascade (a,b) plus optional tiny level offsets fixed to gauge plateaus."""
    x = t - T0
    base = np.where(t < T0, p0, p1)  # not used directly; model uses step form
    # observation model: yhat = p0 + (p1-p0)*cascade_fraction(x,a,b)
    def resid(theta):
        a, b = theta
        yhat = p0 + (p1 - p0) * cascade_fraction(x, a, b)
        return yhat - y
    best = None
    starts = [(a0, b0), (0.05, 0.1), (0.2, 0.4), (0.4, 0.8), (0.08, 0.6), (0.3, 0.15)]
    for s in starts:
        try:
            r = least_squares(resid, s, bounds=([a_bounds[0], b_bounds[0]],
                                                [a_bounds[1], b_bounds[1]]),
                              method="trf", max_nfev=20000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    a, b = best.x
    rmse = float(np.sqrt(np.mean(best.fun ** 2)))
    # approximate covariance / correlation from Jacobian
    J = best.jac
    try:
        cov = np.linalg.inv(J.T @ J) * max(1.0, best.cost * 2 / max(len(y) - 2, 1))
        se = np.sqrt(np.diag(cov))
        corr = cov / np.outer(se, se)
    except np.linalg.LinAlgError:
        se = [np.nan, np.nan]; corr = np.full((2, 2), np.nan)
    yhat = p0 + (p1 - p0) * cascade_fraction(x, a, b)
    return {"a_s": float(a), "b_s": float(b), "rmse_kpa": rmse,
            "se_a": float(se[0]), "se_b": float(se[1]),
            "corr_ab": float(corr[0, 1]),
            "yhat": yhat.tolist(), "resid": (yhat - y).tolist()}


def fit_joint_pair(recs, region, share_k_across_regions, other_region_recs=None):
    """Joint fit over run-11 (d=1.0) and run-12 (d=1.5) for one region.

    Parameters: a_region and k (unit-thickness film coefficient). b_run = k*d^2.
    If share_k_across_regions is False this function fits k for this region only.
    Returns fit dict.
    """
    r11, r12 = recs["run-11"], recs["run-12"]
    d11 = r11["relative_thickness"]; d12 = r12["relative_thickness"]
    t11, y11 = trace_xy(r11, region)
    t12, y12 = trace_xy(r12, region)
    p0_11, p1_11, _, _ = tap_plateaus(r11)
    p0_12, p1_12, _, _ = tap_plateaus(r12)
    x11 = t11 - T0; x12 = t12 - T0

    def predict(theta):
        a, k = theta
        b11 = k * d11 ** 2; b12 = k * d12 ** 2
        yhat11 = p0_11 + (p1_11 - p0_11) * cascade_fraction(x11, a, b11)
        yhat12 = p0_12 + (p1_12 - p0_12) * cascade_fraction(x12, a, b12)
        return yhat11, yhat12, b11, b12

    def resid(theta):
        yhat11, yhat12, _, _ = predict(theta)
        return np.concatenate([yhat11 - y11, yhat12 - y12])

    best = None
    for s in [(0.12, 0.18), (0.05, 0.1), (0.3, 0.5), (0.2, 0.25), (0.5, 0.8), (0.08, 0.4)]:
        r = least_squares(resid, s, bounds=([A_BOUNDS[0], K_BOUNDS[0]],
                                             [A_BOUNDS[1], K_BOUNDS[1]]),
                          method="trf", max_nfev=40000)
        if best is None or r.cost < best.cost:
            best = r
    a, k = best.x
    yhat11, yhat12, b11, b12 = predict((a, k))
    n = len(y11) + len(y12)
    rmse = float(np.sqrt(np.mean(best.fun ** 2)))
    J = best.jac
    try:
        cov = np.linalg.inv(J.T @ J) * max(1.0, 2 * best.cost / max(n - 2, 1))
        se = np.sqrt(np.diag(cov)); corr = cov / np.outer(se, se)
    except np.linalg.LinAlgError:
        se = [np.nan, np.nan]; corr = np.full((2, 2), np.nan)
    return {
        "region": region, "a_gas_s": float(a), "k_unit_film_s": float(k),
        "b_run11_d1.0_s": float(b11), "b_run12_d1.5_s": float(b12),
        "rmse_kpa": rmse, "se_a": float(se[0]), "se_k": float(se[1]),
        "corr_a_k": float(corr[0, 1]),
        "plateaus": {"run11": [p0_11, p1_11], "run12": [p0_12, p1_12]},
        "fit_run11": {"yhat": yhat11.tolist(), "resid": (yhat11 - y11).tolist()},
        "fit_run12": {"yhat": yhat12.tolist(), "resid": (yhat12 - y12).tolist()},
    }


def fit_plate_with_fixed_a(rec, region, a_fixed, k_guess=0.2):
    """Fit this plate's own film b with gas constant fixed to the pair value;
    also fit the thickness-law k = b/d^2."""
    t, y = trace_xy(rec, region)
    p0, p1, _, _ = tap_plateaus(rec)
    x = t - T0
    d = rec["relative_thickness"]

    def resid_b(b):
        yhat = p0 + (p1 - p0) * cascade_fraction(x, a_fixed, float(b[0]))
        return yhat - y
    best = None
    for b0 in [k_guess * d ** 2, 0.05, 0.15, 0.3, 0.6, 1.0]:
        r = least_squares(resid_b, [b0], bounds=([0.01], [2.5]), method="trf")
        if best is None or r.cost < best.cost:
            best = r
    b = float(best.x[0])
    yhat = p0 + (p1 - p0) * cascade_fraction(x, a_fixed, b)
    rmse = float(np.sqrt(np.mean(best.fun ** 2)))
    return {"name": rec["name"], "region": region, "thickness": d,
            "a_fixed_s": float(a_fixed), "b_film_s": b,
            "k_implied_b_over_d2_s": b / d ** 2,
            "rmse_kpa": rmse, "yhat": yhat.tolist(), "resid": (yhat - y).tolist(),
            "plateaus": [p0, p1]}


def profile_single_ridge(rec, region):
    """Profile the single-run two-stage fit: for fixed a grid, optimize b;
    report the cost ridge to document a/b interchangeability."""
    t, y = trace_xy(rec, region)
    p0, p1, _, _ = tap_plateaus(rec)
    x = t - T0
    grid_a = np.geomspace(0.03, 0.7, 15)
    rows = []
    for a in grid_a:
        def resid(bb):
            return p0 + (p1 - p0) * cascade_fraction(x, a, float(bb[0])) - y
        r = least_squares(resid, [0.2], bounds=([0.01], [2.5]), method="trf")
        rows.append({"a": float(a), "b": float(r.x[0]), "rmse": float(np.sqrt(np.mean(r.fun ** 2)))})
    best = min(rows, key=lambda r: r["rmse"])
    return {"ridge": rows, "best": best}


def main():
    recs = json.loads(OUT_T.read_text(encoding="utf-8"))
    report = {"t0_s": T0, "nominal_levels_kpa": [P_PRE_NOM, P_POST_NOM],
              "regions": {}, "single_runs": {}, "plates": {}}

    # ---- 1) single-run free two-param fits (interchangeability evidence) ----
    for name in ["run-11", "run-12", "plate-21", "plate-61"]:
        rec = recs[name]
        report["single_runs"][name] = {"thickness": rec["relative_thickness"], "regions": {}}
        for region in ["left", "right"]:
            t, y = trace_xy(rec, region)
            p0, p1, pre, post = tap_plateaus(rec)
            fit = fit_two_params(t, y, p0, p1)
            ridge = profile_single_ridge(rec, region)
            report["single_runs"][name]["regions"][region] = {
                "p0_tap_median_kpa": p0, "p1_tap_median_kpa": p1,
                "pre_tap_values": pre.tolist(), "post_tap_median": p1,
                "free_ab_fit": {k: v for k, v in fit.items() if k not in ("yhat", "resid")},
                "ridge_best": ridge["best"],
                "ridge": ridge["ridge"],
                "observed_median_kpa": y.tolist(),
                "state_times_s": t.tolist(),
            }
            print(f"[single] {name} {region:5s} d={rec['relative_thickness']}: "
                  f"a={fit['a_s']:.4f} b={fit['b_s']:.4f} rmse={fit['rmse_kpa']:.3f} "
                  f"corr(a,b)={fit['corr_ab']:.3f}", flush=True)

    # ---- 2) joint swap pair per region (a shared across run-11/12; b=k d^2) ----
    for region in ["left", "right"]:
        joint = fit_joint_pair(recs, region, share_k_across_regions=True)
        report["regions"][region] = {"joint_swap_pair": {k: v for k, v in joint.items()
                                                        if k not in ("fit_run11", "fit_run12")},
                                     "fit_run11": joint["fit_run11"],
                                     "fit_run12": joint["fit_run12"]}
        print(f"[joint ] {region:5s}: a_gas={joint['a_gas_s']:.4f} k={joint['k_unit_film_s']:.4f} "
              f"b11={joint['b_run11_d1.0_s']:.4f} b12={joint['b_run12_d1.5_s']:.4f} "
              f"rmse={joint['rmse_kpa']:.3f} corr={joint['corr_a_k']:.3f}", flush=True)

    # ---- 3) global model: a_L,a_R + one shared k over all four pair traces ----
    # built by a dedicated 3-param least squares
    def global_resid(theta):
        aL, aR, k = theta
        out = []
        for name, region, a in [("run-11", "left", aL), ("run-12", "left", aL),
                                 ("run-11", "right", aR), ("run-12", "right", aR)]:
            rec = recs[name]; d = rec["relative_thickness"]
            t, y = trace_xy(rec, region)
            p0, p1, _, _ = tap_plateaus(rec)
            out.append(p0 + (p1 - p0) * cascade_fraction(t - T0, a, k * d ** 2) - y)
        return np.concatenate(out)
    best = None
    for s in [(0.1, 0.25, 0.2), (0.05, 0.1, 0.1), (0.3, 0.5, 0.5), (0.08, 0.3, 0.3)]:
        r = least_squares(global_resid, s,
                          bounds=([A_BOUNDS[0], A_BOUNDS[0], K_BOUNDS[0]],
                                  [A_BOUNDS[1], A_BOUNDS[1], K_BOUNDS[1]]), max_nfev=40000)
        if best is None or r.cost < best.cost:
            best = r
    aL, aR, kglob = best.x
    report["global_shared_k"] = {"a_left_s": float(aL), "a_right_s": float(aR),
                                 "k_unit_film_s": float(kglob),
                                 "b_run11": float(kglob * 1.0 ** 2),
                                 "b_run12": float(kglob * 1.5 ** 2),
                                 "rmse_kpa": float(np.sqrt(np.mean(best.fun ** 2)))}
    print(f"[global] aL={aL:.4f} aR={aR:.4f} k={kglob:.4f} rmse={np.sqrt(np.mean(best.fun**2)):.3f}", flush=True)

    # ---- 4) plates evaluated with pair gas constants (own thickness/clock/gates) ----
    for pname in ["plate-21", "plate-61"]:
        rec = recs[pname]
        report["plates"][pname] = {"thickness": rec["relative_thickness"],
                                   "brightness_right_42us_dose_norm_median_addu":
                                       rec["brightness_step12_42us"]["right"]["dose_norm"]["median"],
                                   "brightness_left_42us_dose_norm_median_addu":
                                       rec["brightness_step12_42us"]["left"]["dose_norm"]["median"],
                                   "regions": {}}
        for region in ["left", "right"]:
            a_fixed = report["regions"][region]["joint_swap_pair"]["a_gas_s"]
            pf = fit_plate_with_fixed_a(rec, region, a_fixed)
            # also free two-param fit on the plate alone
            t, y = trace_xy(rec, region)
            p0, p1, _, _ = tap_plateaus(rec)
            free = fit_two_params(t, y, p0, p1,
                                 b_bounds=(0.02, 2.5))
            report["plates"][pname]["regions"][region] = {
                "with_pair_gas_fixed": {k: v for k, v in pf.items() if k not in ("yhat", "resid")},
                "plate_alone_free_ab": {k: v for k, v in free.items() if k not in ("yhat", "resid")},
            }
            print(f"[plate] {pname} {region:5s} d={rec['relative_thickness']}: "
                  f"b_fixedA={pf['b_film_s']:.4f} (k_implied={pf['k_implied_b_over_d2_s']:.4f}) "
                  f"rmse={pf['rmse_kpa']:.3f} | alone a={free['a_s']:.4f} b={free['b_s']:.4f}", flush=True)

    OUT_F.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", OUT_F)


if __name__ == "__main__":
    main()
