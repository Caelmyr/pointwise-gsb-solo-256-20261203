#!/usr/bin/env python3
"""Extract ordinary per-state pressure medians (left/right regions) and the
step-12 42-us-start gate corrected median ADU for every original ZIP.

Uses the QuenchMap package's own native parser, dark/flat camera correction,
lifetime decay fit, gauge calibration and temperature/oxygen pressure inversion.
Read-only with respect to the input ZIPs (paths passed as arguments).
"""
import sys, json, hashlib
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np

from quenchmap import native as qm_native
from quenchmap import detector, calibration, pressure

INPUT_DIR = Path("/workspace/data/cascade-film-inputs")
OUT = Path("/workspace/work/out/traces.json")

# work-card local regions: native zero-based rows/cols, upper endpoint excluded
REGIONS = {
    "left":  {"rows": (15, 23), "cols": (10, 18)},
    "right": {"rows": (15, 23), "cols": (32, 40)},
}
STEP_STATES = [f"step-{k}" for k in range(13)]
BRIGHT_STATE = "step-12"
BRIGHT_START_US = 42.0


def zip_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def region_mask(shape, spec):
    m = np.zeros(shape, dtype=bool)
    r0, r1 = spec["rows"]; c0, c1 = spec["cols"]
    m[r0:r1, c0:c1] = True
    return m


def brightness_metric(cap, cam, state_key, start_us, region_masks):
    """Corrected median ADU of the gate opening at start_us in state_key.

    Basis (work card): native same-archive dark/flat correction and the gate's
    actual recorded dose normalization; the gate's own original support mask is
    preserved by detector.observe's validity flags.
    """
    gate_index = None
    for i, g in enumerate(cap.gates):
        if g.state == state_key and abs(g.start_us - start_us) < 1e-9:
            gate_index = i
            gate = g
            break
    if gate_index is None:
        return {"found": False}
    sig = detector.observe(cap, cam, gate_index, "gates")
    raw = sig.raw.astype(float)
    dark = cam.dark
    gain = cam.gain
    dose = gate.dose
    # variants for audit
    corrected_dose = sig.value                      # (raw-dark)/(gain*dose), valid only
    corrected_nodose = (raw - dark) / gain          # flat+dark corrected, no dose divide
    dark_sub = raw - dark                           # dark subtracted only
    gate_support = cap.support("gates")[gate_index]
    res = {
        "found": True,
        "gate_counter": gate.counter,
        "gate_index": gate_index,
        "start_us": gate.start_us, "stop_us": gate.stop_us,
        "width_us": gate.width_us, "dose": dose,
        "gate_original_support_pixels_total": int(gate_support.sum()),
        "camera_valid_pixels_total": int(sig.valid.sum()),
    }
    for rname, mask in region_masks.items():
        roi_support = gate_support & mask
        roi_valid = sig.valid & mask
        out = {}
        for label, arr in (("dose_norm", corrected_dose),
                           ("flat_dark_only", corrected_nodose),
                           ("dark_sub_only", dark_sub)):
            vals = arr[roi_valid] if label == "dose_norm" else arr[roi_valid]
            out[label] = {
                "n_valid": int(roi_valid.sum()),
                "median": float(np.median(vals)) if vals.size else None,
                "mean": float(np.mean(vals)) if vals.size else None,
                "p10": float(np.percentile(vals, 10)) if vals.size else None,
                "p90": float(np.percentile(vals, 90)) if vals.size else None,
            }
        # median over the gate's own original mask inside ROI (no detector validity filtering),
        # using the same corrected+dose-normalized signal where finite
        raw_med_mask = roi_support
        v = corrected_nodose[raw_med_mask] / dose
        out["gate_mask_dose_norm_median"] = {
            "n": int(raw_med_mask.sum()),
            "median": float(np.median(v)) if v.size else None,
        }
        res[rname] = out
    return res


def process(name):
    path = INPUT_DIR / f"{name}.zip"
    raw = path.read_bytes()
    zsha = hashlib.sha256(raw).hexdigest()
    cap = qm_native.parse_capture(raw)
    print(f"[{name}] parsed title={cap.title} shape={cap.shape} zip_sha={zsha[:16]} "
          f"thickness={cap.info and ''}" , flush=True)
    thickness = None
    # thickness lives in observation.json; re-read via the parsed document is not retained,
    # so read the zip json directly here.
    with __import__("zipfile").ZipFile(path) as zf:
        doc = json.loads(zf.read("observation.json"))
    thickness = doc["independent_film_gauge"]["relative_thickness"]
    step_t = doc["drive_clock"]["upstream_step_s"]
    clock = doc["drive_clock"].get("native_clock")

    options = {}
    cam = detector.calibrate(cap, options)
    model = calibration.calibrate(cap, options, "lifetime")
    wit = []
    for row in model.rerun:
        wit.append({"state": row["state"], "tap_pressure_kpa": row["absolute_kpa"],
                    "predicted_pressure_kpa": row.get("predicted_pressure_kpa"),
                    "error_kpa": row.get("absolute_independent_pressure_error_kpa"),
                    "temperature_c": row["independent_temperature_c"],
                    "oxygen_fraction": row["independent_oxygen_fraction"]})
    print(f"[{name}] calibration coeffs={np.round(model.coefficients,6).tolist()} "
          f"max_train_resid={model.max_residual:.5f} witness={json.dumps(wit)}", flush=True)

    masks = {rn: region_mask(cap.shape, spec) for rn, spec in REGIONS.items()}

    series = []
    for k in range(13):
        key = STEP_STATES[k]
        idx, state = cap.state(key)
        out = pressure.derive(cap, cam, cap, model, options, state=key)
        row = {"state": key, "state_time_s": float(state.time_s),
               "temperature_time_s": state.temperature_time_s,
               "oxygen_time_s": state.oxygen_time_s}
        for rn, mask in masks.items():
            sel = out.valid & mask
            vals = out.absolute_kpa[sel]
            row[rn] = {
                "n_valid": int(sel.sum()),
                "median_kpa": float(np.median(vals)) if vals.size else None,
                "mean_kpa": float(np.mean(vals)) if vals.size else None,
                "sd_kpa_median": float(np.median(out.total_sd[sel])) if sel.size else None,
                "median_response_rate_per_us": float(np.median(out.response.values[sel])) if sel.size else None,
                "median_temperature_c": float(np.median(out.thermal_input[sel])) if sel.size else None,
                "median_oxygen_fraction": float(np.median(out.oxygen_fraction[sel])) if sel.size else None,
            }
        series.append(row)
        print(f"  {key:8s} t={state.time_s:<6} "
              f"L med={row['left']['median_kpa']:.3f} (n={row['left']['n_valid']}) "
              f"R med={row['right']['median_kpa']:.3f} (n={row['right']['n_valid']})", flush=True)

    bright = brightness_metric(cap, cam, BRIGHT_STATE, BRIGHT_START_US, masks)
    print(f"[{name}] brightness: "
          f"left={bright.get('left',{}).get('dose_norm',{}).get('median')} "
          f"right={bright.get('right',{}).get('dose_norm',{}).get('median')}", flush=True)

    # upstream tap-1 monitor rows for step states (physical inlet gauge)
    upstream = []
    for t in cap.taps:
        if t.name == "tap-1" and t.role == "monitor" and t.state in STEP_STATES:
            upstream.append({"state": t.state, "time_s": t.time_s,
                             "pressure_kpa": t.pressure_kpa, "pixel_col_row": [t.pixel[0], t.pixel[1]]})
    upstream.sort(key=lambda r: r["time_s"])

    return {
        "name": name,
        "zip_path": str(path),
        "zip_sha256": zsha,
        "capture_id": "cap-" + zsha[:28],
        "title": cap.title,
        "shape": list(cap.shape),
        "relative_thickness": thickness,
        "drive_clock": {"native_clock": clock, "upstream_step_s": step_t},
        "calibration": {
            "method": model.method,
            "coefficients": model.coefficients.tolist(),
            "coefficient_covariance": model.covariance.tolist(),
            "max_training_optical_residual": model.max_residual,
            "condition": model.condition,
            "physical_domain": list(model.physical_bounds),
            "held_rows": wit,
            "training_rows_count": len(model.training),
        },
        "step_series": series,
        "upstream_tap1_step": upstream,
        "brightness_step12_42us": bright,
    }


def main():
    names = ["run-11", "run-12", "plate-21", "plate-61",
             "hold-21", "hold-22", "hold-23", "hold-61", "hold-62", "hold-63"]
    results = {}
    for name in names:
        results[name] = process(name)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
