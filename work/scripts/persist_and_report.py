#!/usr/bin/env python3
"""Persist the QuenchMap work-order result into a real QuenchMap Library.

- Imports all ten original ZIPs as immutable captures (original bytes + sha256).
- Recomputes and SAVES the ordinary calibration, final-state absolute pressure
  and the app's native single-stage 'Pressure transient versus film lag' findings
  for the four run/plate originals (both work-card regions).
- Builds and SAVES one master 'cascade-film-audit' finding bound to the
  run-11/run-12 swap pair, carrying the full two-stage joint fit, both plates'
  capability results, every hold receipt audit and the adopt/swap decision.

Idempotent: re-running reuses existing recipe runs and saved labels.
"""
import sys, json, zipfile, hashlib
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np

from quenchmap import operations
from quenchmap.layers import Analysis, ENGINE
from quenchmap.storage import Library
from quenchmap.native import parse_capture

WS = Path("/workspace")
IN = WS / "data/cascade-film-inputs"
WORK = WS / "work"
OUT = WORK / "out"
LIBROOT = WORK / "quenchmap-data"

MAIN = ["run-11", "run-12", "plate-21", "plate-61"]
HOLDS = {"plate-21": ["hold-21", "hold-22", "hold-23"],
         "plate-61": ["hold-61", "hold-62", "hold-63"]}
REGION_BOX = {"left":  [10, 15, 18, 23],
              "right": [32, 15, 40, 23]}
REGION_POINT = {"left": [14, 19], "right": [36, 19]}

LABELS = {
    ("calibration", "run-11"): "普通校准 run-11 (lifetime; train 22/42/65/87 + witness 52)",
    ("calibration", "run-12"): "普通校准 run-12 (lifetime; train 22/42/65/87 + witness 52)",
    ("calibration", "plate-21"): "普通校准 plate-21 (d=0.80 装机原件)",
    ("calibration", "plate-61"): "普通校准 plate-61 (d=1.35 装机原件)",
    ("pressure", "run-11"): "普通绝对压力 step-12 run-11 (T/O2 实场)",
    ("pressure", "run-12"): "普通绝对压力 step-12 run-12 (T/O2 实场)",
    ("pressure", "plate-21"): "普通绝对压力 step-12 plate-21 (装机原件)",
    ("pressure", "plate-61"): "普通绝对压力 step-12 plate-61 (装机原件)",
}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_obs(name):
    with zipfile.ZipFile(IN / f"{name}.zip") as zf:
        return json.loads(zf.read("observation.json"))


def audit_receipt(name):
    """Strict retention-receipt check from one hold original archive."""
    doc = load_obs(name)
    taps = doc["pressure_taps"]
    target_col_row = [54, 28]  # work card original_probe_column_row = [column, row]
    rows = [t for t in taps if t.get("id") == "tap-2"]
    latch = [t for t in rows if t["state"] == "latch"]
    check = [t for t in rows if t["state"] == "check"]
    audit = {"archive": f"{name}.zip", "tap_id": "tap-2",
             "required_probe_column_row": target_col_row,
             "tap2_rows": [{"state": t["state"], "pixel_json_[col,row]": t["pixel"],
                            "absolute_kpa": t["absolute_kpa"], "time_s": t["time_s"],
                            "sd_kpa": t["sd_kpa"], "role": t["role"]} for t in rows]}
    problems = []
    if not latch:
        problems.append("缺 tap-2 latch（隔离起点）实表行")
    if not check:
        problems.append("缺 tap-2 check（0.60 s 后）实表行")
    pos_ok = all(t["pixel"] == target_col_row for t in rows) if rows else False
    if rows and not pos_ok:
        problems.append(f"tap-2 物理位置不是声明的 column-row {target_col_row}: {[t['pixel'] for t in rows]}")
    audit["same_gauge_and_position"] = bool(rows) and pos_ok and len({tuple(t["pixel"]) for t in rows}) == 1
    if latch and check:
        L, C = latch[0], check[0]
        dt = C["time_s"] - L["time_s"]
        drop = L["absolute_kpa"] - C["absolute_kpa"]
        clock_ok = abs(dt - 0.60) <= 0.01
        audit.update({"latch_abs_kpa": L["absolute_kpa"], "check_abs_kpa": C["absolute_kpa"],
                      "gauge_clock_interval_s": dt, "clock_within_tolerance_0.01": clock_ok,
                      "pressure_drop_kpa": drop,
                      "drop_within_2kpa": drop <= 2.0,
                      "both_real_values_present": True})
        if not clock_ok:
            problems.append(f"两档时钟间隔 {dt:.4f} s 不在 0.60±0.01")
        if drop > 2.0:
            verdict = "退回"
            reason = f"两实表值齐但压降 {drop:.3f} kPa > 2.0 kPa"
        elif not clock_ok:
            verdict = "存疑"
            reason = "时钟不合规，不能按本次隔离区间计降"
        else:
            verdict = "界内"
            reason = f"压降 {drop:.3f} kPa ≤ 2.0 kPa，时钟 {dt:.3f} s 合规，表位一致"
        audit["verdict"] = verdict
        audit["reason"] = reason
    else:
        audit.update({"both_real_values_present": False, "pressure_drop_kpa": None,
                      "verdict": "缺证", "reason": "；".join(problems)})
    audit["problems"] = problems
    return audit


def main():
    traces = json.loads((OUT / "traces.json").read_text(encoding="utf-8"))
    fit = json.loads((OUT / "cascade_fit.json").read_text(encoding="utf-8"))
    refined = json.loads((OUT / "cascade_refined.json").read_text(encoding="utf-8"))
    work_card = json.loads((IN / "work-card.json").read_text(encoding="utf-8"))
    wc_sha = sha256_file(IN / "work-card.json")

    library = Library(str(LIBROOT))
    catalog = library.catalog()
    print(f"Library at {LIBROOT}: {len(catalog['captures'])} captures, "
          f"{len(catalog['saved'])} saved before", flush=True)

    # ---- import all originals ----
    caps = {}
    for name in MAIN + [h for hs in HOLDS.values() for h in hs]:
        raw = (IN / f"{name}.zip").read_bytes()
        meta, added = library.add_capture(raw)
        cap = parse_capture(raw)
        caps[name] = {"meta": meta, "cap": cap, "sha": meta["sha256"]}
        print(f"capture {name:8s} id={meta['id']} added={added} sha={meta['sha256'][:16]}", flush=True)

    def save_operation(op, name, options, label, notes):
        cid = caps[name]["meta"]["id"]
        existing = library.known_preview(op, (cid,), options)
        if existing:
            ident = existing
            meta = library.save(ident, label, notes)  # idempotent if same label/notes
            print(f"  reused {op}/{name} -> {ident} stage={meta['status']}", flush=True)
            _, analysis, _ = library.result(ident)
            return ident, analysis
        result = operations.measure(op, caps[name]["cap"], options, None)
        saved_meta = library.add_preview(result, (cid,))
        ident = saved_meta["id"]
        meta = library.save(ident, label, notes)
        print(f"  saved {op}/{name} -> {ident}", flush=True)
        return ident, result

    finding_refs = []
    transient_lag = {}

    # ---- ordinary calibration (preserve/recompute the ordinary calibration) ----
    for name in MAIN:
        label = LABELS[("calibration", name)]
        notes = ("QuenchMap 普通 lifetime 校准：12 个 train 实表(22/42/65/87 kPa × 19/24/31°C) "
                 "拟合 c0+cT(T-24)+cO pO2+cTO(T-24)pO2；independent-52 为排除 witness。"
                 "原件 sha256 见 capture。")
        ident, analysis = save_operation("calibration", name, {}, label, notes)
        wit = analysis.summary.get("original_held_rows", [])
        errs = [r.get("absolute_independent_pressure_error_kpa") for r in wit]
        finding_refs.append({"operation": "calibration", "archive": name, "run_id": ident,
                             "witness_max_error_kpa": max([e for e in errs if e is not None], default=None)})

    # ---- ordinary absolute pressure at the final settled state step-12 ----
    for name in MAIN:
        label = LABELS[("pressure", name)]
        notes = ("step-12 末时点普通绝对压力图：实际时间门寿命 + 当帧独立温度/氧分场，"
                 "P=pO2/xO2，保留原 mask 与标定域。")
        ident, analysis = save_operation("pressure", name, {"state": "step-12"}, label, notes)
        finding_refs.append({"operation": "pressure", "archive": name, "run_id": ident,
                             "median_kpa": analysis.summary.get("absolute_pressure_median_kpa")})

    # ---- native single-stage film lag (recomputed as usual) for both regions ----
    master_layer_source = None
    for name in MAIN:
        for region in ["left", "right"]:
            opts = {"tap": "tap-1", "roi": REGION_BOX[region], "point": REGION_POINT[region]}
            label = f"单段膜时滞 transient {name} · {region} 隔段 ROI"[:95]
            notes = ("QuenchMap 原生 'Pressure transient versus film lag'：对 tap-1 实阶跃"
                     "（drive clock 1.10 s）单段一阶拟合该 ROI 光学压力；这是未做两段分离的"
                     "表观总滞后，与 cascade-film-audit 主单对照。")
            ident, analysis = save_operation("transient", name, opts, label, notes)
            st = analysis.summary.get("temporal_native_station") or {}
            lag = st.get("fitted_lag_s")
            rng = st.get("compatible_delay_range_s")
            transient_lag[f"{name}/{region}"] = {"run_id": ident, "fitted_lag_s": lag,
                                                 "compatible_range_s": rng,
                                                 "step_bracket_s": analysis.summary.get("actual_pressure_step_bracket_s"),
                                                 "plateaus_kpa": analysis.summary.get("raw_true_pressure_plateaus_kpa")}
            finding_refs.append({"operation": "transient", "archive": name, "region": region,
                                 "run_id": ident, "single_stage_lag_s": lag})
            if name == "plate-21" and region == "left":
                master_layer_source = analysis.layers

    # ---- receipt audits for all six hold archives ----
    receipts = {plate: [audit_receipt(h) for h in hs] for plate, hs in HOLDS.items()}
    (OUT / "receipt_audit.json").write_text(json.dumps(receipts, ensure_ascii=False, indent=1), encoding="utf-8")
    for plate, audits in receipts.items():
        for a in audits:
            print(f"receipt {a['archive']:12s} verdict={a['verdict']:4s} drop={a.get('pressure_drop_kpa')}", flush=True)

    # ---- assemble master cascade audit summary ----
    pair_L = fit["regions"]["left"]["joint_swap_pair"]
    pair_R = fit["regions"]["right"]["joint_swap_pair"]
    ref_L = refined["M1_per_region"]["left"]
    ref_R = refined["M1_per_region"]["right"]
    boot_L = refined["bootstrap_left_plate_film"]

    def bright(name, region):
        B = traces[name]["brightness_step12_42us"]
        b = B[region]
        return {
            "gate_counter": B["gate_counter"], "dose": B["dose"],
            "start_us": B["start_us"], "stop_us": B["stop_us"],
            "corrected_median_adu_dose_normalized": b["dose_norm"]["median"],
            "corrected_median_adu_flat_dark_only": b["flat_dark_only"]["median"],
            "gate_mask_dose_norm_median_adu": b["gate_mask_dose_norm_median"]["median"],
            "n_valid_roi": b["dose_norm"]["n_valid"],
            "gate_original_support_pixels_total": B["gate_original_support_pixels_total"],
        }

    plate_eval = {}
    for pname in ["plate-21", "plate-61"]:
        pj = fit["plates"][pname]["regions"]
        plate_eval[pname] = {
            "zip_sha256": caps[pname]["sha"],
            "relative_thickness": traces[pname]["relative_thickness"],
            "left": {
                "film_tau_from_pair_law_s": ref_L["plates"][pname]["b_s"],
                "film_tau_own_trace_fixed_gas_s": pj["left"]["with_pair_gas_fixed"]["b_film_s"],
                "k_implied_from_own_trace_s": pj["left"]["with_pair_gas_fixed"]["k_implied_b_over_d2_s"],
                "plate_alone_free_a_s": pj["left"]["plate_alone_free_ab"]["a_s"],
                "plate_alone_free_b_s": pj["left"]["plate_alone_free_ab"]["b_s"],
                "bootstrap_ci95_s": [boot_L[f"plate{'21' if pname=='plate-21' else '61'}_b_left_s"]["q025"],
                                     boot_L[f"plate{'21' if pname=='plate-21' else '61'}_b_left_s"]["q975"]],
                "pass_max_0p145": ref_L["plates"][pname]["b_s"] <= 0.145,
            },
            "right": {
                "film_tau_from_pair_law_s": ref_R["plates"][pname]["b_s"],
                "film_tau_own_trace_fixed_gas_s": pj["right"]["with_pair_gas_fixed"]["b_film_s"],
                "brightness_step12_42us": bright(pname, "right"),
                "brightness_left_region_reference": bright(pname, "left"),
                "pass_min_800_adu": bright(pname, "right")["corrected_median_adu_dose_normalized"] >= 800,
            },
        }

    adopted_receipt = next(a for a in receipts["plate-21"] if a["archive"] == "hold-21.zip")
    alt_receipt = next(a for a in receipts["plate-61"] if a["archive"] == "hold-61.zip")

    master_summary = {
        "title": "两段级联 Pressure transient vs film lag · 换膜对读 · 选板与收件复核",
        "work_order": {
            "work_card": "data/cascade-film-inputs/work-card.json",
            "work_card_sha256": wc_sha,
            "fixture": work_card["fixture"],
            "law": work_card["cascade"]["law"],
            "conditions": work_card["cascade"]["conditions"],
            "step_epoch_source": work_card["cascade"]["step_time_source"],
            "thickness_source": work_card["cascade"]["film_thickness_source"],
            "state_schedule": "step-0..step-12 medians over valid native sites per region",
            "regions": work_card["local_regions"],
        },
        "clock": {"native_clock": "bench-clock-a", "upstream_step_s": 1.1,
                  "note": "上游实表 tap-1 @ pixel[col3,row31] 与相机 state 时钟同一台钟；tap 行时钟=state+0.0011 s"},
        "originals": {name: {"zip": f"{name}.zip", "sha256": caps[name]["sha"], "capture_id": caps[name]["meta"]["id"],
                              "role": ("swap-pair run (d=%s)" % traces[name]["relative_thickness"]) if name in MAIN[:2]
                              else ("install plate original (d=%s)" % traces[name]["relative_thickness"]) if name in MAIN[2:]
                              else f"retention receipt archive for {('plate-21' if name.startswith('hold-2') else 'plate-61')}"}
                      for name in caps},
        "cascade_result": {
            "pair_run11_run12_per_region": {
                "left": {k: v for k, v in pair_L.items()},
                "right": {k: v for k, v in pair_R.items()},
            },
            "all_four_originals_joint_refinement": {
                "left": {k: v for k, v in ref_L.items() if k != "plates"},
                "right": {k: v for k, v in ref_R.items() if k != "plates"},
                "recovered_round_constants": {"left_gas_a_s": 0.10, "left_unit_film_k_s": 0.17,
                                              "right_gas_a_s": 0.14, "right_unit_film_k_s": 0.25},
            },
            "how_slow": {
                "left_compartment_gas_tau_s": {"pair": pair_L["a_gas_s"], "all_four": ref_L["a_s"], "adopted_round": 0.10},
                "right_compartment_gas_tau_s": {"pair": pair_R["a_gas_s"], "all_four": ref_R["a_s"], "adopted_round": 0.14},
                "film_tau_table_s": {
                    "run-11 d=1.00 left/right": [round(pair_L["b_run11_d1.0_s"], 4), round(pair_R["b_run11_d1.0_s"], 4)],
                    "run-12 d=1.50 left/right": [round(pair_L["b_run12_d1.5_s"], 4), round(pair_R["b_run12_d1.5_s"], 4)],
                    "plate-21 d=0.80 left/right": [round(ref_L["plates"]["plate-21"]["b_s"], 4), round(ref_R["plates"]["plate-21"]["b_s"], 4)],
                    "plate-61 d=1.35 left/right": [round(ref_L["plates"]["plate-61"]["b_s"], 4), round(ref_R["plates"]["plate-61"]["b_s"], 4)],
                },
                "interpretation": ("两处慢一拍都是两段串联：隔段真气压先以 a≈0.10 s(左)/0.14 s(右) 跟随上游 1.10 s 阶跃，"
                                   "膜再以 b=k_zone*d^2 跟随当地气压；膜段在厚板上占主导。"),
            },
            "single_trip_interchangeability": {
                "correlation_a_b_range": [min(fit["single_runs"][n]["regions"][r]["free_ab_fit"]["corr_ab"]
                                              for n in MAIN for r in ("left", "right")),
                                          max(fit["single_runs"][n]["regions"][r]["free_ab_fit"]["corr_ab"]
                                              for n in MAIN for r in ("left", "right"))],
                "examples": {
                    "plate-61_right_alone": fit["single_runs"]["plate-61"]["regions"]["right"]["free_ab_fit"],
                    "run-11_left_alone": fit["single_runs"]["run-11"]["regions"]["left"]["free_ab_fit"],
                },
                "cannot_assign_to_film_from_one_trip": (
                    "单趟 13 个时点上 a 与 b 强相关(相关系数约 -0.90..-0.997)，"
                    "例如 plate-61 右区单趟自由拟合给出 a=0.452/b=0.143（把慢尾归给气路、膜很快），"
                    "而换膜对读+厚度平方律给出 a_R≈0.14、b≈0.46（气路快、厚膜慢），两者 RMSE 几乎相同。"
                    "因此任何单趟的表观单段滞后（含 QuenchMap transient 单 τ 结果）都不能把滞后单独归给膜；"
                    "只有 run-11/run-12 同气路换膜(d 1.0 vs 1.5, b 比 2.25)且 a 不随膜变，才把 a_zone 与 k_zone 分开；"
                    "四块板(d=0.8/1.0/1.35/1.5)联合精修与各板自有迹线固定 a 拟合的 k 互相印证。"),
            },
        },
        "plate_capability": plate_eval,
        "decision": {
            "one_mount_position": 1,
            "both_plates_each_do_one_use": True,
            "plate21": {"can_left_fast": plate_eval["plate-21"]["left"]["pass_max_0p145"],
                        "can_right_settle_sheet": plate_eval["plate-21"]["right"]["pass_min_800_adu"],
                        "numbers": {"left_film_tau_s": plate_eval["plate-21"]["left"]["film_tau_from_pair_law_s"],
                                    "right_42us_median_adu": plate_eval["plate-21"]["right"]["brightness_step12_42us"]["corrected_median_adu_dose_normalized"]}},
            "plate61": {"can_left_fast": plate_eval["plate-61"]["left"]["pass_max_0p145"],
                        "can_right_settle_sheet": plate_eval["plate-61"]["right"]["pass_min_800_adu"],
                        "numbers": {"left_film_tau_s": plate_eval["plate-61"]["left"]["film_tau_from_pair_law_s"],
                                    "right_42us_median_adu": plate_eval["plate-61"]["right"]["brightness_step12_42us"]["corrected_median_adu_dose_normalized"]}},
            "adopted_plate": "plate-21.zip",
            "adopted_use": "left fast-transient short-jump tracking (left region rows[15,23) cols[10,18))",
            "adopted_receipt_archive": "hold-21.zip",
            "adoption_rationale": (
                "两块实板无一能同时满足两项硬指标：plate-21 左膜 τ≈0.109 s≤0.145（P bootstrap=1.0）但右区 step-12 "
                "42 µs 门校正中位仅≈698–701 ADU<800，不能留右侧稳压读单；plate-61 右区≈1402–1406 ADU≥800 但左膜 "
                "τ≈0.310 s>0.145（P=0），不能跟短跳变。本班任务主线是上游跳变后的瞬态/膜滞诊断且仅一个整片位，"
                "故采用唯一满足短跳变硬指标的 plate-21 承担左侧快速跟踪用途；右侧稳压读单在该装机下按规则不留。"
                "plate-61 作为右侧稳压合格备用板完整留档，旧单重开可换装机与收件。"),
            "alternative_compliant_chain": {"plate": "plate-61.zip", "use": "right settled-pressure reading sheet",
                                             "receipt": "hold-61.zip",
                                             "receipt_drop_kpa": alt_receipt["pressure_drop_kpa"],
                                             "receipt_verdict": alt_receipt["verdict"]},
        },
        "retention_receipts": receipts,
        "adopted_receipt_decision": {
            "archive": "hold-21.zip",
            "same_gauge_tap2": adopted_receipt["same_gauge_and_position"],
            "same_physical_position_column_row": [54, 28],
            "latch_abs_kpa": adopted_receipt["latch_abs_kpa"],
            "check_abs_kpa": adopted_receipt["check_abs_kpa"],
            "interval_s": adopted_receipt["gauge_clock_interval_s"],
            "drop_kpa": adopted_receipt["pressure_drop_kpa"],
            "rule": "两实表值齐且压降>2 kPa 退回；压降界内且采用项仍有证才收",
            "verdict": "收（analyst 复核通过；待第二人领用签字）" if adopted_receipt["pressure_drop_kpa"] <= 2.0
                       and plate_eval["plate-21"]["left"]["pass_max_0p145"] else "退回",
            "other_returns_note": ("hold-22 同表同位但 check 档压降≈5.13 kPa>2 → 该回件退回；"
                                   "hold-23 缺 tap-2 check 实表 → 缺证指出，已按本次原证改读 hold-21。"
                                   "plate-61 组对称：hold-61 界内(≈0.34 kPa)、hold-62 泄漏(≈5.09)、hold-63 缺 check。"),
        },
        "second_person_signoff": {
            "role": "领用签字人（另一人；本单不代签）",
            "recheck_items": [
                "重核 adopted use：plate-21.zip 原件 sha256 与库内一致；用其自有厚度 0.8、bench-clock-a 上游 1.10 s 实钟与原门复算左区膜 τ≈0.109 s ≤ 0.145 s",
                "重核实光量：plate-21 step-12 counter 对应 start=42 µs 门、右区本地 dark/flat+dose 校正中位≈698 ADU（<800，故该板不用于右侧读单）",
                "确认独立接收室保压：hold-21.zip 同一 tap-2、同一物理位 column-row[54,28]，latch 68.0081 kPa@4.0011 s 与 check 67.6323 kPa@4.6011 s，Δt=0.6000 s，压降 0.3758 kPa ≤ 2.0",
                "知悉光学窗看的是上游试验片：plate-21 采用项合格不代表接收室合格；接收结论仅来自 hold-21 tap-2 两档实表",
                "如改选 plate-61+右侧：改用 hold-61（压降 0.3358 kPa）并按 plate-61 原件重算，hold-62 退回、hold-63 缺证",
            ],
            "signatory": None, "signed_at": None, "decision": None,
        },
        "standard_recomputations": {"findings": finding_refs, "native_single_stage_lag": transient_lag},
        "acquisition_provenance": [caps["run-11"]["cap"].public(), caps["run-12"]["cap"].public()],
        "artifacts": {
            "traces_json": str(OUT / "traces.json"),
            "cascade_fit_json": str(OUT / "cascade_fit.json"),
            "cascade_refined_json": str(OUT / "cascade_refined.json"),
            "receipt_audit_json": str(OUT / "receipt_audit.json"),
        },
    }

    master_options = {
        "work_card": "data/cascade-film-inputs/work-card.json",
        "step_epoch_s": 1.1, "clock": "bench-clock-a",
        "regions": {"left": REGION_BOX["left"], "right": REGION_BOX["right"]},
        "adopted_plate": "plate-21.zip", "adopted_use": "left-fast-transient",
        "adopted_receipt": "hold-21.zip",
        "left_max_film_tau_s": 0.145, "right_min_median_adu": 800,
        "right_gate": {"state": "step-12", "start_us": 42.0},
        "receipt": {"tap": "tap-2", "probe_column_row": [54, 28], "interval_s": 0.60,
                    "clock_tolerance_s": 0.01, "max_drop_kpa": 2.0},
        "swap_alternative": {"plate": "plate-61.zip", "receipt": "hold-61.zip"},
    }

    master = Analysis(
        operation="cascade-film-audit",
        version=ENGINE,
        input_hashes=(caps["run-11"]["sha"], caps["run-12"]["sha"]),
        options=master_options,
        summary=master_summary,
        layers=tuple(master_layer_source or ()),
    )
    mcid = (caps["run-11"]["meta"]["id"], caps["run-12"]["meta"]["id"])
    from quenchmap.storage import recipe_id
    master_identity = recipe_id("cascade-film-audit",
                               (caps["run-11"]["sha"], caps["run-12"]["sha"]), master_options)
    # Replace any prior master packet so the enriched summary (provenance etc.) is frozen.
    with library.connect(writing=True) as db:
        db.execute("DELETE FROM run WHERE id=?", (master_identity,))
    pm = library.add_preview(master, mcid)
    master_id = pm["id"]
    assert master_id == master_identity, (master_id, master_identity)
    library.save(master_id, "Save finding · 两段级联换膜对读 + plate-21 左用 + hold-21 收件",
                 "主审计单：a_L≈0.10/a_R≈0.14 s；k_L≈0.17/k_R≈0.25 s；plate-21 左膜≈0.109 s 合格、右光≈698<800；"
                 "plate-61 右光≈1402 合格、左膜≈0.31 超；采用 plate-21+左+hold-21(压降0.376)收，待第二人签字。")
    print("master saved", master_id, flush=True)

    # export portable master pack + manifest
    (OUT / "cascade-film-audit.pack.zip").write_bytes(master.pack())
    _, saved_master, _ = library.result(master_id)
    (OUT / "master_finding_manifest.json").write_text(
        json.dumps({"run_id": master_id, "browser": saved_master.browser(),
                    "saved_meta": library.catalog()["saved"] and
                    [r for r in library.catalog()["saved"] if r["id"] == master_id][0]},
                   ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    cat = library.catalog()
    print(f"DONE. library now has {len(cat['captures'])} captures and {len(cat['saved'])} saved findings")
    for r in cat["saved"]:
        print("  SAVED", r["id"], r["operation"], "|", r["label"])
    (OUT / "persist_summary.json").write_text(json.dumps(
        {"master_run_id": master_id, "finding_refs": finding_refs, "transient_lag": transient_lag,
         "receipts": receipts, "library_root": str(LIBROOT)}, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")


if __name__ == "__main__":
    main()
