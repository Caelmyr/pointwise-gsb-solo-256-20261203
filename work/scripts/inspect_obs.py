#!/usr/bin/env python3
"""Inspect QuenchMap observation.json archives (read-only)."""
import json, sys, os

def main(path):
    d = json.load(open(path, "r", encoding="utf-8"))
    print("### FILE:", path)
    print("top-level keys:", sorted(d.keys()))
    for k in d:
        if k in ("gates", "pressure_taps", "members"):
            continue
        print(f"--- {k}:")
        print(json.dumps(d[k], ensure_ascii=False, indent=1)[:4000])
    gates = d.get("gates", [])
    print(f"--- gates n={len(gates)}")
    states = {}
    for g in gates:
        states.setdefault(g.get("state"), []).append(g)
    for s, gs in states.items():
        widths = sorted({round(g["stop_us"] - g["start_us"], 6) for g in gs})
        times = [g["time_s"] for g in gs]
        counters = [g["counter"] for g in gs]
        doses = sorted({g.get("dose") for g in gs})
        print(f"  state={s!r} ngates={len(gs)} t=[{min(times)},{max(times)}] "
              f"counter=[{min(counters)},{max(counters)}] widths_us={widths} doses={doses}")
        for g in gs:
            print("    ", json.dumps(g, ensure_ascii=False))
    taps = d.get("pressure_taps", [])
    print(f"--- pressure_taps n={len(taps)}")
    for t in taps:
        print("  ", json.dumps(t, ensure_ascii=False))

if __name__ == "__main__":
    main(sys.argv[1])
