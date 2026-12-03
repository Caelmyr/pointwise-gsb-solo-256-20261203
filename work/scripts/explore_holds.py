#!/usr/bin/env python3
"""Explore hold/receipt archives: states, taps, array shapes, pair diffs."""
import json, sys, hashlib
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np

BASE = Path("/workspace/work/extract")

def load(name):
    d = json.load(open(BASE/name/"observation.json", encoding="utf-8"))
    return d

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]

for name in ["hold-21","hold-22","hold-23","hold-61","hold-62","hold-63"]:
    d = load(name)
    print("="*100)
    print(name, "title=", d.get("title"), "visit=", d.get("visit"), "thickness=",
          d["independent_film_gauge"]["relative_thickness"])
    print("states:")
    for s in d["states"]:
        print(f"  {s['id']:16s} time={s['time_s']:<8} label={s['label']}")
    print("taps:")
    for t in d["pressure_taps"]:
        print(f"  id={t['id']:6s} state={t['state']:16s} pixel(row,col)={t['pixel']} "
              f"P={t['absolute_kpa']:.4f} sd={t['sd_kpa']} t={t['time_s']} role={t['role']}")
    g = d["gates"]
    print("gate states:", sorted({x['state'] for x in g}))
    # array shapes
    for fam in ["gates","dark","flat","red","reference","temperature","oxygen"]:
        p = BASE/name/"original"/f"{fam}.npy"
        a = np.load(p, mmap_mode="r")
        print(f"  array {fam:12s} shape={a.shape} dtype={a.dtype}")

print("="*100)
print("DIFF hold-21 vs hold-22 observation.json:")
a = (BASE/"hold-21"/"observation.json").read_text()
b = (BASE/"hold-22"/"observation.json").read_text()
print("json identical:", a == b, "len", len(a), len(b))
if a != b:
    ja, jb = json.loads(a), json.loads(b)
    for k in set(ja)|set(jb):
        if ja.get(k) != jb.get(k):
            print("  differing key:", k)
            if k in ("pressure_taps","gates","states","members"):
                print("   A:", json.dumps(ja.get(k), ensure_ascii=False)[:1500])
                print("   B:", json.dumps(jb.get(k), ensure_ascii=False)[:1500])
            else:
                print("   A:", ja.get(k), " B:", jb.get(k))
print("DIFF hold-61 vs hold-62 observation.json identical:",
      (BASE/"hold-61"/"observation.json").read_text() == (BASE/"hold-62"/"observation.json").read_text())
