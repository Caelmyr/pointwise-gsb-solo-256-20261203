#!/usr/bin/env python3
"""Save native ordinary-calibration findings for the six hold receipt originals."""
import sys
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

from quenchmap import operations
from quenchmap.storage import Library
from quenchmap.native import parse_capture

IN = Path("/workspace/data/cascade-film-inputs")
LIBROOT = "/workspace/work/quenchmap-data"
HOLDS = ["hold-21", "hold-22", "hold-23", "hold-61", "hold-62", "hold-63"]

library = Library(LIBROOT)
catalog = library.catalog()
cap_by_title = {c["title"]: c for c in catalog["captures"]}

for name in HOLDS:
    raw = (IN / f"{name}.zip").read_bytes()
    cap = parse_capture(raw)
    cid = cap_by_title[name]["id"]
    options = {}
    label = f"普通校准 {name}（收件原档；train+witness 原样）"[:95]
    notes = ("收件原档自带普通 lifetime 校准（12 train 实表 + independent-52 witness）；"
             "该档 latch/check 的 tap-2 接收室压降审计见 cascade-film-audit 主单与 receipt_audit.json。")
    existing = library.known_preview("calibration", (cid,), options)
    if existing:
        library.save(existing, label, notes)
        print("reused", name, existing, flush=True)
        continue
    result = operations.measure("calibration", cap, options, None)
    meta = library.add_preview(result, (cid,))
    ident = meta["id"]
    library.save(ident, label, notes)
    wit = [r.get("absolute_independent_pressure_error_kpa") for r in result.summary.get("original_held_rows", [])]
    print("saved", name, ident, "witness_err=", wit, flush=True)

cat = library.catalog()
print("DONE captures", len(cat["captures"]), "saved", len(cat["saved"]))
