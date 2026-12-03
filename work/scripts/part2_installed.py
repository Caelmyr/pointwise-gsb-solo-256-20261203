"""Part 2: recompute absolute-pressure intervals from real installed-sampler
records (mix-21, mix-61), each with its own actual volumes, meter readback and
that record's own cell oxygen partial pressures. Opening estimates are NOT
carried over: each record's composition is independent within the physical scope.
"""
import sys
sys.path.insert(0, '/workspace/work/scripts')
import _bootstrap  # noqa: F401

import json
import os

import numpy as np

from part1_opening_scales import (
    INPUT_DIR, EXTRACT_DIR, OUT_DIR, CELLS, SCOPE, METER_BOUND,
    PO2_MEDIAN_BOUND, MAX_WIDTH, load_zip, cell_po2, meter_constraint,
    feasible_fraction_widths, pressure_interval,
)

INSTALLED = ['mix-21.zip', 'mix-61.zip']
# work-card: each new record's fractions are independent across the full scope.


def main():
    report = {}
    for name in INSTALLED:
        payload, capture, sha = load_zip(name)
        cells, _ = cell_po2(capture)
        obs = json.load(open(os.path.join(EXTRACT_DIR, name[:-4], 'observation.json')))
        meter = obs['manifold_meter']
        w, m, b = meter_constraint(meter)
        ext = feasible_fraction_widths(w, m, b)
        row = {'sha256': sha, 'meter': meter, 'actual_left_share_w': w,
               'feasible_fraction_ranges': ext, 'cells': {}}
        for cell, key in (('left', 'x_left'), ('right', 'x_right')):
            po2 = cells[cell]['median_po2_kpa']
            plo, phi = pressure_interval(po2, ext[key])
            row['cells'][cell] = {
                'po2_median_kpa': po2,
                'n_qualified': cells[cell]['n_qualified'],
                'fraction_interval': list(ext[key]),
                'absolute_interval_kpa': [plo, phi],
                'width_kpa': phi - plo,
                'within_9_kpa': bool(phi - plo <= MAX_WIDTH),
            }
        report[name] = row

    with open(os.path.join(OUT_DIR, 'part2_installed_intervals.json'), 'w') as handle:
        json.dump(report, handle, indent=2)

    print('=== Installed-sampler recomputed absolute intervals ===')
    for name, row in report.items():
        print(f'-- {name}  w={row["actual_left_share_w"]:.2f} m={row["meter"]["mixed_oxygen_fraction_readback"]}')
        print('   feasible fractions:', row['feasible_fraction_ranges'])
        for cell in CELLS:
            c = row['cells'][cell]
            print(f'   {cell:5s} pO2={c["po2_median_kpa"]:.4f}  '
                  f'P=[{c["absolute_interval_kpa"][0]:.3f}, {c["absolute_interval_kpa"][1]:.3f}] '
                  f'width={c["width_kpa"]:.3f} qualified={c["within_9_kpa"]}')
    common = {cell: all(report[n]['cells'][cell]['within_9_kpa'] for n in INSTALLED)
              for cell in CELLS}
    print('common signable across both installed records:', common)


if __name__ == '__main__':
    main()
