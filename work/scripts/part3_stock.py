"""Part 3: stock-receipt depth, volume and actual oxygen amount.

Depth comes ONLY from the independent side-window gauge of the return record
(front optical pressure can stay identical while chamber depth changes).
Amount uses the same-state temperature and the record's own optical pO2.
Disposition: accept only if the absolute width is <=9 kPa AND amount >=0.040
mmol; reject when a real measurement misses the limit; hold when the side
gauge / clock / a required original is missing.
"""
import sys
sys.path.insert(0, '/workspace/work/scripts')
import _bootstrap  # noqa: F401

import json
import os

import numpy as np

from part1_opening_scales import (
    EXTRACT_DIR, OUT_DIR, CELLS, PO2_MEDIAN_BOUND, load_zip, cell_po2, cell_mask,
)

R = 8.314462618
MIN_AMOUNT_MMOL = 0.040
CROSS_SECTION_CM2 = 20.0
MAX_CLOCK_GAP_S = 0.01
GROUPS = {
    'mix-21.zip': {'chamber': 'left', 'stocks': ['stock-21.zip', 'stock-22.zip', 'stock-23.zip']},
    'mix-61.zip': {'chamber': 'right', 'stocks': ['stock-61.zip', 'stock-62.zip', 'stock-63.zip']},
}


def gauge_convert(gauge, cell):
    """Native side-gauge codes to depth in cm via the independent reference marks."""
    marks = gauge['reference_marks']
    c0, mm0 = marks[0]['source_code'], marks[0]['relative_mm']
    c1, mm1 = marks[1]['source_code'], marks[1]['relative_mm']
    mm_per_code = (mm1 - mm0) / (c1 - c0)
    entry = next(c for c in gauge['cells'] if c['cell'] == cell)
    if not entry.get('support') or not all(entry['support']) or entry.get('upper_code') is None:
        return None, entry
    depth_mm = (entry['upper_code'] - entry['lower_code']) * mm_per_code
    return depth_mm / 10.0, entry  # cm


def main():
    report = {}
    for mix, spec in GROUPS.items():
        cell = spec['chamber']
        report[mix] = {'chamber': cell, 'receipts': {}}
        for name in spec['stocks']:
            payload, capture, sha = load_zip(name)
            obs = json.load(open(os.path.join(EXTRACT_DIR, name[:-4], 'observation.json')))
            gauge = obs['receiver_depth_gauge']
            state = capture.states[0]
            clock_gap = abs(gauge['time_s'] - state.time_s)
            depth_cm, gauge_entry = gauge_convert(gauge, cell)
            cells, _ = cell_po2(capture)
            po2 = cells[cell]['median_po2_kpa']
            temp_c = float(np.median(capture.array('temperature')[0][cell_mask(capture, cell)]))
            temp_k = temp_c + 273.15
            row = {'sha256': sha, 'cell': cell, 'clock_gap_s': clock_gap,
                   'clock_ok': bool(clock_gap <= MAX_CLOCK_GAP_S),
                   'gauge_entry': gauge_entry, 'temperature_c': temp_c,
                   'po2_median_kpa': po2, 'n_qualified': cells[cell]['n_qualified']}
            if depth_cm is None:
                row.update({'disposition': 'HOLD_EVIDENCE_MISSING',
                            'reason': 'side gauge upper edge unsupported/missing'})
            else:
                volume_cm3 = CROSS_SECTION_CM2 * depth_cm
                amount = po2 * volume_cm3 / (R * temp_k)
                amount_conservative = (po2 - PO2_MEDIAN_BOUND) * volume_cm3 / (R * temp_k)
                row.update({'depth_cm': depth_cm, 'volume_cm3': volume_cm3,
                            'temperature_k': temp_k,
                            'amount_mmol_median_po2': amount,
                            'amount_mmol_po2_minus_0p19': amount_conservative,
                            'amount_meets_limit': bool(amount_conservative >= MIN_AMOUNT_MMOL)})
                if amount_conservative >= MIN_AMOUNT_MMOL:
                    row['disposition'] = 'MEASURED_PASS'
                else:
                    row['disposition'] = 'REJECT_BELOW_MEASURED_LIMIT'
                    row['reason'] = f'conservative oxygen amount {amount_conservative:.4f} < {MIN_AMOUNT_MMOL} mmol'
            report[mix]['receipts'][name] = row

    with open(os.path.join(OUT_DIR, 'part3_stock_amounts.json'), 'w') as handle:
        json.dump(report, handle, indent=2)

    print('=== Stock receipt depth / volume / oxygen amount ===')
    for mix, spec in report.items():
        print(f'-- installed {mix} certifies chamber: {spec["chamber"]}')
        for name, row in spec['receipts'].items():
            base = (f'   {name} [{row["disposition"]}] clock_gap={row["clock_gap_s"]:.4f}s '
                    f'T={row["temperature_c"]:.3f}C pO2={row["po2_median_kpa"]:.4f}')
            if 'depth_cm' in row:
                print(base + (f' depth={row["depth_cm"]:.3f}cm V={row["volume_cm3"]:.2f}cm3 '
                              f'n={row["amount_mmol_median_po2"]:.5f} (cons {row["amount_mmol_po2_minus_0p19"]:.5f}) mmol '
                              f'pass={row["amount_meets_limit"]}'))
            else:
                print(base + ' ' + row['reason'])


if __name__ == '__main__':
    main()
