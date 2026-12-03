"""Part 4: persist findings through the workbench's real Save-finding path.

Uses storage.Library.add_capture -> operations.measure('partial') ->
Library.add_preview -> Library.save, identical to the web API flow. Each
finding freezes the original archive hash, exact numeric layers, the actual
volume allocation (options) and a work-card certificate (notes).
"""
import sys
sys.path.insert(0, '/workspace/work/scripts')
import _bootstrap  # noqa: F401

import json
import os

from quenchmap import storage, operations

from part1_opening_scales import (
    OUT_DIR, load_zip, meter_constraint,
)

DATA = '/workspace/work/quenchmap-data'
ROI = {'left': [10, 15, 18, 23], 'right': [36, 15, 44, 23]}

# (chain label, chamber, commissioning capture, passing stock capture)
CHAINS = [
    ('chain-A_left', 'left', 'mix-21.zip', 'stock-21.zip'),
    ('chain-B_right', 'right', 'mix-61.zip', 'stock-61.zip'),
]


def main():
    lib = storage.Library(DATA)
    part2 = json.load(open(os.path.join(OUT_DIR, 'part2_installed_intervals.json')))
    part3 = json.load(open(os.path.join(OUT_DIR, 'part3_stock_amounts.json')))
    saved = []
    for label, cell, mix_zip, stock_zip in CHAINS:
        for role, zip_name in (('commissioning', mix_zip), ('receipt', stock_zip)):
            payload, capture, sha = load_zip(zip_name)
            lib.add_capture(payload)
            cap_id = storage.capture_id(capture)
            obs = json.load(open(os.path.join(
                '/workspace/work/extract', zip_name[:-4], 'observation.json')))
            w, m, b = meter_constraint(obs['manifold_meter'])
            options = {
                'state': 'measurement',
                'roi': ROI[cell],
                'work_card': 'pooled-oxygen-inputs/work-card.json',
                'pooled_actual_left_share_w': w,
                'pooled_meter_readback': m,
                'pooled_fraction_bound': b,
                'physical_fraction_scope': [0.11, 0.26],
                'po2_median_abs_uncertainty_kpa': 0.19,
                'max_certified_absolute_interval_width_kpa': 9.0,
                'signed_chamber': cell,
                'record_role': role,
            }
            result = operations.measure('partial', capture, options)
            meta = lib.add_preview(result, [cap_id])
            p2 = part2[mix_zip]['cells'][cell]
            cert = {
                'chain': label, 'chamber': cell, 'role': role,
                'archive': zip_name, 'sha256': sha,
                'actual_left_share_w': w, 'meter_readback': m,
                'po2_median_kpa': result.summary['oxygen_pressure_median_kpa'],
                'absolute_interval_kpa': p2['absolute_interval_kpa'],
                'width_kpa': p2['width_kpa'], 'within_9_kpa': p2['within_9_kpa'],
            }
            if role == 'receipt':
                p3 = part3[mix_zip]['receipts'][stock_zip]
                cert.update({'depth_cm': p3['depth_cm'], 'volume_cm3': p3['volume_cm3'],
                             'temperature_c': p3['temperature_c'],
                             'amount_mmol_conservative': p3['amount_mmol_po2_minus_0p19'],
                             'amount_meets_0p040': p3['amount_meets_limit'],
                             'disposition': p3['disposition']})
            # Full certificate is persisted locally; keep the frozen note
            # inside the workbench's 400-char limit (full hash in capture row).
            rnd = lambda v, n=4: round(float(v), n)
            compact = {
                'chain': label, 'cell': cell, 'role': role,
                'archive': zip_name, 'sha16': sha[:16],
                'w': w, 'm': m, 'b': b,
                'po2': rnd(result.summary['oxygen_pressure_median_kpa']),
                'P_kpa': [rnd(p2['absolute_interval_kpa'][0], 2),
                          rnd(p2['absolute_interval_kpa'][1], 2)],
                'width': rnd(p2['width_kpa'], 2), 'le9': p2['within_9_kpa'],
            }
            if role == 'receipt':
                compact.update({
                    'depth_cm': rnd(p3['depth_cm'], 3), 'vol_cm3': rnd(p3['volume_cm3'], 2),
                    'temp_c': rnd(p3['temperature_c'], 3),
                    'n_o2_mmol_cons': rnd(p3['amount_mmol_po2_minus_0p19']),
                    'ge_0p040': p3['amount_meets_limit'],
                    'verdict': p3['disposition']})
            notes = json.dumps(compact, separators=(',', ':'))
            assert len(notes) <= 400, (len(notes), notes)
            run_meta = lib.save(meta['id'],
                                f'{label} {role} {zip_name[:-4]} {cell}', notes)
            saved.append({'run_id': run_meta['id'], 'label': run_meta['label'],
                          'capture_id': cap_id,
                          'frozen_note': json.loads(notes),
                          'full_certificate': cert})
    out = {'library': DATA, 'saved_findings': saved}
    with open(os.path.join(OUT_DIR, 'part4_saved_findings.json'), 'w') as handle:
        json.dump(out, handle, indent=2)
    print(json.dumps(out, indent=2))
    print('\nLibrary catalog now holds',
          len(lib.catalog()['captures']), 'captures and',
          len(lib.catalog()['saved']), 'saved findings.')


if __name__ == '__main__':
    main()
