"""Pooled oxygen work-card analysis (part 1).

Reads original QuenchMap ZIPs with the workbench's own parser/pressure model,
then applies the manifold-meter linear constraints from work-card.json.

All inputs are untrusted; this script lives outside the data directories and
runs under `python3 -I` with an explicit isolated library path.
"""
import sys
sys.path.insert(0, '/workspace/work/scripts')
import _bootstrap  # noqa: F401

import hashlib
import json
import os

import numpy as np
from scipy.optimize import linprog

from quenchmap import native, pressure

INPUT_DIR = '/workspace/data/pooled-oxygen-inputs'
EXTRACT_DIR = '/workspace/work/extract'
OUT_DIR = '/workspace/work/results'
os.makedirs(OUT_DIR, exist_ok=True)

CELLS = {
    'left': {'rows': (15, 23), 'cols': (10, 18)},
    'right': {'rows': (15, 23), 'cols': (36, 44)},
}
SCOPE = (0.11, 0.26)
METER_BOUND = 0.0012
PO2_MEDIAN_BOUND = 0.19
MAX_WIDTH = 9.0
SCALES = [round(0.05 * k, 2) for k in range(1, 20)]  # 0.05 .. 0.95

OPENING = ['gas-11.zip', 'gas-12.zip']
COMMISSIONING = {'mix-21.zip': 0.95, 'mix-61.zip': 0.05}


def load_zip(name):
    path = os.path.join(INPUT_DIR, name)
    with open(path, 'rb') as handle:
        payload = handle.read()
    sha = hashlib.sha256(payload).hexdigest()
    capture = native.parse_capture(payload)
    # Confirm the parser-bound capture identity matches the archive observation.
    assert capture.input_hash == sha, (name, capture.input_hash, sha)
    return payload, capture, sha


def cell_mask(capture, cell):
    spec = CELLS[cell]
    mask = np.zeros(capture.shape, dtype=bool)
    r0, r1 = spec['rows']
    c0, c1 = spec['cols']
    mask[r0:r1, c0:c1] = True
    return mask


def cell_po2(capture):
    """Median qualified oxygen-partial pressure per cell (work-card rule)."""
    out = pressure.measurement(capture, {'state': 'measurement'})
    rows = {}
    for cell in CELLS:
        region = cell_mask(capture, cell)
        good = out.partial_valid & region
        values = out.oxygen_kpa[good]
        sds = out.oxygen_sd[good]
        rows[cell] = {
            'n_qualified': int(good.sum()),
            'median_po2_kpa': float(np.median(values)),
            'pixel_sd_median_kpa': float(np.median(sds)),
            'pixel_sd_max_kpa': float(np.max(sds)),
            'spread_minmax_kpa': [float(values.min()), float(values.max())],
        }
    return rows, out


def meter_constraint(meter):
    vl = meter['left_sample_volume_code']
    vr = meter['right_sample_volume_code']
    w = vl / (vl + vr)
    m = meter['mixed_oxygen_fraction_readback']
    b = meter['fraction_bound']
    return w, m, b


def lp_bounds(meters, label):
    """Feasible (x_left, x_right) polytope from meter intervals + physical scope.

    Variables x = [x_left, x_right]; constraint per meter:
        m-b <= w*x_left + (1-w)*x_right <= m+b.
    Returns extrema of each fraction.
    """
    a_ub, b_ub = [], []
    lo, hi = SCOPE
    for meter in meters:
        w, m, b = meter_constraint(meter)
        a_ub.append([w, 1.0 - w])
        b_ub.append(m + b)
        a_ub.append([-w, -(1.0 - w)])
        b_ub.append(-(m - b))
    bounds = [(lo, hi), (lo, hi)]
    extrema = {}
    for idx, name in enumerate(('x_left', 'x_right')):
        c = [0.0, 0.0]
        c[idx] = 1.0
        lo_res = linprog(c, A_ub=np.array(a_ub), b_ub=np.array(b_ub),
                         bounds=bounds, method='highs')
        c[idx] = -1.0
        hi_res = linprog(c, A_ub=np.array(a_ub), b_ub=np.array(b_ub),
                         bounds=bounds, method='highs')
        if not (lo_res.success and hi_res.success):
            raise RuntimeError(f'{label}: infeasible meter polytope: {lo_res.message}')
        extrema[name] = (float(lo_res.fun), float(-hi_res.fun))
    # Feasibility sanity: a coarse grid confirming at least one interior point.
    feasible_point = None
    grid = np.linspace(lo, hi, 1501)
    for xl in grid:
        for xr in grid:
            ok = True
            for meter in meters:
                w, m, b = meter_constraint(meter)
                if not (m - b <= w * xl + (1.0 - w) * xr <= m + b):
                    ok = False
                    break
            if ok:
                feasible_point = (float(xl), float(xr))
                break
        if feasible_point:
            break
    if feasible_point is None:
        raise RuntimeError(f'{label}: no grid-feasible composition found')
    return extrema, feasible_point


def pressure_interval(po2_median, frac_bounds):
    o_lo = po2_median - PO2_MEDIAN_BOUND
    o_hi = po2_median + PO2_MEDIAN_BOUND
    x_lo, x_hi = frac_bounds
    return o_lo / x_hi, o_hi / x_lo  # conservative extrema


def worst_fraction_width(share_left, b, scope=SCOPE):
    """Widest feasible fraction interval over every feasible readback.

    Strip geometry of w*xL+(1-w)*xR in [m-b,m+b] inside the scope box D wide:
    projected xL width = min(D, (2b+(1-w)D)/w); xR swaps w and (1-w).
    Verified against an explicit LP sweep.
    """
    lo, hi = scope
    width_scope = hi - lo
    w = share_left
    wl = min(width_scope, (2.0 * b + (1.0 - w) * width_scope) / w)
    wr = min(width_scope, (2.0 * b + w * width_scope) / (1.0 - w))
    return wl, wr


def worst_pressure_width(po2_median, frac_width):
    """Maximum P=pO2/x interval width over every feasible readback.

    A fraction interval of this width can be placed against either scope edge;
    the reciprocal maps both edges and the larger pressure span is taken.
    """
    lo, hi = SCOPE
    o_lo = po2_median - PO2_MEDIAN_BOUND
    o_hi = po2_median + PO2_MEDIAN_BOUND
    low_edge = o_hi / lo - o_lo / (lo + frac_width)
    high_edge = o_hi / (hi - frac_width) - o_lo / hi
    return max(low_edge, high_edge)


def feasible_fraction_widths(w, m, b):
    """Feasible fraction ranges at a settable scale from ONE meter record.

    Constraint: m-b <= w*x_L + (1-w)*x_R <= m+b, with x in SCOPE.
    The extrema over the physical scope are exact (linear program), and the
    interval *width* depends only on w and b; the readback m sets the centre.
    """
    a_ub = [[w, 1.0 - w], [-w, -(1.0 - w)]]
    b_ub = [m + b, -(m - b)]
    lo, hi = SCOPE
    bounds = [(lo, hi), (lo, hi)]
    out = {}
    for idx, name in enumerate(('x_left', 'x_right')):
        c = [0.0, 0.0]
        c[idx] = 1.0
        lo_res = linprog(c, A_ub=np.array(a_ub), b_ub=np.array(b_ub),
                         bounds=bounds, method='highs')
        c[idx] = -1.0
        hi_res = linprog(c, A_ub=np.array(a_ub), b_ub=np.array(b_ub),
                         bounds=bounds, method='highs')
        if not (lo_res.success and hi_res.success):
            raise RuntimeError(f'scale w={w}: infeasible: {lo_res.message}')
        out[name] = (float(lo_res.fun), float(-hi_res.fun))
    return out


def main():
    report = {'work_card': json.load(open(os.path.join(INPUT_DIR, 'work-card.json'))),
              'captures': {}, 'opening': {}, 'scales': []}

    # ---- Load every archive and measure cell oxygen partial pressures ----
    names = OPENING + list(COMMISSIONING) + [
        f'stock-{k}.zip' for k in (21, 22, 23, 61, 62, 63)]
    po2_table = {}
    for name in names:
        payload, capture, sha = load_zip(name)
        cells, _ = cell_po2(capture)
        po2_table[name] = cells
        meter = json.load(open(os.path.join(EXTRACT_DIR, name[:-4], 'observation.json')))['manifold_meter']
        report['captures'][name] = {
            'sha256': sha,
            'meter': meter,
            'cells': cells,
        }

    # ---- Opening certificate: two independent scans, fractions fixed ----
    open_meters = [report['captures'][n]['meter'] for n in OPENING]
    # Each independent scan gives a median with card-bound ±0.19 kPa. The same
    # true pO2 underlies both, so the evidence is the intersection of the two
    # median intervals (reject the state if the intervals ever fall apart).
    paired = {}
    opening_po2_interval = {}
    for cell in CELLS:
        vals = [po2_table[n][cell]['median_po2_kpa'] for n in OPENING]
        lo_a, hi_a = vals[0] - PO2_MEDIAN_BOUND, vals[0] + PO2_MEDIAN_BOUND
        lo_b, hi_b = vals[1] - PO2_MEDIAN_BOUND, vals[1] + PO2_MEDIAN_BOUND
        lo, hi = max(lo_a, lo_b), min(hi_a, hi_b)
        if lo > hi:
            raise RuntimeError(f'opening {cell}: independent median intervals do not intersect')
        paired[cell] = {'medians_kpa': vals, 'difference_kpa': float(abs(vals[0] - vals[1])),
                        'median_intervals_kpa': [[lo_a, hi_a], [lo_b, hi_b]],
                        'intersection_kpa': [lo, hi]}
        opening_po2_interval[cell] = (lo, hi)
    report['opening']['paired_po2'] = paired
    opening_po2 = {cell: float(np.mean([po2_table[n][cell]['median_po2_kpa'] for n in OPENING]))
                   for cell in CELLS}
    report['opening']['shared_po2_median_kpa'] = opening_po2
    report['opening']['shared_po2_intersection_kpa'] = {c: list(v) for c, v in opening_po2_interval.items()}

    ext, point = lp_bounds(open_meters, 'opening')
    report['opening']['feasible_fraction_ranges'] = ext
    report['opening']['grid_feasible_example'] = point
    opening_widths = {}
    for cell, key in (('left', 'x_left'), ('right', 'x_right')):
        o_lo, o_hi = opening_po2_interval[cell]
        x_lo, x_hi = ext[key]
        plo, phi = o_lo / x_hi, o_hi / x_lo
        opening_widths[cell] = {'p_lo_kpa': plo, 'p_hi_kpa': phi, 'width_kpa': phi - plo,
                                'within_9_kpa': bool(phi - plo <= MAX_WIDTH)}
    report['opening']['absolute_intervals'] = opening_widths

    # ---- Every real settable scale of the installed sampler ----
    # Real commissioning evidence exists only at the two endpoint scales
    # (mix-21 w=0.95, mix-61 w=0.05). The certified scale grid spans
    # 0.05..0.95 in 0.05 steps. For each settable scale we report:
    #  * worst-case feasible interval width over every readback m that the
    #    physical scope [0.11,0.26] can produce at that scale (a guarantee
    #    depending only on w and the meter error bound);
    #  * the width from the real endpoint record where one exists.
    # Every scale that carries a REAL meter record (actual readback):
    #  * opening program: gas-11 at w=0.50, gas-12 at w=0.20 (same state)
    #  * installed-sampler commissioning: mix-61 at w=0.05, mix-21 at w=0.95
    real_record_source = {
        0.05: ('mix-61.zip', 'commissioning'),
        0.20: ('gas-12.zip', 'opening'),
        0.50: ('gas-11.zip', 'opening'),
        0.95: ('mix-21.zip', 'commissioning'),
    }
    # Closed-form worst-case widths; a coarse LP audit verifies the formula.
    lp_audit = []
    for scale in SCALES:
        anchor_info = real_record_source.get(scale)
        source = anchor_info[0] if anchor_info else None
        anchor = None
        real_widths = None
        wf_l, wf_r = worst_fraction_width(scale, METER_BOUND)
        worst = {'x_left': wf_l, 'x_right': wf_r}
        wc_press = {
            'left': worst_pressure_width(opening_po2['left'], wf_l),
            'right': worst_pressure_width(opening_po2['right'], wf_r),
        }
        if anchor_info is not None:
            actual_meter = report['captures'][source]['meter']
            _, m_real, _ = meter_constraint(actual_meter)
            anchor = actual_meter
            ext_real = feasible_fraction_widths(scale, m_real, METER_BOUND)
            real_widths = {}
            for cell, key, po2 in (('left', 'x_left', opening_po2['left']),
                                   ('right', 'x_right', opening_po2['right'])):
                plo, phi = pressure_interval(po2, ext_real[key])
                real_widths[cell] = {'p_lo_kpa': plo, 'p_hi_kpa': phi,
                                     'width_kpa': phi - plo,
                                     'within_9_kpa': bool(phi - plo <= MAX_WIDTH)}
        # Audit the closed-form bound against an explicit LP sweep on a coarse grid.
        audit_grid = np.linspace(SCOPE[0], SCOPE[1], 121)
        audit = {'x_left': 0.0, 'x_right': 0.0,
                 'left_pressure': 0.0, 'right_pressure': 0.0}
        for m in audit_grid:
            ext_m = feasible_fraction_widths(scale, float(m), METER_BOUND)
            audit['x_left'] = max(audit['x_left'], ext_m['x_left'][1] - ext_m['x_left'][0])
            audit['x_right'] = max(audit['x_right'], ext_m['x_right'][1] - ext_m['x_right'][0])
            for cell, key, po2 in (('left', 'x_left', opening_po2['left']),
                                   ('right', 'x_right', opening_po2['right'])):
                plo, phi = pressure_interval(po2, ext_m[key])
                audit[cell + '_pressure'] = max(audit[cell + '_pressure'], phi - plo)
        lp_audit.append({'scale': scale, 'closed_form': wc_press,
                         'lp_sweep_121': {'left': audit['left_pressure'],
                                          'right': audit['right_pressure']},
                         'lp_le_closed_form': (audit['left_pressure'] <= wc_press['left'] + 1e-9
                                               and audit['right_pressure'] <= wc_press['right'] + 1e-9)})
        scale_row = {'scale_left_fraction': scale,
                     'commissioning_source': source,
                     'record_program': anchor_info[1] if anchor_info else None,
                     'real_readback_anchor': anchor,
                     'worst_case_fraction_width': worst,
                     'real_record_intervals': real_widths,
                     'worst_case_pressure_width_kpa': wc_press}
        scale_row['left_qualified_worst_case'] = wc_press['left'] <= MAX_WIDTH
        scale_row['right_qualified_worst_case'] = wc_press['right'] <= MAX_WIDTH
        if real_widths is not None:
            scale_row['left_qualified_real_record'] = real_widths['left']['within_9_kpa']
            scale_row['right_qualified_real_record'] = real_widths['right']['within_9_kpa']
        else:
            scale_row['left_qualified_real_record'] = None
            scale_row['right_qualified_real_record'] = None
        report['scales'].append(scale_row)
    report['worst_case_lp_audit'] = lp_audit
    assert all(row['lp_le_closed_form'] for row in lp_audit)

    with open(os.path.join(OUT_DIR, 'part1_opening_and_scales.json'), 'w') as handle:
        json.dump(report, handle, indent=2)

    # ---- Console summary ----
    print('=== Cell oxygen partial pressures (median of qualified pixels, kPa) ===')
    for name in names:
        print(f'-- {name}')
        for cell in CELLS:
            r = po2_table[name][cell]
            print(f'   {cell:5s} n={r["n_qualified"]:2d} median={r["median_po2_kpa"]:.4f} '
                  f'pixel_sd_med={r["pixel_sd_median_kpa"]:.4f} range={r["spread_minmax_kpa"]}')
    print('\n=== Opening paired pO2 ===')
    print(json.dumps(paired, indent=1))
    print('shared opening pO2:', opening_po2)
    print('opening feasible fraction ranges:', ext, 'example point:', point)
    print('opening absolute intervals:')
    for cell in CELLS:
        print('  ', cell, opening_widths[cell])
    print('\n=== Scale qualification (absolute-pressure width <= 9 kPa) ===')
    print(' w    record(program)        worst-L  L-wc  worst-R  R-wc   real-L  L-real  real-R  R-real')
    for row in report['scales']:
        wc = row['worst_case_pressure_width_kpa']
        if row['real_record_intervals']:
            rl = row['real_record_intervals']['left']['width_kpa']
            rr = row['real_record_intervals']['right']['width_kpa']
            rl_s = f"{rl:6.2f} {'OK' if row['left_qualified_real_record'] else '--'} "
            rr_s = f"{rr:6.2f} {'OK' if row['right_qualified_real_record'] else '--'}"
            tag = f"{str(row['commissioning_source']):9s}({row['record_program']})"
        else:
            rl_s = '   --   n/a'; rr_s = '   --   n/a'; tag = 'settable, no record  '
        print(f"{row['scale_left_fraction']:.2f}  {tag:24s} "
              f"{wc['left']:6.2f}  {'OK' if row['left_qualified_worst_case'] else '--'}  "
              f"{wc['right']:6.2f}  {'OK' if row['right_qualified_worst_case'] else '--'}  "
              f"{rl_s} {rr_s}")


if __name__ == '__main__':
    main()
