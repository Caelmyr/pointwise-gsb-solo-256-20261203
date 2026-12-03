import sys
sys.path.insert(0, '/workspace/work/scripts'); import _bootstrap  # noqa
from quenchmap import storage, operations, native
from part1_opening_scales import load_zip, CELLS
lib = storage.Library('/workspace/work/quenchmap-data')
payload, capture, sha = load_zip('mix-21.zip')
meta, added = lib.add_capture(payload)
cid = storage.capture_id(capture)
print('capture', cid, 'added', added, 'title', meta['title'])
opts = {'state':'measurement','roi':[10,15,18,23]}  # left cell ltrb
res = operations.measure('partial', capture, opts)
print('operation', res.operation, 'hashes', len(res.input_hashes))
print('report keys:', list(res.summary.keys()))
print('qualified oxygen partial pixels:', res.summary.get('qualified_oxygen_partial_pixels'))
print('only oxygen partial pixels:', res.summary.get('only_oxygen_partial_pixels'))
print('oxygen median kPa:', res.summary.get('oxygen_pressure_median_kpa'))
print('absolute median kPa:', res.summary.get('absolute_pressure_median_kpa'))
print('layers:', [l.identity for l in res.layers])
