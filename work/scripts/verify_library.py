import sys
sys.path.insert(0, '/workspace/work/scripts'); import _bootstrap  # noqa
import json, numpy as np
from quenchmap import storage, operations
lib = storage.Library('/workspace/work/quenchmap-data')
cat = lib.catalog()
print('captures:', len(cat['captures']), 'saved findings:', len(cat['saved']))
for row in cat['saved']:
    print('-', row['id'], '|', row['label'], '| op', row['operation'], '| stage', row['status'])
# Reopen + reproduce each saved finding from frozen bytes
for row in cat['saved']:
    meta, analysis, packet = lib.result(row['id'])
    # verify packet digest
    assert storage.digest(packet) == row['sha256']
    cap = lib.capture(meta['capture_id'])[1]
    other = lib.capture(meta['repeat_capture_id'])[1] if meta['repeat_capture_id'] else None
    fresh = operations.measure(meta['operation'], cap, meta['options'], other)
    # compare a frozen layer to the recomputed layer
    fl = analysis.layer('oxygen-partial')
    nl = fresh.layer('oxygen-partial')
    same = np.array_equal(fl.values, nl.values) and np.array_equal(fl.flags, nl.flags)
    med = float(np.median(fl.values[fl.flags == 0]))
    print('reproduce', row['label'], 'layers identical =', same,
          'frozen pO2 median =', round(med, 6),
          'note keys =', sorted(json.loads(meta['notes']).keys()))
print('\nCapture full hashes:')
for c in cat['captures']:
    print(' ', c['id'], c['title'], c['sha256'][:24])
