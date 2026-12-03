import sys
sys.path.insert(0, '/workspace/work/scripts'); import _bootstrap  # noqa
import numpy as np
from quenchmap import storage, operations, reporting
lib = storage.Library('/workspace/work/quenchmap-data')
for row in lib.catalog()['saved']:
    meta, analysis, packet = lib.result(row['id'])
    cap = lib.capture(meta['capture_id'])[1]
    other = lib.capture(meta['repeat_capture_id'])[1] if meta['repeat_capture_id'] else None
    fresh = operations.measure(meta['operation'], cap, meta['options'], other)
    check = reporting.replay_check(analysis, fresh)
    fl = analysis.layer('oxygen-partial'); nl = fresh.layer('oxygen-partial')
    mask = fl.flags == 0
    vals_equal = np.allclose(fl.values[mask], nl.values[mask], atol=1e-12)
    flags_equal = np.array_equal(fl.flags, nl.flags)
    print(row['label'])
    print('  replay_check:', json_safe := {k: check[k] for k in list(check)[:6]})
    print('  supported values equal:', vals_equal, '| flags equal:', flags_equal,
          '| n supported:', int(mask.sum()))
