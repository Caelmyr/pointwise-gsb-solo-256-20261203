import sys
sys.path.insert(0, '/workspace/work/scripts'); import _bootstrap  # noqa
import numpy as np, json
from part1_opening_scales import load_zip, cell_mask, CELLS
for name in ['stock-21.zip','stock-22.zip','stock-23.zip','stock-61.zip','stock-62.zip','stock-63.zip']:
    payload, capture, sha = load_zip(name)
    obs = json.load(open('/workspace/work/extract/'+name[:-4]+'/observation.json'))
    g = obs['receiver_depth_gauge']
    st = capture.states[0]
    print(name, 'state time_s', st.time_s, 'temp_time', st.temperature_time_s,
          'gauge time', g['time_s'] if g else None,
          'gap', round(abs((g['time_s'] if g else 0)-st.time_s),4))
    t = capture.array('temperature')[0]
    for cell in CELLS:
        m = cell_mask(capture, cell)
        print('  ', cell, 'temp median C', round(float(np.median(t[m])),4),
              'gauge cell', [c for c in g['cells'] if c['cell']==cell][0] if g else None)
