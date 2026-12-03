import sys
sys.path.insert(0, '/workspace/work/scripts'); import _bootstrap  # noqa
import numpy as np, json, glob, os
base='/workspace/work/extract'
for name in ['gas-11','mix-21','stock-21']:
    d=f'{base}/{name}/original'
    ox=np.load(f'{d}/oxygen.npy'); oxs=np.load(f'{d}/oxygen_support.npy')
    t=np.load(f'{d}/temperature.npy'); ts=np.load(f'{d}/temperature_support.npy')
    g=np.load(f'{d}/gates.npy'); gs=np.load(f'{d}/gates_support.npy')
    print(name, 'shapes', ox.shape, oxs.shape, ox.dtype)
    print(' measurement oxygen support sum:', int(oxs[0].sum()), 'of', oxs[0].size)
    # cell ROIs
    L=oxs[0][15:23,10:18]; R=oxs[0][15:23,36:44]
    print(' left cell ox support:', int(L.sum()), 'right cell:', int(R.sum()))
    print(' temperature support total/left/right:', int(ts[0].sum()), int(ts[0][15:23,10:18].sum()), int(ts[0][15:23,36:44].sum()))
    print(' gates support total/left/right:', int(gs[0].sum()), int(gs[0][15:23,10:18].sum()), int(gs[0][15:23,36:44].sum()))
    print(' oxygen meas values left mean:', float(np.nanmean(ox[0][15:23,10:18])), 'right mean:', float(np.nanmean(ox[0][15:23,36:44])))
