import sys
sys.path.insert(0, '/workspace/work/scripts'); import _bootstrap  # noqa
import numpy as np
from scipy.optimize import linprog
SCOPE=(0.11,0.26); B=0.0012
def ext(w,m,b):
    a=[[w,1-w],[-w,-(1-w)]]; bb=[m+b,-(m-b)]
    out={}
    for i in range(2):
        c=[0,0]; c[i]=1
        r1=linprog(c,A_ub=np.array(a),b_ub=np.array(bb),bounds=[SCOPE,SCOPE],method='highs')
        c[i]=-1
        r2=linprog(c,A_ub=np.array(a),b_ub=np.array(bb),bounds=[SCOPE,SCOPE],method='highs')
        out[i]=(r1.fun,-r2.fun)
    return out
for w in [0.05,0.1,0.5,0.9,0.95]:
    grid=np.linspace(*SCOPE,1201)
    wl=max(ext(w,m,B)[0][1]-ext(w,m,B)[0][0] for m in grid)
    wr=max(ext(w,m,B)[1][1]-ext(w,m,B)[1][0] for m in grid)
    print(f'w={w} LP max frac width L={wl:.6f} R={wr:.6f} formula 2b/w={2*B/w:.6f} 2b/(1-w)={2*B/(1-w):.6f} scope={0.15:.6f}')
