"""ABBA on synthetic, deliberately incomplete pre-approval surfaces. No return-driven choice."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import t4_v3_childcheck as base,t4_v3_calibration as cal
ROUND=55
FREE=1750
MODULES=['t4_v3_calibration','t4_v3_childcheck',*base.MODULES]
def design():
    return dict(engine=cal.binary()[1]['files'],metrics=cal.NAMES,rows=48,repeats=32,seed=1741,
        hypothesis='Accumulate known, issued and paired denominators, MAE, signed means, 3-way Brier and 95% risk misses once per day. Eliminate 66-column expansion. Exact doubles.')
def worker(fast):
    m=base.v.JobMeter()
    rng=np.random.default_rng(1741)
    h=sha256()
    if fast:cal.kernel()
    n=48
    shape=(n,40,5,3,2)
    wall=cpu=0.
    for j in range(32):
        date=np.arange(n,dtype='i4')//10
        pred=rng.normal(size=(*shape,10))
        y=rng.normal(size=pred.shape)
        upper=rng.normal(size=shape)
        pred[::4,:,0]=np.nan
        y[::5,...,0]=np.nan
        y[::7,...,7:]=np.nan
        upper[::3]=np.nan
        upper[7]=y[7,...,0]
        a=(date,pred,y,upper,5)
        p,t=process_time(),perf_counter()
        result=cal.contributions(*a,fast)
        wall+=perf_counter()-t
        cpu+=process_time()-p
        base.bench.fingerprint(h,result)
        del result
    return base.result(m,fast,int(np.prod(shape))*32,h,process_time()-cpu,perf_counter()-wall)
