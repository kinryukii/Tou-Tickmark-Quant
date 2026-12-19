"""Simultaneous significance arithmetic. Include constant, short and partially observed comparisons."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import t4_v3_adjust as adj,t4_v3_childcheck as base
ROUND=58
FREE=1720
MODULES=['t4_v3_adjust','t4_v3_paired','t4_wide_stats','t4_v3_childcheck',*base.MODULES]
def design():
    return dict(rule=adj.RULE,seed=1741,fixture='synthetic including short histories, constant fill and missing draws',
        hypothesis='Reduce all eight studentized margins on complete draws in contiguous slabs. Fall back on any missing draw. Keep full masks, standard errors, per-draw maxima and critical value.')
def worker(fast):
    m=base.v.JobMeter()
    rng=np.random.default_rng(1741)
    h=sha256()
    k=162
    mu=rng.normal(size=(k,8))
    a=mu[:,:,None]+rng.standard_normal((k,8,adj.B))
    a[:,2:4]=mu[:,2:4,None]
    a[0,:,::10]=np.nan
    a[1,:,::3]=np.nan
    a[2,:,:1500]=np.nan
    args=(mu,a,rng.integers(130,4000,k),rng.integers(25,2012,k))
    p,t=process_time(),perf_counter()
    for _ in range(9):
        out=adj.bounds(*args,fast)
    wall,cpu=perf_counter()-t,process_time()-p
    other=adj.bounds(*args,not fast)
    for x,y in zip(out,other,strict=True):
        np.testing.assert_allclose(x,y,atol=1.e-11,rtol=1.e-11)
        base.bench.fingerprint(h,y if fast else x)
    if abs(adj.critical(out[-1])-adj.critical(other[-1]))>1e-11:
        raise ArithmeticError('Different critical value')
    return base.result(m,fast,9*k*8*adj.B,h,process_time()-cpu,perf_counter()-wall)
