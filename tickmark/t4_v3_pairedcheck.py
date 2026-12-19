"""Isolate the cost of matched day aggregation without accessing any model outcomes."""
from time import perf_counter,process_time
from hashlib import sha256
import numpy as np
from . import t4_v3_paired as paired,t4_v3_childcheck as base
ROUND=52
MODULES=['t4_v3_paired','t4_wide_stats','t4_v3_childcheck',*base.MODULES]
FREE=1670
def design():
    return dict(phase='T4 evaluation',method='Reduce by date instead of repeatedly taking irregular plan indexes. Preserve same pairs against both baselines, normal + stress. Same counts, missing masks, and means within 1e-10.',fixture='synthetic only',seed=1741,days=90,assets=21,arms=154)
def worker(fast):
    m=base.v.JobMeter()
    h=sha256()
    rng=np.random.default_rng(1741)
    d=np.repeat(np.arange(90),21)
    values=rng.normal(size=(len(d),156,3,10))
    values[rng.random(size=values.shape[:3])<.03]=np.nan
    args=(d,values[:,2:],values[:,:2],90)
    p,t=process_time(),perf_counter()
    for _ in range(3):
        a,mask=paired.daily(*args,fast)
    wall=perf_counter()-t
    cpu=process_time()-p
    b,ix=paired.daily(*args,not fast)
    np.testing.assert_array_equal(mask,ix)
    np.testing.assert_array_equal(a[:,:,0],b[:,:,0])
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
    base.bench.fingerprint(h,mask,b if fast else a)
    return base.result(m,fast,mask.size*3,h,process_time()-cpu,perf_counter()-wall)
