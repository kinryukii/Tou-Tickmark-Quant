"""All three comparison supports and all ten absolute metrics for three scenarios."""
from time import perf_counter,process_time
from hashlib import sha256
import numpy as np
from . import t4_v3_reduce as reduce,t4_v3_childcheck as base,t4_v3_pairedcheck as pc
ROUND=60
FREE=1630
MODULES=['t4_v3_reduce','t4_v3_pairedcheck',*pc.MODULES]
def design():
    return dict(phase='T4.2 paired evaluation',binary=reduce.binary()[1]['files'],seed=1741,
      hypothesis='Accumulate date totals for execution proof, closing marks, matched policies, common orders and direct decisions in one pass. Exact supports. Tolerance 1e-10 for date totals.')
def worker(fast):
    m=base.v.JobMeter()
    h=sha256()
    rng=np.random.default_rng(1741)
    wall=cpu=0.
    n=0
    if fast:reduce.kernel()
    for k in [28,30,116]:
        d=np.repeat(np.arange(20),21)
        a=rng.standard_normal((len(d),k,3,10))
        b=rng.standard_normal((len(d),2,3,10))
        a[::5,:,0,0]=np.nan
        a[::13,2:12]=np.nan
        b[::7,0,1,0]=np.nan
        flags=rng.integers(1,5,size=a.shape[:2],dtype='u1')
        flags[::13,2:12]=5
        args=(d,a,b,flags,20)
        p,t=process_time(),perf_counter()
        for _ in range(22):
            result=reduce.reduce(*args,fast)
        wall+=perf_counter()-t
        cpu+=process_time()-p
        ref=reduce.reduce(*args,not fast)
        np.testing.assert_array_equal(result[0],ref[0])
        np.testing.assert_array_equal(result[-1][...,0],ref[-1][...,0])
        for x,y in zip(result,ref,strict=True):
            np.testing.assert_allclose(x,y,rtol=1.e-10,atol=1.e-10)
            base.bench.fingerprint(h,y if fast else x)
        n+=22*len(d)*k
    return base.result(m,fast,n,h,process_time()-cpu,perf_counter()-wall)
