"""Speed of synchronized resampling across candidates. Reference uses T4's ordinary date-equal implementation."""
from hashlib import sha256
from time import process_time,perf_counter
import numpy as np
from . import (t4_v3_resamplecheck as rc,t4_v3_resample as draw,t4_v3_paired as paired,
               t4_v3_joint as joint,t4_v3_childcheck as base)
ROUND=54
FREE=1650
MODULES=['t4_v3_joint','t4_v3_paired','t4_wide_stats','t4_v3_resamplecheck',*rc.MODULES]
def design():
    return dict(parent=rc.design(),fixture='synthetic full calendar and truncated ETF history, 45 policies, primary 10-day length',seed=1741,
        hypothesis='Share identical denominators and skip zero contributions after synchronized sampling. Same 2,000 draws in both baselines within 1e-10.')
def worker(fast):
    m=base.v.JobMeter()
    h=sha256()
    n,k=3113,45
    rng=np.random.default_rng(1741)
    t=rng.standard_normal((n,k,9))
    t[:,:,0]=rng.integers(1,12,size=(n,k))
    t[::7,1:5]=0.
    t[:,6:8]=0.
    w=draw.table(n,10)
    wall=cpu=0.
    for first in (0,1300,2440):
        t[:first]=0.
        p,begin=process_time(),perf_counter()
        a=joint.bootstrap(t,w,fast)
        wall+=perf_counter()-begin
        cpu+=process_time()-p
        b=joint.bootstrap(t,w,not fast)
        for x,y in zip(a,b,strict=True):
            np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)
            base.bench.fingerprint(h,y if fast else x)
    return base.result(m,fast,3*k*8*len(w),h,process_time()-cpu,perf_counter()-wall)
