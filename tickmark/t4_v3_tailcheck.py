"""Test worst-tail probabilities, partial boundary weights and heterogeneous date coverage."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import t4_v3_childcheck as base,t4_v3_tail as tail
ROUND=57
FREE=1620
MODULES=['t4_v3_tail','t4_v3_childcheck',*base.MODULES]
def design():
    return dict(phase='T4 evaluation arithmetic',seed=1741,tail=base.v.STUDY['assessment']['tail'],
        hypothesis='Use integer counts once per date for date-equal costs. Avoid one split and allocation for every supported day of every policy. Include missing and tied rows.')
def worker(fast):
    m=base.v.JobMeter()
    h=sha256()
    rng=np.random.default_rng(1741)
    d=np.repeat(np.arange(3113),rng.integers(0,36,3113))
    a=np.round(rng.standard_t(4,(len(d),96)),2)
    a[::2,:15]=np.nan
    a[::7,19:]=np.nan
    a[:,3]=np.nan
    a[10,3]=-3.
    a[:,4]=np.nan
    a[:,6]=2.
    p,t=process_time(),perf_counter()
    values=tail.tails(d,a,fast)
    base.bench.fingerprint(h,values)
    return base.result(m,fast,a.size,h,p,t)
