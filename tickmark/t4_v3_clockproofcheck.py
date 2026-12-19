"""Cost of duplicate and heterogeneous launch clocks across three pressure levels."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import t4_v3_economicscheck as ref,t4_v3_clockproof as clock
ROUND=59
FREE=1700
MODULES=['t4_v3_clockproof','t4_v3_economicscheck',*ref.MODULES]
def design():
    return dict(parent=ref.design(),hypothesis='Reuse exact decision and scenario proof. Preserve price, opportunity and repriced extreme terms. Include a wide menu and a narrow one, both repeated and distinct.')
def worker(fast):
    m=ref.v.JobMeter()
    x,w=ref.base.market()
    h=sha256()
    rng=np.random.default_rng(1741)
    ref.econ.child.kernel()
    wall=cpu=0.
    n=0
    for k in (28,116):
        for freq in (0.,.68):
            slots=rng.integers(-1,w[:,None],(len(w),k),dtype='i4')
            slots[rng.random(slots.shape)<freq]=0
            slots[::4,2]=-1
            for q in (10,1000):
                for side in (0,1):
                    p,t=process_time(),perf_counter()
                    y=clock.replay(x,w,slots,q,side,fast)
                    wall+=perf_counter()-t
                    cpu+=process_time()-p
                    ref.base.bench.fingerprint(h,y)
                    n+=slots.size*3
    return ref.base.result(m,fast,n,h,process_time()-cpu,perf_counter()-wall)
