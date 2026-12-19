"""F13 speed check for batched release scheduling and shared stress proof."""
from time import perf_counter,process_time
from hashlib import sha256
import numpy as np
from . import (t4_v3_batch as batch,t4_v3_child as child,t4_v3_childcheck as base,
               t4_v3_paths as paths,t4_v3_feeds as feeds)
from .t4_research_ten_hooks import temporary
ROUND=32
MODULES=['t4_v3_paths','t4_v3_childcheck','t4_v3_feeds',*base.MODULES]
FREE=base.FREE
def design():
    return dict(parent=base.design(),phase='F13 and T4.1',plans=paths.PLANS,
        hypothesis='Vectorize across all 48 authorized parent schedules. Share only identical child paths. Stress and extreme use the same proof and different costs. Compare every metric, full state and both directions.')
def worker(fast):
    m=base.v.JobMeter()
    x,width=base.market()
    ref,last=feeds.marks(x,width)
    child.kernel()
    h=sha256()
    reps=6
    p,t=process_time(),perf_counter()
    with temporary(batch,'fill5',child.fill5):
        for d in range(reps):
            def step(row,release,qty,old,end,k):
                if d==0:return release
                if d==1:return np.minimum(release+10,end-1)
                if d==2:return end-1
                return np.minimum(release+(row*11+qty*7+53*d+17*k)%92,end-1)
            cache={}
            for scenario in range(3):
                if fast:
                    z=paths.coupled(scenario)
                    if z not in cache:
                        cache[z]=paths.simulate(x,width,z,lambda b:step(b.row,b.release,b.child,b.prior,b.width,b.k))
                    a=cache[z]
                    values=[paths.expand(a),*(paths.expand(paths.metrics(a,ref,last,s,scenario)) for s in range(2))]
                else:
                    a=[batch.simulate(x,width,q,mode,scenario,step) for q,mode in paths.PLANS]
                    values=[np.stack(a,axis=1)]
                    for s in range(2):
                        values.append(np.stack([batch.metrics(row,q,ref,last,s,scenario)
                            for row,(q,_) in zip(a,paths.PLANS,strict=True)],axis=1))
                base.bench.fingerprint(h,*values)
    return base.result(m,fast,len(x)*len(paths.PLANS)*reps*6,h,p,t)
