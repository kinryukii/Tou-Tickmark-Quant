"""T4.1 tail of matured pre-approval error, independent sort vs bounded selection."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import (t4_v3_costpathscheck as cp,t4_v3_costpaths as cost,t4_v3_offer as model,
              t4_v3_pool as pool,t4_v3_surface as surface,t4_v3_surfacecheck as sc,t4_v3_upper as upper)
ROUND=45
FREE=1700
MODULES=['t4_v3_upper','t4_v3_surfacecheck',*sc.MODULES]
def design():
    return dict(parent=sc.design(),kernel=upper.binary()[1]['files'],phase='T4.1 risk',
      hypothesis='Select rather than sort the upper order statistic over past OOF residuals with per-target counts and unique-date support. Match missingness and threshold values, all policies and scenarios.')
def worker(fast):
    m=cp.v.JobMeter()
    h=sha256()
    hist=pool.Pool()
    day=[]
    obs=[]
    weights=None
    for args in cp.blocks(limit=3):
        b=args[2]
        outcomes=list(cost.observed(*args))
        if b.day[0]<cp.base.data.FOLD[1]:
            hist.ingest(b,outcomes)
            continue
        if weights is None:
            weights,ok=hist.fit()
        raw=surface.decode(surface.encode(*model.components(b),weights))
        day.append(b.day)
        obs.append(upper.residual(surface.project(raw,b.width),outcomes))
    if fast:
        upper.kernel()
    d=np.concatenate(day)
    e=np.concatenate(obs)
    p,t=process_time(),perf_counter()
    for cut in (0,3,9,20,len(e)//2,len(e)):
        result=upper.estimate(d[:cut],e[:cut],fast)
        cp.base.bench.fingerprint(h,*result.values())
    return dict(cp.base.result(m,fast,e.size,h,p,t),fits=int(ok.sum()))
