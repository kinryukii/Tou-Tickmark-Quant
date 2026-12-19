"""Compare masked simultaneous cost updates with independent direction/scenario solves."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import t4_v3_costpathscheck as cp,t4_v3_costpaths as cost,t4_v3_offer as model,t4_v3_offercheck as oc,t4_v3_pool as pool
ROUND=43
FREE=1730
MODULES=['t4_v3_pool','t4_v3_offercheck',*oc.MODULES]
def design():
    return dict(parent=oc.design(),hypothesis='Share as-of Gram matrices only if each ordered prior support was identical. Split them permanently on disagreement. Solve joint right hand sides without mixing directions, lag or cohort. Require identical support and forecasts within 1e-6 abs and 1e-8 relative.')
def worker(fast):
    m=cp.v.JobMeter()
    h=sha256()
    one=pool.Pool()
    other=pool.Pool()
    wall=cpu=0.
    n=0
    for args in cp.blocks(limit=2):
        b=args[2]
        y=list(cost.observed(*args))
        p,t=process_time(),perf_counter()
        one.ingest(b,y,share=fast)
        wall+=perf_counter()-t
        cpu+=process_time()-p
        other.ingest(b,y,share=not fast)
        n+=len(b.ids)*model.K*len(y)
    p,t=process_time(),perf_counter()
    w,ok=one.fit(share=fast)
    wall+=perf_counter()-t
    cpu+=process_time()-p
    z,check=other.fit(share=not fast)
    np.testing.assert_array_equal(ok,check)
    if not ok.all():
        raise ValueError('Calibration supports insufficient in fixture')
    for k,ix in one.key.items():
        a,seen=one.x[ix]
        r,seen2=other.x[other.key[k]]
        if seen!=seen2:
            raise ValueError('Mismatched maturity dates')
        np.testing.assert_array_equal(a,r)
    np.testing.assert_allclose(one.xy,other.xy,rtol=1e-9,atol=1e-6)
    src,bk,last,_=args
    day=int(last.day.max())+1
    b=src.block(bk,bk.dates(day,day+3))
    x=model.dense(*model.components(b))
    pred=x@w
    truth=x@z
    np.testing.assert_allclose(pred,truth,atol=1e-6,rtol=1e-8)
    cp.base.bench.fingerprint(h,ok,truth if fast else pred)
    return dict(cp.base.result(m,fast,n,h,process_time()-cpu,perf_counter()-wall),fits=2*int(ok.sum()),
         groups=len(one.x),max_error=float(np.max(np.abs(pred-truth))))
