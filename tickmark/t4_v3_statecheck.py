"""F13 training moments. Full dense oracle, feature/response support and forecast tests."""
from time import perf_counter,process_time
from hashlib import sha256
import numpy as np
from . import (t4_v3_state as state,t4_v3_qtycheck as qc,t4_v3_qty as qty,t4_v3_childcheck as base)
ROUND=34
FREE=1750
MODULES=['t4_v3_state','t4_v3_qtycheck',*qc.MODULES]
def design():
    return dict(parent=qc.design(),static=state.STATIC,varying=state.VARIABLE,phase='F13',
        hypothesis='Compute daily cross-products once per security day. Compare Gram tolerance, held-forward scores and all signs against materializing every repeated daily feature. Both sides, state on and off.',
        tolerance='Gram atol 2e-6, rtol 1e-10. Score atol 1e-6bp rtol 1e-8. Require all signs match.')
def worker(fast):
    m=base.v.JobMeter()
    h=sha256()
    n=0
    cpu=wall=0.
    g=np.zeros(state.SHAPE)
    other=g.copy()
    test=None
    for src,bk,b in qc.blocks(192):
        c=qty.Capacity(src,bk,b)
        e=state.collect(b,c,state.market(b))
        t,p=perf_counter(),process_time()
        g+=state.moments(b,e,fast)
        wall+=perf_counter()-t
        cpu+=process_time()-p
        other+=state.moments(b,e,not fast)
        row,x,y,wt,_=e
        n+=len(row)
        base.bench.fingerprint(h,row,x,y,wt)
    np.testing.assert_allclose(g,other,rtol=1e-10,atol=2e-6)
    a,beta=state.fit(g),state.fit(other)
    ids=bk.dates(base.data.FOLD[1],base.data.FOLD[1]+1)
    future=src.block(bk,ids)
    row,x,_,_,_=state.collect(future,qty.Capacity(src,bk,future),state.market(future))
    z=np.column_stack((np.ones(len(x)),x,future.daily[row][:,state.DAILY]))
    pred=z@a.reshape(4,-1).T
    oracle=z@beta.reshape(4,-1).T
    np.testing.assert_allclose(pred,oracle,rtol=1e-8,atol=1e-6)
    np.testing.assert_array_equal(pred>=0,oracle>=0)
    base.bench.fingerprint(h,oracle if fast else pred,pred>=0)
    out=base.result(m,fast,n,h,process_time()-cpu,perf_counter()-wall)
    return dict(out,fits=8,max_bp=float(np.max(np.abs(pred-oracle))))
