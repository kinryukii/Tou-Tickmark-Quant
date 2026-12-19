"""Full chronological T4.1 ABBA block: consume locked prior OOF and emit new terms and risk."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import (t4_v3_costpathscheck as cp,t4_v3_costpaths as cost,t4_v3_offer as model,t4_v3_cashless as phase,
              t4_v3_pool as pool,t4_v3_surface as surface,t4_v3_store as disk,t4_v3_upper as upper,
              t4_v3_uppercheck as uc,t4_v3_compare as audit)
from .t4_research_ten_hooks import temporary
ROUND=46
FREE=1750
MODULES=['t4_v3_cashless','t4_v3_uppercheck',*uc.MODULES]
COMPONENTS=('costpathscheck','offercheck','poolcheck','surfacecheck','uppercheck')
def decisions():
    proof={key:audit.verify(key) for key in COMPONENTS}
    if not all(v['accepted'] for v in proof.values()):
        raise ValueError('Unverified cost component')
    return proof

def design():
    return dict(parent=uc.design(),components=decisions(),
        hypothesis='Overall 20 days earlier T4.2 OOF to 20 days T4.1 pre-approval forecast, current matured update and subsequent tail. Include feature extraction, sequential reads, encoding/decoding and next refit. Check full support, all scores and upper risk within 1e-6 abs and 1e-8 relative.')

def run(fast):
    hist=phase.History(cp.base.data.FOLD[0])
    orig=model.moments
    out=[]
    ordered=[]
    n=count=0
    weights=None
    with temporary(model,'moments',lambda a,b,c,d,f:orig(a,b,c,d,fast)):
        for args in cp.blocks(limit=2):
            src,bk,b,record=args
            if b.day.min()>=cp.base.data.FOLD[1] and weights is None:
                weights,ok=hist.pool.fit(share=fast)
                if not ok.all():
                    raise ValueError('Missing T4.1 head')
                count+=int(ok.sum())
            if weights is not None:
                x,q=model.components(b)
                encoded=surface.encode(x,q,weights) if fast else surface.dense(x,q,weights)
                packed=disk.pack(encoded)
                loaded=disk.unpack(packed,disk.digest(packed))
                pred=surface.project(surface.decode(loaded) if fast else loaded,b.width)
                out.append(pred)
                n+=pred.size//10
            y=list(cost.observed(*args,fast=fast))
            if weights is not None:
                ordered.append((b.day,upper.residual(pred,y)))
            hist.pool.ingest(b,y,share=fast)
        w,ok=hist.pool.fit(share=fast)
        count+=int(ok.sum())
    d,r=(np.concatenate(v) for v in zip(*ordered,strict=True))
    tail=upper.estimate(d,r,fast)
    return [*out,tail['q95'],tail['valid'],tail['days'],w,ok],n,count

def worker(fast):
    m=cp.v.JobMeter()
    h=sha256()
    upper.kernel()
    p,t=process_time(),perf_counter()
    a,n,k=run(fast)
    wall=perf_counter()-t
    cpu=process_time()-p
    snap=cp.base.result(m,fast,n,h,process_time()-cpu,perf_counter()-wall)
    b=a
    if not fast:
        b,rows,count=run(True)
        if n!=rows or k!=count:
            raise ValueError('Changed calibration population')
    for x,y in zip(a,b,strict=True):
        if x.dtype.kind=='f':
            np.testing.assert_allclose(x,y,rtol=1e-8,atol=1e-6)
        else:
            np.testing.assert_array_equal(x,y)
        cp.base.bench.fingerprint(h,y,np.isfinite(x))
    return dict(snap,fits=k*(1 if fast else 2),digest=h.hexdigest())
