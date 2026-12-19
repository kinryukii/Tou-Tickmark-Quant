"""End-to-end F13 block speed: raw features, warm labels, paired fit, forward policies and update."""
from time import perf_counter,process_time
from hashlib import sha256
import numpy as np
from . import (t4_v3_exercise as task,t4_v3_stopcheck as sc,t4_v3_childcheck as base,
    t4_v3_features as f,t4_v3_state as state,t4_v3_compare as bench)
ROUND=36
FREE=1700
MODULES=['t4_v3_exercise','t4_v3_stopcheck','t4_v3_learning',*sc.MODULES]
TESTS=('childcheck','pathscheck','qtycheck','statecheck','stopcheck')
def decisions():
    out={k:bench.verify(k) for k in TESTS}
    if not all(p['accepted'] for p in out.values()):
        raise ValueError('Unchecked F13 component')
    return out
def design():
    return dict(parent=sc.design(),proof=decisions(),
      hypothesis='Combined forward phase. Same batched release representation and child targets. Compare cached capacity, grouped moments, streamed stop and compiled execution against full resolver, with feature and update time included; contiguous 10+3 sessions, 48-row chunks.')
def worker(fast):
    m=base.v.JobMeter()
    c=base.bank.Shared()
    bk=base.bank.Bank(c,'XLK')
    src=f.Source(c,f.inputs())
    task.stop.kernel()
    task.child.kernel()
    f.compact.kernel()
    a=base.data.FOLD[0]
    h=sha256()
    def batches(ids):
        for j in range(0,len(ids),48):
            yield src.block(bk,ids[j:j+48])
    p,t=process_time(),perf_counter()
    hist=task.Past(bk)
    hist.at=a
    hist.advance(a+10,src,batches,fast=fast)
    w=hist.predict()
    if w is None:
        raise ValueError('Insufficient test fit')
    data=hist.advance(a+13,src,batches,predict=True,weights=w,fast=fast)
    for col in data.values():
        base.bench.fingerprint(h,col)
    out=base.result(m,fast,len(data['day']),h,p,t)
    return dict(out,fits=4,plans=hist.n,samples=hist.samples,submissions=int((data['start']>=0).sum()))
