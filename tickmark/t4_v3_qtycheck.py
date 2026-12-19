"""F13 child capacity. Test both prior quantities and off-grid partial reapprovals."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import (t4_v3_childcheck as base,t4_v3_paths as paths,t4_v3_qty as qty,
               t4_v3_features as f,t4_v3_factorcheck as audit)
ROUND=33
FREE=1640
MODULES=list(dict.fromkeys(['t4_v3_qty','t4_v3_paths','t4_v3_childcheck',*base.MODULES,*audit.MODULES]))
def design():
    return dict(parent=base.design(),inputs=f.inputs(),phase='F13',
         hypothesis='Cache exact child size and date keys inside each bounded block. Reuse existing 13 sizes, compute all off-grid child quantities only on demand. No same-day volume. Hash the complete 355-minute information and deadline per pair.')
def blocks(limit=0,batch=48):
    common=base.bank.Shared()
    bk=base.bank.Bank(common,'XLK')
    src=f.Source(common,f.inputs())
    ids=bk.dates(*base.data.FOLD)
    if limit:
        ids=ids[:limit]
    for start in range(0,len(ids),batch):
        yield src,bk,src.block(bk,ids[start:start+batch])
def worker(fast):
    m=base.v.JobMeter()
    h=sha256()
    n=0
    cpu=wall=0.
    for src,bk,b in blocks(192):
        cases=[]
        for z in range(2):
            for wait in (0,10):
                paths.simulate(b.raw,b.width,z,lambda r:np.minimum(r.release+wait,r.width-1),
                    trace=lambda r,t:cases.append((r.row,r.child)))
        cases.append((np.arange(len(b.ids),dtype='i4'),np.arange(79,79+len(b.ids),dtype='i4')))
        t,p=perf_counter(),process_time()
        c=qty.Capacity(src,bk,b,fast)
        for row,size in cases:
            key=c.index(row,size)
            n+=len(row)
            which=np.unique(row*1001+size,return_index=True)[1]
            base.bench.fingerprint(h,c.info[key[which]],c.schedule[key[which]])
        wall+=perf_counter()-t
        cpu+=process_time()-p
        del c
    return base.result(m,fast,n,h,process_time()-cpu,perf_counter()-wall)
