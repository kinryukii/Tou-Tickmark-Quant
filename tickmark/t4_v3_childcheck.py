"""Proof-preserving speed comparison on the child execution stage."""
from hashlib import sha256
from time import process_time,perf_counter
import numpy as np
from . import (t4_v3 as v,t4_wide as w,t4_v3_bank as bank,t4_v3_batch as batch,
               t4_v3_data as data,t4_v3_child as child,t4_v3_bench as bench)
ROUND=31
FREE=1450
MODULES=['t4_v3_batch','t4_v3_child','t4_v3_labels','t4_v3_bank','t4_v3_data','t4_v3_bench']
def design():
    return dict(phase='T4.2 F13',group='XLK',dates=data.FOLD,engine=child.binary()[1]['files'],
         hypothesis='Gather a released five-minute child in one loop and exit when filled or unproved. Exact amount, coverage, notional, last confirmation. All three scenarios.')
def market():
    common=bank.Shared()
    bk=bank.Bank(common,'XLK')
    ids=bk.dates(*data.FOLD)
    return np.ascontiguousarray(bk.raw(ids),dtype='d'),bk.meta['width'][ids].astype('i4')
def result(m,fast,n,h,p,t):
    wall=perf_counter()-t
    cpu=process_time()-p
    s=w.guard(m)
    return dict(fast=fast,rows=n,fits=0,elapsed=wall,cpu=cpu,digest=h.hexdigest(),
        peak=s['job_peak_commit_bytes'],rss=s['process_peak_working_set_bytes'],
        read=s['io_read_bytes'],written=s['io_write_bytes'])
def worker(fast):
    m=v.JobMeter()
    x,width=market()
    rows=np.arange(len(x),dtype='i4')
    cases=[]
    for i in range(7):
        for total in v.SHARES:
            for mode in batch.NAMES:
                for k,a in enumerate(batch.parts(total,mode)):
                    starts=(rows*11+53*i+10*k)%width
                    qty=np.full(len(rows),a,dtype='i4')
                    for j in range(3):
                        cases.append((x,rows,starts,qty,j))
    if fast:
        child.kernel()
    run=child.fill5 if fast else batch.fill5
    h=sha256()
    p,t=process_time(),perf_counter()
    for args in cases:
        bench.fingerprint(h,*run(*args))
    return result(m,fast,len(cases)*len(rows),h,p,t)
