"""T4.1 proof sharing across directions and stress variants. Actual frozen T4.2 OOF, no returns read."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import (t4_v3 as v,storage,t4_v3_childcheck as base,t4_v3_store as disk,
      t4_v3_released as release,t4_v3_features as f,t4_v3_costpaths as cost)
ROUND=41
FREE=1680
MODULES=['t4_v3_costpaths',*release.CODE]
LABEL='semiconductors'
def proof(label=LABEL):
    a=disk.complete(label,release.GROUP)
    if not a or not a.get('head') or a['cutoff']!=v.w.END:
        raise ValueError('Missing release')
    return dict(label=label,head=a['head'],design=a['design'])
def design():
    return dict(parent=proof(),inputs=f.inputs(),phase='T4.1 fixed and prior T4.2 OOF calibration',
        fold=base.data.FOLD,hypothesis='Share identical T7 release executions for fixed timing between sides, and for all timing policies between stress and extreme, retaining all ten measures and all 40 distinct parent shapes.')
def blocks(limit=3,chunk=48,label=LABEL):
    c=base.bank.Shared()
    bk=base.bank.Bank(c,label)
    src=f.Source(c,f.inputs())
    with disk.open_release(label,release.GROUP) as chain:
        if chain.check_head()['source']!=storage.digest(bk.commits):
            raise ValueError('Wrong OOF history')
        start=base.data.FOLD[0]
        idx=next(j for j,r in enumerate(chain.items) if r['origin']==start)
        for item in chain.items[idx:idx+limit]:
            ids=bk.dates(item['origin'],item['stop'])
            oof=chain.output(item['name'])
            for j in range(0,len(ids),chunk):
                s=slice(j,j+chunk)
                yield src,bk,src.block(bk,ids[s]),{k:x[s] for k,x in oof.items()}
def worker(fast):
    m=v.JobMeter()
    h=sha256()
    n=0
    cpu=wall=0.
    for args in blocks():
        p,t=process_time(),perf_counter()
        for j,z,side,values in cost.observed(*args,fast=fast):
            base.bench.fingerprint(h,[j,z,side],values)
            n+=values.shape[0]*values.shape[1]
        wall+=perf_counter()-t
        cpu+=process_time()-p
    return base.result(m,fast,n,h,process_time()-cpu,perf_counter()-wall)
