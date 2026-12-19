"""Compare complete first-crossing outputs after two admissible expanding fits."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import (t4_v3_features as f,t4_v3_bank as bank,t4_v3_factorcheck as audit,t4_v3_learning as learn,
               t4_v3_cross as cross,t4_v3_history as hist,t4_v3_dispatch as dispatch,t4_v3 as v,t4_wide as w)
MODULES=['t4_v3_learning','t4_v3_history','t4_v3_cross','t4_v3_dispatch',*audit.MODULES]
ROUND=18
FREE=1600
LABEL='XLK'
DAY=audit.data.FOLD[0]

def design():
    return dict(label=LABEL,day=DAY,warm=40,forward=20,source=f.inputs(),batch=dispatch.choice(15)['chosen'],
        kernels=cross.binary()[1]['files'],arms=learn.ARMS,params=learn.CFG,
        hypothesis='Calculate first crossings directly. Match every original saved initial and trigger score, cause and time including all side-specific local selections and mixtures; no economic scoring.')

def prepare(meter):
    shared=bank.Shared()
    src=f.Source(shared,f.inputs())
    bk=bank.Bank(shared,LABEL)
    batch=dispatch.choice(15)['chosen']
    h=hist.History(bk)
    h.at=h.start=DAY-40
    prior=None
    count=0
    for origin in (DAY-20,DAY):
        w.guard(meter)
        h.ingest(audit.batches(src,bk,bk.history(origin,20),batch),origin-20,origin)
        model,prior,fits,note=learn.fit(h,prior)
        count+=fits
    if not model or len(note['owner'])!=4 or tuple(model['coef'])!=learn.LINEAR:
        raise ValueError('Incomplete benchmark views')
    return src,bk,model,count,batch

def worker(fast):
    meter=v.JobMeter()
    cross.library()
    src,bk,model,count,batch=prepare(meter)
    test=bk.dates(DAY,DAY+20)
    digest=sha256()
    wall=cpu=0.
    n=0
    for b in audit.batches(src,bk,test,batch):
        w.guard(meter)
        t=perf_counter()
        p=process_time()
        out=cross.predict(model,b,fast=fast)
        cpu+=process_time()-p
        wall+=perf_counter()-t
        n+=out['start'].size
        audit.bench.fingerprint(digest,b.ids,b.width,*out.values())
        del b,out
    state=w.guard(meter)
    return dict(rows=n,fast=fast,elapsed=wall,cpu=cpu,full=state['elapsed_s'],fits=count,digest=digest.hexdigest(),
        peak=state['job_peak_commit_bytes'],rss=state['process_peak_working_set_bytes'],
        read=state['io_read_bytes'],written=state['io_write_bytes'])
