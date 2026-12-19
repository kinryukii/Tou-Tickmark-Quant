"""Horizon reuse, checked over an actual ETF segment and subsequent forecasts."""
import numpy as np
from hashlib import sha256
from time import perf_counter,process_time
from . import (t4_v3_history as hist,t4_v3_factorcheck as audit,t4_v3_features as f,t4_v3_bank as bank,
               t4_v3_factor as kernel,t4_v3_dispatch as dispatch,t4_v3 as v,t4_wide as w)
MODULES=['t4_v3_history','t4_v3_dispatch',*audit.MODULES]
ROUND=17
FREE=1600
LABEL='etf_SMH_1'
DAY=audit.data.FOLD[0]
def design():
    return dict(group=LABEL,end=DAY,length=756,forward=4,source=f.inputs(),batch=dispatch.choice(15)['chosen'],
            hypothesis='Compute the sufficient statistics once per block shared across 252,504,756 trading sessions. Sum each segment chronologically before the final reduction to preserve bitwise equality. Also require original direct sum agreement within 1e-6bp and identical trades.',
            model='F12 penalty 1, 13 order sizes, two directions, normal wait10 minus now. One model per horizon.')
def worker(fast):
    meter=v.JobMeter()
    shared=bank.Shared()
    src=f.Source(shared,f.inputs())
    bk=bank.Bank(shared,LABEL)
    batch=dispatch.choice(15)['chosen']
    if DAY not in bk.folds() or DAY-756<=bk.day0:
        raise ValueError('Required full windows not available')
    ids=bk.history(DAY,756)
    test=bk.dates(DAY,DAY+4)
    if not len(test) or not len(ids):
        raise ValueError('Missing dates')
    h=hist.History(bk)
    h.start=h.at=DAY-756
    # Measure the repeated and shared Gram construction inside history ingestion.
    cost=cpu=0.
    fn=kernel.gram
    def timed(*args,**kw):
        nonlocal cost,cpu
        t=perf_counter()
        p=process_time()
        out=fn(*args,**kw)
        cpu+=process_time()-p
        cost+=perf_counter()-t
        return out
    def stream():
        for b in audit.batches(src,bk,ids,batch):
            w.guard(meter)
            yield b
    kernel.gram=timed
    begin=perf_counter()
    try:
        old=h.ingest(stream(),DAY-756,DAY,reuse=fast)
    finally:
        kernel.gram=fn
    g=[r[0] for r in h.windows().values()] if fast else old
    recorded=perf_counter()-begin
    beta=np.column_stack([kernel.linear(x,f.design('F12')) for x in g])
    direct=None if fast else np.column_stack([kernel.linear(x,f.design('F12')) for x in h.direct])
    err=0.
    check=sha256()
    audit.bench.fingerprint(check,ids,beta,*g)
    for b in audit.batches(src,bk,test,4):
        scores=kernel.scores(b,beta)
        if direct is not None:
            baseline=kernel.scores(b,direct)
            err=max(err,float(np.abs(baseline-scores).max()))
            if err>1e-6 or not np.array_equal(kernel.decide(scores,b.width),kernel.decide(baseline,b.width)):
                raise ValueError('Changed original decision '+str(err))
        audit.bench.fingerprint(check,b.ids,scores,kernel.decide(scores,b.width))
    state=w.guard(meter)
    return dict(fast=fast,elapsed=cost,cpu=cpu,phase=recorded,rows=int(h.samples),plans=h.plans,
        peak=state['job_peak_commit_bytes'],rss=state['process_peak_working_set_bytes'],
        read=state['io_read_bytes'],written=state['io_write_bytes'],error=err,fits=len(g)*(2 if fast else 4),digest=check.hexdigest())
