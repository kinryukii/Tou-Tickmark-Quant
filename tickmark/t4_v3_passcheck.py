"""Score an immutable forward block, then reuse the same projection for the next matured update."""
from time import perf_counter,process_time
from hashlib import sha256
from . import (t4_v3_crosscheck as cc,t4_v3_cross as cross,t4_v3_features as f,t4_v3_history as hist,
               t4_v3 as v,t4_wide as w,t4_v3_factorcheck as audit)

ROUND=20
FREE=1650
MODULES=['t4_v3_crosscheck',*cc.MODULES]

def design():
    return dict(forecast=cc.design(),purpose='Score before processing labels, reuse raw and prior-volume projection after maturation for the next chronological fit. No in-block refitting or target exposure. Compare scores, orders, both new Gram matrices and summaries.')

def advance(history,bk,origin,stop,produce,consume,reuse):
    if not origin<stop<=bk.stop or history.at!=origin or bk.clocks[stop-1]>=bk.cutoff(stop):
        raise ValueError('Forward labels not matured at next fit')
    if not reuse:
        for block in produce():
            consume(block)
    history.ingest(produce(),origin,stop,consume=consume if reuse else None)

def worker(fast):
    meter=v.JobMeter()
    cross.library()
    src,bk,model,count,batch=cc.prepare(meter)
    test=bk.dates(cc.DAY,cc.DAY+20)
    h=hist.History(bk)
    h.start=h.at=cc.DAY
    fingerprint=sha256()
    def forward(b):
        y=cross.predict(model,b)
        audit.bench.fingerprint(fingerprint,b.ids,*y.values())
    def produce():
        for b in audit.batches(src,bk,test,batch):
            w.guard(meter)
            yield b
    before=w.guard(meter)
    t=perf_counter()
    p=process_time()
    advance(h,bk,cc.DAY,cc.DAY+20,produce,forward,fast)
    elapsed=perf_counter()-t
    cpu=process_time()-p
    state=w.guard(meter)
    audit.bench.fingerprint(fingerprint,h.g,h.exp,*h.table(),*(z[0] for z in h.windows().values()))
    return dict(fast=fast,rows=len(test),samples=int(h.samples),elapsed=elapsed,cpu=cpu,full=state['elapsed_s'],
        fits=count,peak=state['job_peak_commit_bytes'],rss=state['process_peak_working_set_bytes'],
        read=state['io_read_bytes']-before['io_read_bytes'],written=state['io_write_bytes']-before['io_write_bytes'],
        digest=fingerprint.hexdigest())
