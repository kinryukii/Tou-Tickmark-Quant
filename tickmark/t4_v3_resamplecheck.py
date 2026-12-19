"""Noncircular moving blocks. All 18.7 million integer multiplicities must match."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import t4_v3_childcheck as base,t4_v3_resample as resample
ROUND=53
FREE=1620
MODULES=['t4_v3_resample','t4_research_score','t4_v3_childcheck',*base.MODULES]
def design():
    return dict(phase='V3 evaluation CPU',n=3113,rule=resample.RULE,seed=resample.SEED,source=resample.binary()[1]['files'],
        hypothesis='Draw identical contiguous date blocks, write start/end differences and prefix once. Verify all positions including the truncated final block. Reuse the same calendar for each eligible competitor.')
def worker(fast):
    m=base.v.JobMeter()
    h=sha256()
    if fast:resample.kernel()
    n=0
    p,t=process_time(),perf_counter()
    for length in resample.RULE['blocks']:
        w=resample.weights(3113,length,fast)
        base.bench.fingerprint(h,w)
        n+=w.size
    return base.result(m,fast,n,h,p,t)
