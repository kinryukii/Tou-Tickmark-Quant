"""F13 release-to-stop timing on later days. Include partial and unfilled previous children."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import (t4_v3_state as state,t4_v3_stop as stop,t4_v3_paths as paths,t4_v3_qty as qty,
               t4_v3_qtycheck as qc,t4_v3_childcheck as base,t4_v3_statecheck as abi)
ROUND=35
FREE=1720
MODULES=['t4_v3_stop','t4_v3_statecheck',*abi.MODULES]
def design():
    return dict(parent=abi.design(),kernel=stop.binary()[1]['files'],
           hypothesis='Stream the first eligible nonnegative score or final permissible minute for all children. Compare to scoring every minute, both policies, directions and participation scenarios, including all parent totals and every release score.')
def worker(fast):
    m=base.v.JobMeter()
    h=sha256()
    g=np.zeros(state.SHAPE)
    for src,bk,b in qc.blocks(132):
        g+=state.moments(b,state.collect(b,qty.Capacity(src,bk,b),state.market(b)))
    weights=state.fit(g)
    ids=bk.dates(base.data.FOLD[1],base.data.FOLD[1]+3)
    if b.day[-1]>=bk.meta['day'][ids[0]]:
        raise ValueError('Maturity overlap')
    b=src.block(bk,ids)
    marks=state.market(b)
    cap=qty.Capacity(src,bk,b)
    if fast:
        stop.kernel()
    n=0
    def trace(r,when):
        nonlocal n
        n+=len(when)
        base.bench.fingerprint(h,r.row,r.child,r.release,*act.output)
    p,t=process_time(),perf_counter()
    for coeff in weights.reshape(4,-1):
        act=stop.Policy(b,cap,marks,coeff,fast)
        for z in (0,1):
            a=paths.simulate(b.raw,b.width,z,act,trace=trace)
            base.bench.fingerprint(h,a)
    return dict(base.result(m,fast,n,h,p,t),fits=4)
