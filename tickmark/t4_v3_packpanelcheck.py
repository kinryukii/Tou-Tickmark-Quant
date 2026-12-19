"""Trade-off between elapsed time and simultaneous, exact cost retention by decision date."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import t4_v3_childcheck as base,t4_v3_packpanel as pack
ROUND=72
FREE=1760
MODULES=['t4_v3_packpanel','t4_v3_scoring','t4_v3_childcheck',*base.MODULES]
def design():
    return dict(phase='OOF memory and replay',panels=16,k=30,n=28200,seed=1741,
        hypothesis='Compress full-precision cost strips and release after each panel instead of keeping the dense cost grid for every size. Include arbitrary launches, identical clocks and unavailable prices. Verify exact uncompressed bytes in original order.')
def worker(fast):
    rng=np.random.default_rng(1741)
    meter=base.v.JobMeter()
    h=sha256()
    n,k=28200,30
    t=p=0.
    rows=0
    src=rng.normal(size=(300,k,3,10))
    values=src[...,0].transpose(1,2,0)
    t0,p0=perf_counter(),process_time()
    units=[(pack.Costs(k,n) if fast else np.empty((k,3,n))) for _ in range(16)]
    t+=perf_counter()-t0
    p+=process_time()-p0
    for start in range(0,n,300):
        for j,x in enumerate(units):
            src[...,0]=rng.standard_t(4,size=(300,k,3))
            if j%4:
                src[:,:j+8,:,0]=src[:,:1,:,0]
            src[::7,4:8,:,0]=np.nan
            src[1,1,:,0]=-0.
            t0,p0=perf_counter(),process_time()
            x[:,:,start:start+300]=values
            t+=perf_counter()-t0
            p+=process_time()-p0
            rows+=values.size
    # Match the contiguous per-method reads in the tail code. Count only storage and traversal.
    for j,x in enumerate(units):
        for z in range(3):
            t0,p0=perf_counter(),process_time()
            y=np.ascontiguousarray(x[:,z,:])
            t+=perf_counter()-t0
            p+=process_time()-p0
            base.bench.fingerprint(h,y)
            del y
        if fast:
            units[j]=None
    return base.result(meter,fast,rows,h,process_time()-p,perf_counter()-t)
