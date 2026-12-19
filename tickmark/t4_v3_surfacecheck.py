"""Full forward surface including projection, lossless persistence and reconstruction."""
from hashlib import sha256
from time import process_time,perf_counter
import numpy as np
from . import (t4_v3_costpathscheck as cp,t4_v3_costpaths as cost,t4_v3_offer as model,t4_v3_pool as pool,
                t4_v3_poolcheck as pc,t4_v3_surface as surface,t4_v3_store as disk)
ROUND=44
FREE=1740
MODULES=['t4_v3_surface','t4_v3_poolcheck',*pc.MODULES]
def design():
    return dict(parent=pc.design(),
        hypothesis='Keep one common offset per security day, exact float input per size and one block of slopes. Compare both directions, all ten constrained measures across three scenarios after zstd encode and decode. Absolute 1e-6, relative 1e-8.')
def worker(fast):
    m=cp.v.JobMeter()
    h=sha256()
    hist=pool.Pool()
    for args in cp.blocks(limit=1):
        hist.ingest(args[2],cost.observed(*args))
    coef,ready=hist.fit()
    if not ready.all():
        raise ValueError('No pilot fit')
    src,bk,last,_=args
    n=total=0
    cpu=wall=err=0.
    start=int(last.day[-1])+1
    ids=bk.dates(start,start+30)
    for i in range(0,len(ids),48):
        b=src.block(bk,ids[i:i+48])
        x,o=model.components(b)
        p,t=process_time(),perf_counter()
        if fast:
            a=surface.encode(x,o,coef)
            packet=disk.pack(a)
            y=surface.project(surface.decode(disk.unpack(packet,disk.digest(packet))),b.width)
        else:
            packet=disk.pack(surface.dense(x,o,coef))
            y=surface.project(disk.unpack(packet,disk.digest(packet)),b.width)
        wall+=perf_counter()-t
        cpu+=process_time()-p
        total+=len(packet)
        if fast:
            z=surface.project(surface.dense(x,o,coef),b.width)
        else:
            z=surface.project(surface.decode(surface.encode(x,o,coef)),b.width)
        np.testing.assert_allclose(y,z,atol=1e-6,rtol=1e-8)
        err=max(err,float(np.max(np.abs(z-y))))
        n+=y.size//10
        cp.base.bench.fingerprint(h,z if fast else y)
    return dict(cp.base.result(m,fast,n,h,process_time()-cpu,perf_counter()-wall),fits=int(ready.sum()),
         packed_bytes=total,max_error=err)
