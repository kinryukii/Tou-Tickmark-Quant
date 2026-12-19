"""T4.1 repeated-plan matrix timing and verification with independent dense regression."""
from hashlib import sha256
from time import perf_counter,process_time
import numpy as np
from . import t4_v3_costpathscheck as cp,t4_v3_costpaths as cost,t4_v3_offer as model
ROUND=42
FREE=1680
MODULES=['t4_v3_offer','t4_v3_costpathscheck',*cp.MODULES]
def design():
    return dict(parent=cp.design(),inputs=model.CONFIG.tolist(),heads=model.HEADS,
        hypothesis='Group the 40 shadow plans by shared as-of security day when computing daily moments. Split close evidence from fill evidence. Dense oracle moments and predictions at future sessions must agree within 1e-6 absolute and 1e-8 relative, no missing changes.')

def worker(fast):
    m=cp.v.JobMeter()
    h=sha256()
    all_g={}
    all_b={}
    count=0
    wall=cpu=0.
    for args in cp.blocks(limit=2):
        b=args[2]
        x,o=model.components(b)
        for j,z,s,y0 in cost.observed(*args):
            for k,(mask,y) in enumerate(model.blocks(y0)):
                key=j,z,s,k
                cp.base.bench.fingerprint(h,mask,y)
                p,t=process_time(),perf_counter()
                a,beta=model.moments(x,o,mask,y,fast)
                wall+=perf_counter()-t
                cpu+=process_time()-p
                c,d=model.moments(x,o,mask,y,not fast)
                if key not in all_g:
                    all_g[key]=[a,beta]
                    all_b[key]=[c,d]
                else:
                    all_g[key][0]+=a
                    all_g[key][1]+=beta
                    all_b[key][0]+=c
                    all_b[key][1]+=d
                count+=mask.sum()
    src,bk,last,_=args
    day=int(last.day.max())+1
    b=src.block(bk,bk.dates(day,day+3))
    x=model.dense(*model.components(b))
    diff=0.
    for key in all_g:
        a,beta=all_g[key]
        c,d=all_b[key]
        for one,two in ((a,c),(beta,d)):
            np.testing.assert_allclose(one,two,atol=1e-6,rtol=1e-8)
        y=x@model.solve(a,beta)
        z=x@model.solve(c,d)
        diff=max(diff,float(np.max(np.abs(y-z))))
        np.testing.assert_allclose(y,z,atol=1e-6,rtol=1e-8)
        cp.base.bench.fingerprint(h,z if fast else y)
    return dict(cp.base.result(m,fast,int(count),h,process_time()-cpu,perf_counter()-wall),
                fits=2*len(all_g),max_error=diff)
