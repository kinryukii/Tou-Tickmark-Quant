"""ABBA proof for actual OOF release paths, both sides, 3 market assumptions and 10 outcomes."""
from contextlib import nullcontext
from hashlib import sha256
from time import perf_counter,process_time
from . import t4_v3_evidencecheck as prior,t4_v3_scheduleonly as opt
cp=prior.cp
ROUND=75
FREE=1550
MODULES=['t4_v3_scheduleonly','t4_v3_evidencecheck','t4_tech_scores',*prior.MODULES]
def design():
    return dict(parent=prior.design(),origins=6,
        hypothesis='Omit the forecast-only columns of the historical capacity control. Verify every release schedule and every observed cost and fill field over six previously committed development folds, including dynamic child quantities.')
def worker(fast):
    m=cp.v.JobMeter()
    h=sha256()
    n=0
    c=cp.base.bank.Shared()
    bk=cp.base.bank.Bank(c,cp.LABEL)
    wall=cpu=0.
    with cp.disk.open_release(cp.LABEL,cp.release.GROUP) as chain,(opt.enable() if fast else nullcontext()):
        if chain.check_head()['source']!=cp.storage.digest(bk.commits):
            raise ValueError('Wrong OOF history')
        idx=next(j for j,r in enumerate(chain.items) if r['origin']==cp.base.data.FOLD[0])
        src=prior.proof.Windows(c)
        for item in chain.items[idx:idx+6]:
            ids=bk.dates(item['origin'],item['stop'])
            oof=chain.output(item['name'])
            for j in range(0,len(ids),48):
                s=slice(j,j+48)
                p,t=process_time(),perf_counter()
                b=src.block(bk,ids[s])
                y=list(cp.cost.observed(src,bk,b,{k:x[s] for k,x in oof.items()}))
                wall+=perf_counter()-t
                cpu+=process_time()-p
                cp.base.bench.fingerprint(h,b.day,b.ids,b.width,b.raw,b.schedule)
                for a,z,side,values in y:
                    cp.base.bench.fingerprint(h,[a,z,side],values)
                    n+=values.shape[0]*values.shape[1]
                del y,b
    return cp.base.result(m,fast,n,h,process_time()-cpu,perf_counter()-wall)
