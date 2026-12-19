"""ABBA. The original forecast feature reader versus only the inputs required to replay."""
from hashlib import sha256
from time import perf_counter,process_time
from . import t4_v3_costpathscheck as cp,t4_v3_evidence as proof
ROUND=56
FREE=1780
MODULES=['t4_v3_evidence','t4_v3_costpathscheck',*cp.MODULES]
def design():
    return dict(parent=cp.design(),origins=4,
        hypothesis='Skip all daily feature joins, external minute controls and forecast feature reconstruction after the decision. Same raw bars, mature capacity and every scenario output on 4 archived folds.')
def worker(fast):
    m=cp.v.JobMeter()
    h=sha256()
    n=0
    c=cp.base.bank.Shared()
    bk=cp.base.bank.Bank(c,cp.LABEL)
    wall=cpu=0.
    with cp.disk.open_release(cp.LABEL,cp.release.GROUP) as chain:
        if chain.check_head()['source']!=cp.storage.digest(bk.commits):
            raise ValueError('Wrong OOF history')
        idx=next(j for j,r in enumerate(chain.items) if r['origin']==cp.base.data.FOLD[0])
        src=proof.Windows(c) if fast else cp.f.Source(c,cp.f.inputs())
        for item in chain.items[idx:idx+4]:
            ids=bk.dates(item['origin'],item['stop'])
            oof=chain.output(item['name'])
            for j in range(0,len(ids),48):
                s=slice(j,j+48)
                p,t=process_time(),perf_counter()
                b=src.block(bk,ids[s])
                wall+=perf_counter()-t
                cpu+=process_time()-p
                cp.base.bench.fingerprint(h,b.day,b.ids,b.width,b.raw,b.info,b.schedule)
                for a,z,side,y in cp.cost.observed(src,bk,b,{k:x[s] for k,x in oof.items()}):
                    cp.base.bench.fingerprint(h,[a,z,side],y)
                n+=len(b.ids)
    return cp.base.result(m,fast,n,h,process_time()-cpu,perf_counter()-wall)
