"""T4 performance experiments. Workload, equivalence checks and promotion are independent of returns."""
from argparse import ArgumentParser
from hashlib import sha256
from time import perf_counter,process_time
from statistics import median
from pathlib import Path
import sys, subprocess, json, gc, os
import numpy as np
from . import t4_v3 as v, t4_v3_data as data, storage, study, t4_wide as w
from .resources import JobMeter

def fingerprint(h,*columns):
    for a in columns:
        a=np.asarray(a)
        if a.dtype.hasobject:
            raise TypeError('Unstable hash type')
        h.update(str((a.shape,a.dtype.str)).encode())
        if a.size:
            h.update(memoryview(np.ascontiguousarray(a)).cast('B'))

def read_work(m,fast):
    lo,hi=data.FOLD
    h=sha256()
    n=0
    for month in sorted(set(d[:7] for d in m.days[lo:hi])):
        r=m.roster(month)
        ix=np.flatnonzero((r['day']>=lo)&(r['day']<hi))
        n+=len(ix)
        for side in range(2):
            if side==0 or not fast:
                fields=m.fields(month,r,'minutes',ix)
            fingerprint(h,r['sample_id'][ix],r['daily'][ix],r['valid_minutes'][ix],fields['anchor'],
                        fields['prior_count'],fields['zero'],fields['live'],(1-2*side)*fields['live'][:,:,0])
            if not fast:
                del fields
        if fast:
            del fields
    if not n:
        raise ValueError('Empty benchmark')
    return dict(rows=n,sha256=h.hexdigest())

def size_work(m,fast):
    from . import t4_v3_feeds as feeds,t4_v3_labels as labels
    h=sha256()
    n=0
    lo,hi=data.FOLD
    for month in sorted(set(d[:7] for d in m.days[lo:hi])):
        r=m.roster(month)
        raw=feeds.open_raw(m,month,r)
        ix=np.flatnonzero((r['day']>=lo)&(r['day']<hi))
        for j in range(0,len(ix),32):
            rows=ix[j:j+32]
            a=labels.for_rows(m,r,raw,rows,v.SHARES,shared=fast)
            fingerprint(h,r['sample_id'][rows],a)
            n+=len(rows)
            del a
    return dict(rows=n,sha256=h.hexdigest())

def batch_work(m,fast):
    from . import t4_v3_feeds as feeds,t4_v3_batch as batch
    h=sha256()
    n=0
    lo,hi=data.FOLD
    for month in sorted(set(d[:7] for d in m.days[lo:hi])):
        r=m.roster(month)
        raw=feeds.open_raw(m,month,r)
        ix=np.flatnonzero((r['day']>=lo)&(r['day']<hi))
        for j in range(0,len(ix),256):
            rows=ix[j:j+256]
            x=raw[rows]
            width=r['valid_minutes'][rows]
            ref,last=feeds.marks(x,width)
            for total in [10,30]:
                for mode in batch.NAMES:
                    for scenario in range(3):
                        state=batch.simulate(x,width,total,mode,scenario,incremental=fast)
                        fingerprint(h,r['sample_id'][rows],state)
                        for side in (0,1):
                            fingerprint(h,batch.metrics(state,total,ref,last,side,scenario))
            n+=len(rows)
    return dict(rows=n,sha256=h.hexdigest())

def matrix_work(m,fast):
    from . import t4_v3_feeds as feeds,t4_v3_labels as labels,t4_v3_matrix as matrix
    lo,hi=data.FOLD
    h=sha256()
    n=0
    sets=[[],list(range(8)),[*range(8),*range(26,34)],list(range(26)),list(range(34))]
    views=[np.array([*range(12),*(12+j for j in s)]) for s in sets]
    sums=[[np.zeros((len(c)+2,len(c)+2)) for c in views] for _ in range(2)]
    total=0
    checks=[[],[]]
    for month in sorted(set(d[:7] for d in m.days[lo:hi])):
        r=m.roster(month)
        raw=feeds.open_raw(m,month,r)
        ix=np.flatnonzero((r['day']>=lo)&(r['day']<hi))
        tape=m.fields(month,r,'minutes',ix)['live']
        for j in range(0,len(ix),48):
            rows=ix[j:j+48]
            a=labels.for_rows(m,r,raw,rows,(10,))
            w0=r['valid_minutes'][rows,None]
            minute=np.arange(355)
            train=r['day'][rows]<hi-4
            for side in range(2):
                c=a[:,0,side,0,:,0]
                pair=np.minimum(minute+10,w0-1)
                y=np.take_along_axis(c,pair,axis=1)-c
                eligible=np.isfinite(y)&(minute<w0-1)
                i,u=np.where(eligible)
                x=np.column_stack((np.full(len(i),np.log1p(10)),29+u,w0[i,0]-1-u,
                                   tape[j+i,u],r['daily'][rows[i]]))
                x[:,3:12:3]*=1-2*side
                np.nan_to_num(x,copy=False)
                mask=train[i]
                if mask.any():
                    gs=matrix.nested(x[mask],y[i[mask],u[mask]],1./eligible.sum(axis=1)[i[mask]],views,reuse=fast)
                    for g,d in zip(gs,sums[side],strict=True):
                        d+=g
                    total+=int(mask.sum())
                if (~mask).any():
                    checks[side].append(x[(~mask)&(u%29==0)])
            n+=len(rows)
    predictions=0
    for side in (0,1):
      z=np.concatenate(checks[side])
      predictions+=len(z)*10
      for ix,gram in zip(views,sums[side],strict=True):
        for penalty in (1.,10.):
            model=matrix.fit(gram,penalty)
            pred=(model[0]+z[:,ix]@model[1:]).ravel()
            fingerprint(h,np.rint(pred*1e6).astype('i8'),pred>=0)
    return dict(rows=n,training=total,predictions=predictions,sha256=h.hexdigest())

def parallel_work(m,fast):
    from . import t4_v3_feeds as feeds,t4_v3_labels as labels,t4_v3_matrix as matrix
    h=sha256()
    n=0
    lo,hi=data.FOLD
    for month in sorted(set(d[:7] for d in m.days[lo:hi])):
        r=m.roster(month)
        raw=feeds.open_raw(m,month,r)
        ix=np.flatnonzero((r['day']>=lo)&(r['day']<hi))
        def task(rows):
            a=labels.for_rows(m,r,raw,rows,v.SHARES)
            z=sha256()
            fingerprint(z,r['sample_id'][rows],a)
            return z.digest()
        blocks=[ix[j:j+32] for j in range(0,len(ix),32)]
        stream=matrix.bounded_map(task,blocks,m.meter,192*2**20) if fast else map(task,blocks)
        for digest in stream:
            h.update(digest)
        n+=len(ix)
    return dict(rows=n,sha256=h.hexdigest())

OPS={5:parallel_work,4:matrix_work,3:batch_work,1:read_work,2:size_work}
CODE={5:["t4_v3_data","t4_v3_feeds","t4_v3_labels","t4_v3_matrix"],4:["t4_v3_data","t4_v3_feeds","t4_v3_labels","t4_v3_matrix"],3:["t4_v3_data","t4_v3_feeds","t4_v3_batch"],1:['t4_v3_data'],2:['t4_v3_data','t4_v3_feeds','t4_v3_labels']}
def once(k,fast):
    meter=JobMeter()
    m=data.Market()
    m.meter=meter
    if k in (4,5):
        from .t4_v3_labels import library
        library()
    gc.collect()
    initial=meter.snapshot()
    start=perf_counter()
    cpu=process_time()
    answer=OPS[k](m,fast)
    elapsed=perf_counter()-start
    used=process_time()-cpu
    after=w.guard(meter)
    print(json.dumps(dict(stage=k,fast=fast,answer=answer,seconds=elapsed,cpu=used,
                      peak=after['job_peak_commit_bytes'],rss=after['process_peak_working_set_bytes'],
                      available=initial['system_available_physical_bytes'],read=after['io_read_bytes']-initial['io_read_bytes'],
                      written=after['io_write_bytes']-initial['io_write_bytes']),allow_nan=False),flush=True)

def bench(k):
    meter=JobMeter()
    extra={}
    if k in (2,4,5):
        from .t4_v3_labels import compiler
        extra['kernel']=compiler()[1]['files']
    spec=v.register('performance '+str(k),['t4_v3_bench',*CODE[k]],fold=data.FOLD,round=k,
        optimization=v.STUDY['optimizations'][k-1],order='ABBA separate processes',
        gates='identical digest and counts, median wall faster, commit growth <=10% or improved time x commit',
        matrix_control="Fold = preceding 16 sessions to update plus 4 sessions for forward numeric parity. Same actions and predicted micro-bp. No investment performance.",economic_selection=False,**extra)
    with study.track(w.scope(),'fit',spec) as t:
        results=[]
        dest=v.path('training','perf',str(t.attempt)+'.json')
        for mode in [0,1,1,0]:
            w.guard(meter)
            args=[sys.executable,'-B','-u','-m','tickmark.t4_v3_bench',str(k),'--worker',str(mode)]
            done=subprocess.run(args,check=True,stdout=subprocess.PIPE,text=True)
            r=json.loads(done.stdout.splitlines()[-1])
            results.append(r)
            storage.atomic_write(dest,dict(id=t.key,runs=results,complete=False))
            w.emit('measurement',number=k,mode=mode,time=round(r['seconds'],3),MB=round(r['peak']/2**20,1),rows=r['answer']['rows'])
        agree=all(r['answer']==results[0]['answer'] for r in results)
        def values(field):
            return [median(r[field] for r in results if r['fast']==flag) for flag in [False,True]]
        a,b=values('seconds')
        c,d=values('peak')
        passed=agree and b<a and (d<=c*1.10 or b*d<a*c)
        t.result=dict(id=t.key,attempt=t.attempt,number=k,new_fits=0,complete=True,agree=agree,accepted=passed,
                      seconds=[a,b],peak=[c,d],speedup=a/b,io=values('read'),rss=values('rss'),
                      rows=results[0]['answer']['rows'],resources=w.guard(meter,limit=5*2**30))
        storage.atomic_write(dest,dict(t.result,runs=results))
        w.emit('decision',**t.result)
        if not agree:
            raise ValueError('Optimization changed workload or results')

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('number',type=int,choices=list(OPS))
    ap.add_argument('--worker',type=int,choices=[0,1])
    a=ap.parse_args()
    if a.worker is None:
        bench(a.number)
    else:
        once(a.number,bool(a.worker))
