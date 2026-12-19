"""Isolated ABBA measurements, with an independent numerical/action check on the next block."""
from contextlib import closing
from hashlib import sha256
from statistics import median
from time import perf_counter,process_time
import sys,subprocess,json,sqlite3
import numpy as np
from . import (t4_v3 as v,storage,study,t4_wide as w,t4_v3_pressure as pressure,t4_v3_data as data,
               t4_v3_bank as bank,t4_v3_bench as bench,t4_v3_features as f,t4_v3_factor as kernel)

MODULES=['t4_v3_factorcheck','t4_v3_features','t4_v3_factor','t4_v3_matrix','t4_v3_bank',
         't4_v3_compact','t4_v3_costcheck','t4_v3_reference','t4_wide_context','t3_peer_groups']
EXPERIMENTS={13:'Group daily columns in weighted moments; fit all nested views, both sides.',
             14:'Broadcast daily and minute scores then add size terms. Match every threshold and deadline.'}
VIEWS=tuple(f.columns())
TOL=1e-6
def spec(k):
    return v.register('Conditional execution feature equivalence',MODULES,method=k,hypothesis=EXPERIMENTS[k],
        source=f.inputs(),cohort='XLK',fold=data.FOLD,forward=4,sizes=f.SIZES,views=VIEWS,
        reference='Dense weighted ridge; penalty=1. Target wait10 minus current cost. Rotating 15-minute grid with anchors.',
        check='ABBA and separate untimed comparison. Identical sample and label hashes, all score signs, first actions, max abs score error <=1e-6bp. Faster median wall and CPU, full job guard unchanged.',
        weight='one per proved order, no cross-side parameter sharing. No economic selection, no production fits.')

def batches(src,bk,ids,n):
    for low in range(0,len(ids),n):
        yield src.block(bk,ids[low:low+n])

def worker(k,mode):
    meter=v.JobMeter()
    bound=f.inputs()
    shared=bank.Shared()
    src=f.Source(shared,bound)
    bk=bank.Bank(shared,'XLK')
    lo,hi=data.FOLD
    train=bk.history(hi,hi-lo)
    test=bk.dates(hi,hi+4)
    if not len(train) or not len(test) or max(bk.meta['day'][train])>=min(bk.meta['day'][test]):
        raise ValueError('Bad measurement fold')
    h=sha256()
    fast=mode==1
    verify=mode==2
    wall=cpu=err=0.
    count=predictions=0
    g=np.zeros((kernel.WIDTH,kernel.WIDTH))
    other=np.zeros_like(g)
    for b in batches(src,bk,train,48):
        w.guard(meter)
        x,y,weight,i,q,u=b.samples()
        count+=len(x)
        bench.fingerprint(h,bk.full['sample_id'][b.ids],b.width,b.daily,x,y,weight,i,q,u)
        t=perf_counter()
        p=process_time()
        g+=kernel.gram(x,b.daily,y,weight,i,fast=fast or k==14)
        if k==13:
            cpu+=process_time()-p
            wall+=perf_counter()-t
        if verify:
            other+=kernel.gram(x,b.daily,y,weight,i,fast=True)
        del x,y,weight,i,q,u,b
    def models(gram):
        return np.column_stack([kernel.linear(gram,f.design(view)) for view in VIEWS])
    t=perf_counter()
    p=process_time()
    coef=models(g)
    if k==13:
        cpu+=process_time()-p
        wall+=perf_counter()-t
    if verify:
        alt=models(other)
    for b in batches(src,bk,test,6):
        w.guard(meter)
        t=perf_counter()
        p=process_time()
        scores=kernel.scores(b,coef,fast=fast or k==13)
        action=kernel.decide(scores,b.width)
        if k==14:
            cpu+=process_time()-p
            wall+=perf_counter()-t
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite forecast')
        predictions+=scores.size
        bench.fingerprint(h,b.ids,b.width,action,scores>=0,kernel.picked(scores,action).astype('f')>=0)
        if verify:
            check=kernel.scores(b,alt,fast=True)
            err=max(err,float(np.abs(scores-check).max()))
            if err>TOL or not np.array_equal(check>=0,scores>=0) or not np.array_equal(kernel.decide(check,b.width),action):
                raise ValueError('Non-equivalent forecasts or actions '+str(err))
            del check
        del scores,action,b
    snap=w.guard(meter)
    print(json.dumps(dict(k=k,mode=mode,train=len(train),forward=len(test),rows=count,score_count=predictions,
         maximum_error_bp=err,digest=h.hexdigest(),elapsed=wall,cpu=cpu,commit=snap['job_peak_commit_bytes'],
         rss=snap['process_peak_working_set_bytes'],read=snap['io_read_bytes'],write=snap['io_write_bytes'],
         full=snap['elapsed_s'],probe_fits=2*len(VIEWS)*(1+int(verify)))))

def run(k):
    meter=v.JobMeter()
    cfg=spec(k)
    if k==14 and not decision(13):
        raise ValueError('The shared Gram implementation is not verified')
    with study.track(w.scope(),'fit',cfg) as t:
        path=v.path('training','perf','projection-'+str(t.attempt)+'.json')
        rows=[]
        for mode in (0,1,1,0,2):
            pressure.headroom(meter,1480)
            line=subprocess.check_output([sys.executable,'-B','-u','-m','tickmark.t4_v3_factorcheck',
                    'worker',str(k),str(mode)],text=True)
            row=json.loads(line.strip().splitlines()[-1])
            rows.append(row)
            storage.atomic_write(path,dict(key=t.key,complete=False,runs=rows))
            w.emit('projection',k=k,attempt=t.attempt,mode=mode,seconds=round(row['elapsed'],4),
                   mb=round(row['commit']/2**20,2),same=rows[0]['digest']==row['digest'])
        def pair(field,agg=median):
            return [agg(r[field] for r in rows if r['mode']==m) for m in (0,1)]
        wall=pair('elapsed')
        cpu=pair('cpu')
        peak=pair('commit',max)
        rss=pair('rss',max)
        agree=len({r['digest'] for r in rows})==1 and row['maximum_error_bp']<=TOL and row['rows']>0 and row['score_count']>0
        accepted=agree and wall[1]<wall[0] and cpu[1]<cpu[0] and max(peak)<3*2**30
        t.result=dict(attempt=t.attempt,key=t.key,k=k,new_fits=0,probe_fits=sum(r['probe_fits'] for r in rows),
            train=row['train'],forward=row['forward'],rows=row['rows'],predictions=row['score_count'],
            maximum_error_bp=row['maximum_error_bp'],agree=agree,elapsed=wall,cpu=cpu,peak=peak,rss=rss,
            accepted=accepted,complete=True)
        storage.atomic_write(path,dict(result=t.result,runs=rows))
        w.emit('decision',**t.result)
    if not agree:
        raise ValueError('Different labels, forecasts or actions')
    if accepted:
        storage.atomic_write(v.path('training','perf','effective-'+str(k)+'.json'),
                             dict(attempt=t.attempt,hash=storage.file_hash(path)))

def decision(k):
    pointer=v.path('training','perf','effective-'+str(k)+'.json')
    if not pointer.is_file():
        return None
    ref=storage.read(pointer)
    data=storage.read(v.checked(pointer.parent,'projection-'+str(ref['attempt'])+'.json',ref['hash']))
    r=data['result']
    if not r['accepted'] or not r['agree'] or r['k']!=k or r['attempt']!=ref['attempt']:
        raise ValueError('Incompatible performance receipt')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        pair=db.execute("""SELECT d.spec,a.result FROM attempts a JOIN designs d ON d.id=a.design_id
                 WHERE a.id=? AND d.id=? AND a.status='completed'""",(r['attempt'],r['key'])).fetchone()
    if pair is None or json.loads(pair[1])!=r or storage.digest(json.loads(pair[0]))!=storage.digest(spec(k)):
        raise ValueError('Unregistered projection')
    return ref

if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(int(sys.argv[2]),int(sys.argv[3]))
    else:
        for k in map(int,sys.argv[1:]):
            run(k)
