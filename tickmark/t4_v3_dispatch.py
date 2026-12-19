"""Operational choice of batch size and one-thread-per-cohort concurrency on development data."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from statistics import median
from time import perf_counter,process_time
import copy,json,subprocess,sys,sqlite3
from contextlib import closing
from collections import OrderedDict
import numpy as np
from . import (t4_v3 as v,study,storage,t4_wide as w,t4_v3_features as f,t4_v3_bank as bank,
               t4_v3_factor as kernel,t4_v3_factorcheck as audit,t4_v3_pressure as pressure)
MIB=2**20
OPTIONS={15:(16,48,96,160),16:(1,2,3)}
COHORTS=('XLK','XLV','XLF')
def spec(k,batch=0):
    return v.register('Size-conditioned throughput within host RAM',['t4_v3_dispatch',*audit.MODULES],
        source=f.inputs(),k=k,options=OPTIONS[k],stage_batch=batch,cohorts=COHORTS[:1] if k==15 else COHORTS,
        projection={str(i):audit.decision(i) for i in (13,14)},sizes=f.SIZES,fold=audit.data.FOLD,forward=4,
        study='Frozen 10 views of two separate Ridge heads, wait10 minus current costs. Benchmark training with exponential moments and all-size scoring.',
        metric='Fresh worker processes, in order then reversed. Identical rows, labels, exact decisions and signs. Median total timed wall within the job and physical guards. No financial comparison.')

def replica(common):
    # A thread owns all mutable mapping caches; share the checked read-only roster, never a BLAS pool.
    c=copy.copy(common)
    c.maps=OrderedDict()
    return c

def chunk_hash(h,x):
    if x.dtype.hasobject:
        raise ValueError('Unstable objects')
    h.update(np.ascontiguousarray(x).tobytes())

def measure(task):
    bk,src,n,meter=task
    lo,hi=audit.data.FOLD
    train=bk.history(hi,hi-lo)
    test=bk.dates(hi,hi+4)
    keys=[sha256() for _ in range(7)]
    g=np.zeros((kernel.WIDTH,kernel.WIDTH))
    e=np.zeros_like(g)
    total=predicted=0
    minfree=2**64
    for b in audit.batches(src,bk,train,n):
        minfree=min(minfree,w.guard(meter)['system_available_physical_bytes'])
        x,y,weight,i,q,u=b.samples()
        total+=len(i)
        g+=kernel.gram(x,b.daily,y,weight,i)
        e+=kernel.gram(x,b.daily,y,weight*np.exp2((b.day[i].astype('d')-hi)/252.),i)
        for h,a in zip(keys,(b.ids[i],q,u,y,weight)):
            chunk_hash(h,a)
        del b,x,y,weight,i,q,u
    coef=np.column_stack([kernel.linear(g,f.design(view)) for view in audit.VIEWS]+[kernel.linear(e,f.design('F12'))])
    for b in audit.batches(src,bk,test,min(n,48)):
        minfree=min(minfree,w.guard(meter)['system_available_physical_bytes'])
        value=kernel.scores(b,coef)
        action=kernel.decide(value,b.width)
        predicted+=value.size
        chunk_hash(keys[5],value>=0.)
        chunk_hash(keys[6],action)
        del b,value,action
    return dict(cohort=bk.label,n=total,orders=predicted,rows=len(train),forward=len(test),free=minfree,
                digest=storage.digest([h.hexdigest() for h in keys]))

def worker(k,mode,batch):
    meter=v.JobMeter()
    source=f.inputs()
    shared=bank.Shared()
    books=[]
    for label in COHORTS[:1] if k==15 else COHORTS:
        c=replica(shared)
        books.append((bank.Bank(c,label),f.Source(c,source),mode if k==15 else batch,meter))
    f.compact.kernel()
    snap=w.guard(meter)
    queue=storage.read(v.path('training','progress','queue.json'))
    start=perf_counter()
    cpu=process_time()
    if k==15 or mode==1:
        result=[measure(b) for b in books]
    else:
        with ThreadPoolExecutor(max_workers=mode) as pool:
            result=list(pool.map(measure,books))
    cpu=process_time()-cpu
    wall=perf_counter()-start
    after=w.guard(meter)
    print(json.dumps(dict(k=k,mode=mode,elapsed=wall,cpu=cpu,peak=after['job_peak_commit_bytes'],
        rss=after['process_peak_working_set_bytes'],bytes=after['io_read_bytes']-snap['io_read_bytes'],
        free=min(x['free'] for x in result),digest=storage.digest([x['digest'] for x in result]),
        rows=sum(x['n'] for x in result),scores=sum(x['orders'] for x in result),full=after['elapsed_s'],
        background=queue['active'],queue=queue['trial'],probe_fits=len(books)*(2*len(audit.VIEWS)+2))))

def run(k):
    batch=0 if k==15 else choice(15)['chosen']
    meter=v.JobMeter()
    cfg=spec(k,batch)
    if not all(cfg['protocol']['projection'].values()):
        raise ValueError('Incomplete projection checks')
    with study.track(w.scope(),'fit',cfg) as t:
        dest=v.path('training','perf','dispatch-'+str(t.attempt)+'.json')
        rows=[]
        for mode in (*OPTIONS[k],*reversed(OPTIONS[k])):
            pressure.headroom(meter,1570 if k==15 else 1460+240*mode)
            cmd=[sys.executable,'-B','-u','-m','tickmark.t4_v3_dispatch','worker',str(k),str(mode),str(batch)]
            data=json.loads(subprocess.check_output(cmd,text=True).strip().splitlines()[-1])
            rows.append(data)
            storage.atomic_write(dest,dict(key=t.key,complete=False,runs=rows))
            w.emit('measure_dispatch',attempt=t.attempt,k=k,mode=mode,seconds=round(data['elapsed'],4),
                   peak=round(data['peak']/MIB),free=round(data['free']/MIB),queue=data['background'],same=rows[0]['digest']==data['digest'])
        if len({(x['digest'],x['rows'],x['scores']) for x in rows})!=1 or data['rows']==0:
            raise ValueError('Dispatch changed predictions or orders')
        metrics=[]
        for mode in OPTIONS[k]:
            used=[x for x in rows if x['mode']==mode]
            metrics.append(dict(mode=mode,elapsed=median(x['elapsed'] for x in used),cpu=median(x['cpu'] for x in used),
                peak=max(x['peak'] for x in used),rss=max(x['rss'] for x in used),minfree=min(x['free'] for x in used)))
        chosen=min((x for x in metrics if x['peak']<3*2**30 and x['minfree']>=w.MIN_FREE),key=lambda x:x['elapsed'])
        t.result=dict(k=k,batch=batch,key=t.key,attempt=t.attempt,chosen=chosen['mode'],rows=data['rows'],scores=data['scores'],
                      probe_fits=sum(x['probe_fits'] for x in rows),new_fits=0,metrics=metrics,complete=True,agree=True)
        storage.atomic_write(dest,dict(result=t.result,runs=rows))
        w.emit('dispatch',**t.result)
    storage.atomic_write(v.path('training','perf','effective-'+str(k)+'.json'),
        dict(attempt=t.attempt,hash=storage.file_hash(dest)))

def choice(k):
    pointer=v.path('training','perf','effective-'+str(k)+'.json')
    ref=storage.read(pointer)
    r=storage.read(v.checked(pointer.parent,'dispatch-'+str(ref['attempt'])+'.json',ref['hash']))['result']
    if not r['agree'] or r['k']!=k or r['attempt']!=ref['attempt'] or r['chosen'] not in OPTIONS[k]:
        raise ValueError('Wrong dispatch proof')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        row=db.execute("""SELECT d.spec,a.result FROM attempts a JOIN designs d ON d.id=a.design_id
            WHERE a.id=? AND d.id=? AND a.status='completed'""",(r['attempt'],r['key'])).fetchone()
    if row is None or storage.digest(json.loads(row[0]))!=storage.digest(spec(k,r['batch'])) or json.loads(row[1])!=r:
        raise ValueError('Unregistered dispatch setting')
    return r

if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(*map(int,sys.argv[2:]))
    else:
        for k in map(int,sys.argv[1:]):
            run(k)
