"""Order-grid performance comparisons on an immutable, exposed 20-session development block."""
from statistics import median
from contextlib import closing
from hashlib import sha256
from time import perf_counter,process_time
import gc,sys,subprocess,sqlite3,json
import numpy as np
from . import (storage,study,t4_wide as w,t4_v3 as v,t4_v3_data as data,t4_v3_bank as bank,
               t4_v3_bench as bench,t4_v3_labels as labels,t4_v3_compact as compact,t4_v3_pressure as pressure)

ROUNDS={11:'Evaluate exactly requested labels using the certified five-bar kernel, with identical two-direction fills and price arithmetic.',
        12:'Share the 20 prior sessions across all sizes. Bound scratch at one series and keep all capacity ties.'}
BASE=['t4_v3_costcheck','t4_v3_bank','t4_v3_compact','t4_v3_bench','t4_v3_project','t4_v3_labels']

def prepare(shared):
    lo,hi=data.FOLD
    for mo in sorted(set(d[:7] for d in shared.m.days[lo:hi])):
        j=shared.m.months.index(mo)
        with np.load(shared.checked(j,'rows'),allow_pickle=False) as a:
            r={k:a[k] for k in ('sample_id','day','asset','date','valid_minutes')}
        ix=np.flatnonzero((r['day']>=lo)&(r['day']<hi))
        yield j,r,ix

def worker(k,fast):
    meter=v.JobMeter()
    s=bank.Shared()
    compact.kernel()
    labels.library()
    h=sha256()
    sizes=compact.SIZES
    count=0
    total=0
    elapsed=cpu=0.
    for j,r,ids in prepare(s):
        if k==12:
            with np.load(s.checked(j,'windows'),allow_pickle=False) as f:
                vol,prev=f['vols'],f['previous']
        if k==11:
            raw=s.read(j,'sequence')
        for low in range(0,len(ids),96):
            w.guard(meter)
            ix=ids[low:low+96]
            width=r['valid_minutes'][ix]
            count+=len(ix)
            bench.fingerprint(h,r['sample_id'][ix])
            if k==11:
                steps=compact.positions(compact.anchors(r['day'][ix],width),width)
                total+=int((steps>=0).sum())*len(sizes)*4
                x=raw[ix]
                def fallback(i,q):
                    z=ix[i]
                    d=str(r['date'][z])
                    return labels.original(x[i],d,r['asset'][z],s.m.calendar[d],q)
            elif k==12:
                idx=prev[ix]
                total+=int(width.sum())*len(sizes)
            start=perf_counter()
            p=process_time()
            if k==11:
                if fast:
                    values=tuple(compact.selected(x,width,sizes,steps,z,fallback=fallback) for z in (0,1))
                else:
                    old=labels.paths(x,width,sizes,fallback=fallback)
                    values=tuple(compact.gather(old,steps,z) for z in (0,1))
                    del old
            else:
                values=compact.history(vol,idx,sizes,width,use=fast)
            cpu+=process_time()-p
            elapsed+=perf_counter()-start
            bench.fingerprint(h,*values)
            del values
    state=w.guard(meter)
    print(json.dumps(dict(round=k,use=fast,digest=h.hexdigest(),rows=count,orders=total,elapsed=elapsed,cpu=cpu,
        commit=state['job_peak_commit_bytes'],rss=state['process_peak_working_set_bytes'],read=state['io_read_bytes'])))

def spec(k):
    return v.register('T4 compact grid cost comparison',BASE,optimization=ROUNDS[k],round=k,fold=data.FOLD,
        fast=compact.binary()[1]['files'],prior=labels.compiler()[1]['files'],sizes=compact.SIZES,
        criterion='Equal SHA-256 over all requests. Faster median wall and CPU, no more than 16 MiB additional peak, two fresh processes per mode.',
        scope='ABBA, single worker. Time kernel and slicing, peak throughout. No economic selection, no new model fits.')

def run(k):
    meter=v.JobMeter()
    with study.track(w.scope(),'fit',spec(k)) as t:
        dest=v.path('training','perf','extension-'+str(t.attempt)+'.json')
        rows=[]
        for flag in '0110':
            pressure.headroom(meter,1600)
            args=[sys.executable,'-B','-u','-m','tickmark.t4_v3_costcheck','worker',str(k),flag]
            line=subprocess.check_output(args,text=True).strip().splitlines()[-1]
            row=json.loads(line)
            rows.append(row)
            storage.atomic_write(dest,dict(runs=rows,complete=False,key=t.key))
            w.emit('comparison',trial=t.attempt,round=k,mode=row['use'],seconds=round(row['elapsed'],3),
                peak=round(row['commit']/2**20,2),same=row['digest']==rows[0]['digest'])
        agree=len({(x['digest'],x['rows'],x['orders']) for x in rows})==1 and rows[0]['rows']>0
        def pair(key,measure=median):
            return [measure(x[key] for x in rows if x['use']==mode) for mode in (False,True)]
        wall=pair('elapsed')
        cpu=pair('cpu')
        peak=pair('commit',max)
        rss=pair('rss',max)
        accepted=agree and wall[1]<wall[0] and cpu[1]<cpu[0] and peak[1]<=peak[0]+16*2**20
        result=dict(attempt=t.attempt,key=t.key,round=k,rows=rows[0]['rows'],orders=rows[0]['orders'],accepted=accepted,
                    agree=agree,complete=True,elapsed=wall,cpu=cpu,peak=peak,rss=rss,new_fits=0)
        storage.atomic_write(dest,dict(result=result,runs=rows))
        t.result=result
        w.emit('decision',**result)
    if not agree:
        raise ValueError('Different labels or schedules')
    if accepted:
        storage.atomic_write(v.path('training','perf','effective-'+str(k)+'.json'),
                             dict(attempt=t.attempt,hash=storage.file_hash(dest)))
def verified(k):
    pointer=v.path('training','perf','effective-'+str(k)+'.json')
    if not pointer.is_file():
        return None
    ref=storage.read(pointer)
    f=v.checked(pointer.parent,'extension-'+str(ref['attempt'])+'.json',ref['hash'])
    packet=storage.read(f)
    r=packet['result']
    if not r['agree'] or not r['accepted'] or r['round']!=k or r['attempt']!=ref['attempt']:
        raise ValueError('Different verification')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        x=db.execute("""SELECT d.spec,a.result FROM attempts a JOIN designs d ON d.id=a.design_id
        WHERE a.id=? AND d.id=? AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
        AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?""",(r['attempt'],r['key'],w.END)).fetchone()
        if x is None or storage.digest(json.loads(x[0]))!=storage.digest(spec(k)) or json.loads(x[1])!=r:
            raise ValueError('Unregistered projection')
    return ref

if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(int(sys.argv[2]),bool(int(sys.argv[3])))
    else:
        for k in map(int,sys.argv[1:]):
            run(k)
