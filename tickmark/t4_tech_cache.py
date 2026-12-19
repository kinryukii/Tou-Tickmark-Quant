"""Bound the in-process read cache for a single fund with only one stock-day per exchange session."""
from argparse import ArgumentParser
from collections import OrderedDict,defaultdict
from contextlib import closing
from hashlib import sha256
import gc,json,sqlite3
from statistics import median
from time import perf_counter,process_time
import numpy as np
from . import (storage,study,t4_tech_views as view,t4_tech_blocks as blocks,t4_tech_clock as clock,t4_wide as w)
from .resources import JobMeter
from .t4_sector import single_writer

MIB=2**20
LIMIT=6*MIB
MONTHS=tuple(f'{v//12:04d}-{v%12+1:02d}' for v in range(2013*12+7,2016*12+1))
PHASES=('intraday','smooth','denseforest','forest','sequence','pairedseq','densesequence','densepairedseq')
RULE=dict(target='T4',stage='measure single ETF lookback memory on committed opening inputs',
   cutoff_exclusive=w.END,clock=clock.POLICY,months=MONTHS,
   selection='All consecutive pre-chosen monthly blocks. Most complete single ETF, ascending symbol tie break. No labels used to select.',
   access='20 sessions per update. Prior 30 and prior 20 repeated for two sides, then forward 20. Include the last training origin.',
   protocol='SHA256 of every uncompressed grid byte for every access, including paths and features. One warm pass and median of three measured passes.',
   control=view.BUDGET,bounded=LIMIT,phases=PHASES,
   accept='identical byte digest and physical reads, cache savings at least 20 MiB, process peak falls at least 10 MiB, median CPU no more than +10 percent and wall no more than +20 percent',
   restrictions='Only single fund instruments, bounded lookback families. No thinning, no price edits or prior reuse across symbols.')
CODE=('t4_tech_cache','t4_tech_blocks','t4_tech_views','t4_tech_etf_path','t4_tech_clock')


def block(index,month):
    return w.path('training','projections',index,month)


def source(index):
    if len(index)!=64 or set(index)-set('0123456789abcdef'):
        raise ValueError('Invalid index')
    return {m:storage.file_hash(block(index,m)/'manifest.json') for m in MONTHS}


def load(index,hashes):
    records=defaultdict(list)
    layouts={}
    for m,expected in hashes.items():
        p=block(index,m)
        commit=w.verify(p,storage.digest([index,m]))
        if storage.file_hash(p/'manifest.json')!=expected or commit['month']!=m or commit['clock']!=clock.POLICY:
            raise ValueError('Wrong projection or timeline')
        if not commit['coverage'].get('days'):
            continue
        dt=blocks.dtype_of(storage.read(p/'layout.json'))
        if dt.itemsize*64>LIMIT or dt.hasobject:
            raise ValueError('Insufficient cache')
        with np.load(p/'index.npz',allow_pickle=False) as f:
            layouts[m]=(p/'grid.bin',dt,f['offset'])
            for i,(asset,day) in enumerate(zip(f['asset'],f['day'],strict=True)):
                records[str(asset)].append((int(day),m,i))
    name=min(records,key=lambda k:(-len(records[k]),k))
    selected=records[name]
    if len(selected)<500 or np.any(np.diff([a for a,_,_ in selected])<=0):
        raise ValueError('Insufficient or repeated instrument history')
    return name,selected,layouts


def windows(rows):
    dates=np.asarray([r[0] for r in rows])
    end=dates[-1]+1
    for d in [*range(dates[0]+30,end,20),end]:
        left,mid,now,right=np.searchsorted(dates,[d-30,d-20,d,d+20])
        for a,z in ((left,now),(left,now),(mid,now),(mid,now),(now,right)):
            grouped=defaultdict(list)
            for _,m,i in rows[a:z]:
                grouped[m].append(i)
            for m,pos in grouped.items():
                yield m,np.asarray(pos,dtype=np.int32)


def once(schedule,layouts,budget):
    elapsed=perf_counter()
    cpu=process_time()
    total=0
    reads=0
    cache=OrderedDict()
    digest=sha256()
    for m,positions in schedule:
        p,dt,offset=layouts[m]
        reads+=sum((m,int(r)) not in cache for r in positions)
        with p.open('rb',buffering=0) as fp:
            x=view.read_grid(fp,dt,offset,positions,cache,m,budget=budget)
        total+=len(x)
        digest.update(memoryview(x).cast('B'))
        del x
    proof=dict(signature=digest.hexdigest(),rows=total,reads=reads,cache_bytes=sum(len(v) for v in cache.values()))
    return proof,perf_counter()-elapsed,process_time()-cpu


def measure(index,mode):
    budget={'original':view.BUDGET,'compact':LIMIT}[mode]
    hashes=source(index)
    plan=dict(protocol=RULE,input=dict(index=index,hashes=hashes,mode=mode),code=w.pipeline._implementation(*CODE))
    meter=JobMeter()
    with study.track(w.scope(),'fit',plan) as trial:
        name,rows,layouts=load(index,hashes)
        schedule=list(windows(rows))
        proof=once(schedule,layouts,budget)[0]
        gc.collect()
        runs=[]
        for _ in range(3):
            item,t,cpu=once(schedule,layouts,budget)
            if item!=proof:
                raise ValueError('Non-deterministic compressed read')
            runs.append((t,cpu))
        trial.result=dict(new_bytes=0,new_fits=0,mode=mode,asset=name,days=len(rows),**proof,
                 wall=median(t for t,c in runs),cpu=median(c for t,c in runs),resources=w.guard(meter))
        w.emit('instrument_cache',attempt=trial.attempt,asset=name,days=len(rows),rows=proof['rows'],reads=proof['reads'],
            mode=mode,wall=trial.result['wall'],cpu=trial.result['cpu'],cache=proof['cache_bytes'],
            peak=trial.result['resources']['process_peak_working_set_bytes'])


def compare(a,z):
    for k in ('signature','asset','days','rows','reads'):
        if a[k]!=z[k]:
            return False
    peak='process_peak_working_set_bytes'
    return (a['cache_bytes']-z['cache_bytes']>=20*MIB and
            a['resources'][peak]-z['resources'][peak]>=10*MIB and z['cpu']<=1.1*a['cpu'] and z['wall']<=1.2*a['wall'])


def location(key):
    return w.path('training','fund-cache',key)


def certify(index,profile,serial,attempts):
    hashes=source(index)
    bindings=dict(index=index,profile=profile,serial=serial,months=hashes,receipts=attempts)
    spec=dict(protocol=dict(RULE,stage='verify ETF read cache budget'),input=bindings,code=w.pipeline._implementation(*CODE))
    with study.track(w.scope(),'fit',spec) as trial:
        results=[]
        with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
            for role,i in zip(('original','compact'),attempts,strict=True):
                row=db.execute("""SELECT d.spec,a.result FROM attempts a JOIN designs d ON a.design_id=d.id
                            WHERE a.id=? AND a.status='completed' AND d.stage='fit'
                            AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
                            AND json_extract(d.spec,'$.input.index')=? AND json_extract(d.spec,'$.input.mode')=?""",
                            (i,w.END,index,role)).fetchone()
                ref=dict(protocol=RULE,input=dict(index=index,hashes=hashes,mode=role),code=spec['code'])
                if not row or storage.digest(json.loads(row[0]))!=storage.digest(ref):
                    raise ValueError('Missing matching cache measurement')
                results.append(json.loads(row[1]))
        ok=compare(*results)
        proof=dict(spec=spec,accepted=ok,budget=LIMIT if ok else view.BUDGET)
        key=storage.digest(proof)
        dest=location(key)
        def emit(tmp):
            storage.write(tmp/'proof.json',proof)
            w.seal(tmp,key,accepted=ok)
        with single_writer(w.path('training','locks',key,'cache')):
            made=storage.publish(dest,emit)
            w.verify(dest,key)
        trial.result=dict(accepted=ok,key=key,new_fits=0,new_bytes=storage.tree_bytes(dest) if made else 0)
        w.emit('instrument_cache_end',attempt=trial.attempt,**trial.result)


def verify(key,index,profile):
    w.verify(location(key),key)
    obj=storage.read(location(key)/'proof.json')
    spec=obj['spec']
    conf=spec['input']
    if (storage.digest(obj)!=key or not obj['accepted'] or obj['budget']!=LIMIT or
        spec['code']!=w.pipeline._implementation(*CODE) or conf['index']!=index or conf['profile']!=profile or
        conf['months']!=source(index) or
        storage.digest(spec['protocol'])!=storage.digest(dict(RULE,stage='verify ETF read cache budget'))):
        raise ValueError('Unverified single-instrument cache')
    return conf['serial']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('index')
    p.add_argument('mode',choices=['original','compact','certify'])
    p.add_argument('--profile')
    p.add_argument('--serial')
    p.add_argument('--attempts',nargs=2,type=int)
    args=p.parse_args()
    if args.mode=='certify':
        if not args.profile or not args.serial or not args.attempts:
            p.error('missing trial evidence')
        certify(args.index,args.profile,args.serial,args.attempts)
    else:
        measure(args.index,args.mode)
