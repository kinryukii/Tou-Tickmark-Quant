"""Finite sector, theme and ETF F13 forward training. No scoring, accounts or live routes."""
from argparse import ArgumentParser
from time import perf_counter
import gc,os
from threadpoolctl import threadpool_limits
import numpy as np
from . import (t4_v3 as v,t4_wide as w,study,storage,t4_v3_store as disk,t4_v3_features as f,t4_v3_bank as bank,
      t4_v3_pressure as pressure,t4_v3_exercise as exercise,t4_v3_state as state,t4_v3_paths as paths,
      t4_v3_size as size,t4_v3_exercisecheck as bench,t4_v3_compare as compare,t4_v3_stop as stop)
from .t4_sector import single_writer

GROUP='released'
CODE=list(dict.fromkeys(['t4_v3_released','t4_v3_exercisecheck','t4_v3_compare','t4_v3_size',
      't4_v3_store',*bench.MODULES]))
def settings():
    proof=bench.decisions()
    proof['exercisecheck']=compare.verify('exercisecheck')
    if not proof['exercisecheck']['accepted']:
        raise ValueError('Check full block before using new solver')
    return dict(sources=f.inputs(),proof=proof,batch=48,binary=stop.binary()[1]['files'],
          proof_binary=exercise.child.binary()[1]['files'],capacity=f.compact.binary()[1]['files'])

def protocol(bk,cfg):
    return v.register('F13 and matched F12 shadow releases',CODE,family=GROUP,
        cohort=bk.label,group=bk.sector,source=storage.digest(bk.commits),settings=cfg,
        range=[bk.day0,bk.stop],sides=w.SIDES,orders=v.SHARES,models=state.ARMS,decision=v.clock.POLICY,
        transition='T7 exercise only, never adjusts parent. No overlapping active orders. Expiry plus publication delay before rerelease. Unproved stops. Unsent remainder marked at close. Normal and stressed execution; extreme shares stress proof but uses its own cost. No accounts.',
        plans=paths.PLANS,unique=paths.UNIQUE,index=paths.ORDER.tolist(),
        design_columns=dict(minute=f.EXTRA,daily=state.DAILY.tolist(),state=state.STATE),
        state='Zero working by construction. Only previously expired and published fills. Raw confirmed VWAP vs reference, wait cost weighted by remaining fraction, exact released shares. No scenario-specific fee is a predictor.',
        objective='Normal lag1 wait10 child cost minus now in bp at release, release +10 and rotating admissible minute. Teacher releases use a deterministic 0..10 delay, session index plus 7*plan+3*leg modulo 11. Sum eligible weights to one per unique supported parent, submitted qty weighted children.',
        policy='Every eligible minute from release to first nonnegative, else deadline. Capacity for insufficient history. Start=-1 quantity=0 if no release, reason 0 capacity or absent, 1 trigger, 2 deadline. Arrays ordered security-day, model, side, lag, unique plan, child.',
        fit='Separate estimates per cohort, model, direction. Standardized expanding Ridge penalty 1 on all mature rows after 30 sessions, refit every 20, at least 20 plans and 10 dates. Train rank <=200, evaluate <=150. Preserve terminal coefficients separately.')

def fit_group(common,label,cfg,meter,limit=0):
    tick=perf_counter()
    bk=bank.Bank(common,label)
    spec=protocol(bk,cfg)
    path=v.path('training','progress','released-'+label+'.json')
    with study.track(w.scope(),'fit',spec) as trial,single_writer(v.path('training','locks',label+'-'+GROUP)):
        origins=bk.folds()
        receipt=disk.complete(label,GROUP)
        if receipt:
            if receipt['design']!=trial.key or receipt['source']!=storage.digest(bk.commits):
                raise ValueError('Released group identity changed')
            with disk.open_release(label,GROUP) as c:
                size.check(bk,c)
                if len(c.items)!=len(origins):
                    raise ValueError('Incomplete release')
            trial.result=dict(attempt=trial.attempt,label=label,new_fits=0,new_bytes=0,reused=True,complete=True)
            return trial.result
        src=f.Source(common,cfg['sources'])
        def batches(ids):
            for j in range(0,len(ids),cfg['batch']):
                pressure.headroom(meter,1250)
                w.guard(meter)
                yield src.block(bk,ids[j:j+cfg['batch']])
        with disk.Chain(label,GROUP,trial.key) as c:
            before=c.size_on_disk()
            saved=size.check(bk,c)
            at=len(c.items)
            hist=exercise.Past(bk,saved)
            new=0
            upto=min(len(origins),at+limit) if limit else len(origins)
            if at<upto and hist.at<origins[at]:
                hist.advance(origins[at],src,batches)
            for j in range(at,upto):
                o=origins[j]
                if o!=hist.at:
                    raise ValueError('Unaligned release')
                pressure.headroom(meter,1180)
                w.guard(meter)
                terminal=o==bk.stop
                name='terminal' if terminal else bk.name(o)
                end=o if terminal else origins[j+1]
                start=perf_counter()
                weights=hist.predict()
                count=4 if weights is not None else 0
                snapshot=hist.snapshot(weights)
                item=dict(origin=o,stop=end,cutoff_ns=int(bk.cutoff(o)),terminal=terminal,fits=count,
                          label=label,mature_days=int(hist.seen.sum()),plans=hist.n,samples=hist.samples,
                          forward=len(bk.dates(o,end)))
                orders=None if terminal else hist.advance(end,src,batches,predict=True,weights=weights)
                item['seconds']=round(perf_counter()-start,6)
                c.add(name,item,snapshot,orders)
                new+=count
                storage.atomic_write(path,dict(group=label,phase=GROUP,trial=trial.attempt,design=trial.key,
                    pid=os.getpid(),done=j+1,total=len(origins),step=name,elapsed=round(perf_counter()-tick,3),
                    new_fits=new,meter=meter.snapshot(),**item))
                del orders,snapshot
            complete=len(origins)==len(c.items)
            fits=sum(x['fits'] for x in c.items)
            rows=sum(x['forward'] for x in c.items)
            if complete:
                size.check(bk,c)
                c.seal(arms=state.ARMS,source=storage.digest(bk.commits),rows=rows,fits=fits,
                       sizes=v.SHARES,sides=w.SIDES,reason='no eligible data' if not bk.n else None)
            trial.result=dict(label=label,attempt=trial.attempt,phase=GROUP,key=trial.key,fits=fits,new_fits=new,
                 new_bytes=c.size_on_disk()-before,rows=rows,origins=len(c.items),complete=complete,
                 elapsed=round(perf_counter()-tick,4),peak=meter.snapshot()['job_peak_commit_bytes'])
            return trial.result

def run(labels,limit=0):
    meter=v.JobMeter()
    pressure.headroom(meter,1760)
    cfg=settings()
    common=bank.Shared()
    sizes={key:sum(len(p) for p in common.select(*seg)) for key,seg in common.names.items() if key!='per_security'}
    todo=labels or sorted(sizes,key=lambda k:(bool(disk.complete(k,GROUP)),not bool(disk.complete(k,'conditional')),-sizes[k],k))
    if len(set(todo))!=len(todo) or not set(todo)<=set(sizes) or limit<0:
        raise ValueError('Unknown released cohort')
    journal=v.path('training','progress','released.json')
    spec=v.register('Finite F13 confirmed release training queue',CODE,cohorts=todo,limit=limit,settings=cfg)
    with single_writer(v.path('training','locks','released-controller')),study.track(w.scope(),'fit',spec) as trial,threadpool_limits(limits=1):
        then=perf_counter()
        finished={}
        def report(current):
            info=dict(current=current,attempt=trial.attempt,completed=finished,total=len(todo),
                elapsed=round(perf_counter()-then,3),pid=os.getpid(),meter=meter.snapshot())
            storage.atomic_write(journal,info)
            return info
        for label in todo:
            pressure.headroom(meter,1620)
            report(label)
            result=fit_group(common,label,cfg,meter,limit)
            finished[label]=result
            if not result.get('reused'):
                w.emit('release_fit',**result)
            common.maps.clear()
            gc.collect()
        trial.result=dict(report(None),new_fits=0,subtrials=[r['attempt'] for r in finished.values()])
        w.emit('release_end',attempt=trial.attempt,returned=len(finished))
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('labels',nargs='*')
    p.add_argument('--limit',type=int,default=0)
    args=p.parse_args()
    run(args.labels,args.limit)
