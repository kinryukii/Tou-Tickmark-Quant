"""Finite V3 training on every non-individual cohort; no account or test-domain imports."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from time import perf_counter
import os,gc,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from . import (t4_v3 as v,t4_wide as w,storage,study,t4_v3_store as disk,t4_v3_bank as bank,
               t4_v3_features as f,t4_v3_cross as cross,t4_v3_history as history,t4_v3_learning as learn,
               t4_v3_factorcheck as audit,t4_v3_dispatch as dispatch,t4_v3_pressure as pressure,
               t4_v3_compare as compare,t4_v3_bincheck as bins,t4_v3_passcheck as passes)
from .t4_sector import single_writer
GROUP='conditional'
CODE=list(dict.fromkeys(['t4_v3_size','t4_v3_store','t4_v3_compare','t4_v3_windowcheck','t4_v3_bincheck',
             't4_v3_passcheck',*bins.MODULES]))
def settings():
    proof={str(k):audit.decision(k) for k in (13,14)}
    for i in (15,16):
        decision=dispatch.choice(i)
        proof[str(i)]={k:decision[k] for k in ('key','attempt','chosen')}
    for k,name in enumerate(('windowcheck','crosscheck','bincheck','passcheck'),17):
        proof[str(k)]=compare.verify(name)
    if (not proof['13'] or not proof['14'] or not proof['17']['accepted'] or
        dispatch.choice(16)['batch']!=proof['15']['chosen']):
        raise ValueError('Incompatible rolling design')
    return dict(sources=f.inputs(),batch=proof['15']['chosen'],workers=proof['16']['chosen'],proof=proof,
                binary=cross.binary()[1]['files'],compiled=f.compact.binary()[1]['files'])

def protocol(label,bk,config):
    return v.register('V3 conditional multi-size development training',CODE,
            family=GROUP,cohort=label,group=bk.sector,source=storage.digest(bk.commits),settings=config,
            range=[bk.day0,bk.stop],sides=w.SIDES,orders=f.SIZES,models=learn.ARMS,
            decision=v.clock.POLICY,feature_map=f.columns(),selection_owner=f.OWNERS,minute=f.EXTRA,
            fit='First 30 sessions then every 20; rank<=200 training and rank<=150 evaluation. Expanding, rolling 252/504/756 and 252-session half-life. Terminal model never scored on its history.',
            objective='Positive normal cost in ten minutes minus current cost in bps. One vote per supported buy/sell order at 15-minute rotating anchors plus first judgement and +10. Every minute is scored until triggering, independently by size and side.',
            decomposition='Shared design and independent coefficients. Elastic Net standardized as of training only, signed KKT <=1e-9. HistGBDT and ExtraTrees on daily residuals with minute/size ridge timing. No cross-cohort fitting.',
            availability='All views zero-encode missing values. F5 and F11/F12 carry explicit availability; F1-F4 include original flags; F7-F10 own their availability fields. Matched and full supports kept for evaluation.',
            selection='Past fitted Ridge and Elastic Net strength, tree importance, contiguous five-day rotation and mean-pair omission on the previous matured inner block, plus previous five inner ranks. Order by score, break ties by column id. No selector => capacity fallback.',
            support='At least ten mature dates and twenty supported plans. Rolling thresholds apply separately. First nonnegative or hard deadline. 0 capacity/no fitted forecast, 1 direct, 2 deadline.',
            parameters=learn.CFG,mix=learn.PAIRS,weight=.5,missing='Unverified labels cannot contribute a zero or an execution.',
            layout='row,day,width,rank index shared manifest sample. start/initial/score/reason: row x order x side x arm. Time is offset from open+29, scores in bp.')

def forecast(model,block,cfg):
    return cross.predict(model,block,fast=cfg['proof']['18']['accepted'])

def merge(bk,ids,output):
    head={name:bk.meta[name][ids] if bk.n else np.empty(0,dtype=dtype)
            for name,dtype in [('row','i8'),('day','i2'),('rank','i2'),('width','i2')]}
    shape=(0,len(f.SIZES),2,len(learn.ARMS))
    if len(ids):
        if not output or not np.array_equal(np.concatenate([z[0] for z in output]),ids):
            raise ValueError('Mismatched forward order identities')
        head.update({k:np.concatenate([x[1][k] for x in output]) for k in output[0][1]})
    else:
        head.update({k:np.empty(shape,dtype=t) for k,t in
                    [('start','i2'),('initial','f'),('score','f'),('reason','u1')]})
    steps=head['start']
    ready=head['reason']>0
    if (steps.shape!=(len(ids),*shape[1:]) or (steps<0).any() or (steps>=head['width'][:,None,None,None]).any()
        or not np.array_equal(ready,np.isfinite(head['score'])) or not np.array_equal(ready,np.isfinite(head['initial']))):
        raise ValueError('Invalid causal predictions')
    return head

def check(bk,chain):
    folds=bk.folds()
    chain.validate()
    for j,r in enumerate(chain.items):
        origin=folds[j]
        stop=folds[j+1] if j+1<len(folds) else origin
        if (origin!=r['origin'] or stop!=r['stop'] or (r['terminal']!=(origin==bk.stop))
            or r['cutoff_ns']!=int(bk.cutoff(origin)) or (r['oof'] is None)!=r['terminal']
            or r['forward']!=len(bk.dates(origin,stop))):
            raise ValueError('Changed forward interval')
    if chain.items:
        state=chain.model(chain.items[-1]['name'])
        if state['asof']!=chain.items[-1]['origin']:
            raise ValueError('Mismatched checkpoint')
        return state

def fit_group(shared,label,cfg,meter,limit=0):
    start=perf_counter()
    local=dispatch.replica(shared)
    bk=bank.Bank(local,label)
    spec=protocol(label,bk,cfg)
    with study.track(w.scope(),'fit',spec) as trial,single_writer(v.path('training','locks',label+'-'+GROUP)):
        statepath=v.path('training','progress','size-'+label+'.json')
        folds=bk.folds()
        new=0
        def report(done,step,**fields):
            storage.atomic_write(statepath,dict(group=label,phase=GROUP,trial=trial.attempt,design=trial.key,
                pid=os.getpid(),done=done,total=len(folds),step=step,elapsed=round(perf_counter()-start,3),
                new_fits=new,meter=meter.snapshot(),**fields))
        bound=disk.complete(label,GROUP)
        if bound:
            if bound['design']!=trial.key or bound['source']!=storage.digest(bk.commits):
                raise ValueError('Changed completed conditional model')
            with disk.open_release(label,GROUP) as chain:
                check(bk,chain)
                if len(chain.items)!=len(folds):
                    raise ValueError('Partial sealed history')
            trial.result=dict(label=label,new_fits=0,new_bytes=0,reused=True,complete=True,attempt=trial.attempt)
            return trial.result
        src=f.Source(local,cfg['sources'])
        hist=history.History(bk)
        def batches(ids):
            for low in range(0,len(ids),cfg['batch']):
                pressure.headroom(meter,950)
                w.guard(meter)
                yield src.block(bk,ids[low:low+cfg['batch']])
        with disk.Chain(label,GROUP,trial.key) as c:
            initial=c.size_on_disk()
            saved=check(bk,c)
            offset=len(c.items)
            prior=saved['prior'] if saved else None
            until=min(len(folds),offset+limit) if limit else len(folds)
            report(offset,'restore' if offset else 'warmup')
            # Rebuild sufficient statistics from frozen input, never refit a committed node.
            for j in range(min(offset+1,len(folds))):
                o=folds[j]
                if o>hist.at:
                    ids=bk.history(o,o-hist.at) if bk.n else np.empty(0,'i8')
                    hist.ingest(batches(ids),hist.at,o)
            if saved:
                hist.scores=saved['stability']
            for i in range(offset,until):
                o=folds[i]
                if hist.at!=o:
                    raise ValueError('Missing chronological update')
                final=o==bk.stop
                end=o if final else folds[i+1]
                t=perf_counter()
                pressure.headroom(meter,1050)
                w.guard(meter)
                model,prior,count,note=learn.fit(hist,prior)
                fit_seconds=perf_counter()-t
                ids=bk.dates(o,end)
                name='terminal' if final else bk.name(o)
                item=dict(origin=o,stop=end,cutoff_ns=int(bk.cutoff(o)),terminal=final,forward=len(ids),
                          fits=count,details=note,label=label,fit_seconds=round(fit_seconds,6))
                if final:
                    payload=None
                else:
                    outputs=[]
                    def read(b):
                        outputs.append((b.ids,forecast(model,b,cfg)))
                    passes.advance(hist,bk,o,end,lambda:batches(ids),read,cfg['proof']['20']['accepted'])
                    payload=merge(bk,ids,outputs)
                    del outputs
                snapshot=dict(asof=o,model=model,prior=prior,stability=hist.scores)
                item['seconds']=round(perf_counter()-t,6)
                c.add(name,item,snapshot,payload)
                new+=count
                report(i+1,name,seconds=item['seconds'],fit_s=item['fit_seconds'],orders=len(ids)*len(f.SIZES)*2)
                del payload,model,snapshot
            total=sum(x['fits'] for x in c.items)
            rows=sum(x['forward'] for x in c.items)
            complete=len(c.items)==len(folds)
            if complete:
                check(bk,c)
                c.seal(arms=learn.ARMS,source=storage.digest(bk.commits),rows=rows,fits=total,sizes=f.SIZES,
                    sides=w.SIDES,reason='no eligible data' if not bk.n else None)
            result=dict(attempt=trial.attempt,label=label,key=trial.key,phase=GROUP,fits=total,rows=rows,
                origins=len(c.items),new_fits=new,new_bytes=c.size_on_disk()-initial,complete=complete,
                elapsed=round(perf_counter()-start,4),peak=meter.snapshot()['job_peak_commit_bytes'])
            trial.result=result
            return result

def run(labels,limit=0,cap=None):
    meter=v.JobMeter()
    pressure.headroom(meter,1650)
    cfg=settings()
    common=bank.Shared()
    ordered=[k for k in common.names if k!='per_security']
    sizes={k:sum(len(z) for z in common.select(*common.names[k])) for k in ordered}
    if labels:
        if len(set(labels))!=len(labels) or not set(labels)<=set(ordered):
            raise ValueError('Invalid conditional cohorts')
        ordered=labels
    else:
        ordered=sorted(ordered,key=lambda k:(disk.complete(k,GROUP) is not None,
            not (disk.base('training',k,GROUP)/'fits.db').is_file(),-sizes[k],k))
    workers=min(cfg['workers'],cap or cfg['workers'],len(ordered))
    if workers<1 or limit<0:
        raise ValueError('Bad worker count')
    cross.library()
    f.compact.kernel()
    record=v.path('training','progress','conditional.json')
    spec=v.register('Finite V3 conditional cohort queue',CODE,cohorts=ordered,workers=workers,settings=cfg,
        limit=limit,mode='Only estimators per cohort and side. No evaluation or economic selection.')
    with single_writer(v.path('training','locks','conditional-controller')),study.track(w.scope(),'fit',spec) as t:
        with (threadpool_limits(limits=1),bins.sharing(cfg['proof']['19']['accepted']) as cache,
              ThreadPoolExecutor(max_workers=workers) as pool):
            clock=perf_counter()
            remaining=ordered.copy()
            running={}
            finished={}
            failed={}
            def progress():
                result=dict(attempt=t.attempt,design=t.key,pid=os.getpid(),total=len(ordered),workers=workers,
                    running=list(running.values()),completed=sum(x['complete'] for x in finished.values()),
                    returned=len(finished),remaining=len(remaining),failed=failed,cache=cache,
                    new_fits=sum(x.get('new_fits',0) for x in finished.values()),
                    new_bytes=sum(x.get('new_bytes',0) for x in finished.values()),
                    elapsed=round(perf_counter()-clock,3),meter=meter.snapshot())
                storage.atomic_write(record,result)
                return result
            w.emit('conditional_queue',**progress())
            while remaining or running:
                while remaining and len(running)<workers:
                    free=meter.snapshot()['system_available_physical_bytes']//2**20
                    if free<1630+len(running)*220:
                        if running:
                            break
                        pressure.headroom(meter,1630)
                    w.guard(meter)
                    label=remaining.pop(0)
                    running[pool.submit(fit_group,common,label,cfg,meter,limit)]=label
                progress()
                done,_=wait(tuple(running),timeout=25,return_when=FIRST_COMPLETED)
                for task in done:
                    label=running.pop(task)
                    try:
                        value=task.result()
                        finished[label]=value
                        w.emit('conditional_fit',**value)
                    except Exception:
                        failed[label]=traceback.format_exc()[-2200:]
                        w.emit('conditional_error',label=label,reason=failed[label][-440:])
                        if len(failed)>=3:
                            remaining.clear()
                if done:
                    gc.collect()
            t.result=progress()
            w.emit('conditional_end',**t.result)
            if failed or len(finished)!=len(ordered) or (not limit and t.result['completed']!=len(ordered)):
                raise RuntimeError('Incomplete V3 conditional cohort run')
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('labels',nargs='*')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--workers',type=int,default=None)
    a=p.parse_args()
    run(a.labels,a.limit,a.workers)
