"""T4.1 prospective cost distributions for the full pre-selection candidate pool."""
from argparse import ArgumentParser
from time import perf_counter
from decimal import Decimal
from threadpoolctl import threadpool_limits
import os,gc
import numpy as np
from . import (t4_v3 as v,storage,study,t4_wide as w,t4_v3_store as disk,t4_v3_cashlesscheck as bench,
      t4_v3_compare as compare,t4_v3_cashless as phase,t4_v3_size as size,t4_v3_pressure as pressure,
      t4_v3_released as releases,t4_v3_bank as bank,t4_v3_features as f,t4_v3_safeio as safe,
      t4_v3_surface as surface,t4_v3_offer as model,t4_v3_upper as upper,t4_v3_paths as paths,t4_v3_costpaths as cost)
from .t4_sector import single_writer

GROUP='preapproval'
CODE=list(dict.fromkeys(['t4_v3_preapproval','t4_v3_cashlesscheck',*bench.MODULES]))
def settings():
    proof=bench.decisions()
    proof['cashlesscheck']=compare.verify('cashlesscheck')
    if not proof['cashlesscheck']['accepted']:
        raise ValueError('Check the full T4.1 block before training')
    return dict(proof=proof,sources=f.inputs(),batch=48,tail=upper.binary()[1]['files'],
                releases=releases.settings())

def protocol(bk,cfg,parent):
    return v.register('T4.1 all prospective costs before selection',CODE,cohort=bk.label,group=bk.sector,
        family=GROUP,source=storage.digest(bk.commits),teacher=parent,settings=cfg,range=[bk.day0,bk.stop],
        policies=cost.POLICIES,sides=w.SIDES,orders=v.SHARES,unique=paths.UNIQUE,expand=paths.ORDER.tolist(),
        features=dict(daily=model.state.DAILY.tolist(),minute='full extended + live with missing flags, open+29 only',
                      sizes='log parent, exact five prior capacity fields, size indicators, release shares and plan attributes',
                      shape=model.CONFIG.tolist()),
        policy='T4.1 is prior information only. Emit a term for every eligible candidate regardless of selection, realized order and fills. No trading, cash, position, ledger or test access.',
        training='Fit only matured earlier sessions, before every 20-session window after 30, separate cohort x schedule policy x side x scenario. Standardized Ridge penalty 1, rank<=200 fit and <=150 analysis. Warm fixed programs including immediate/wait10/capacity. F12 and F13 have only prior timestamped T4.2 OOF. Never consume their terminal predictions as history.',
        targets=model.HEADS,support='Two masks: complete execution evidence for fill, time, movement, slip, fee, zero, partial, full. Require close additionally for opportunity and net cost. Each unique issued parent one vote. Require 20 observations over 10 dates per mask. Keep unsupported heads unavailable.',
        constraints='Normalize nonnegative probabilities, bound fill by full and full+partial, bound minutes by clock, slip and fee >=0. Signed expected net is the sum of movement, opportunity, slip and fee. Numeric estimate adapter floors the debit at zero and preserves signed forecast separately.',
        calibration='Expected net plus empirical higher 95th percentile of separately matured prequential errors by exact policy, side, plan and scenario over the prior 252 sessions. Minimum 20 and 10 dates or absent.',
        storage='OOF stores the exact as-of factorization and calibration support. Recover with phase.prediction in chunks. Terminal stored only for reproducibility.')

def term(values,side,shares,when,adverse=None):
    raw=surface.term(values,side,shares,when,adverse)
    if raw is not None:
        raw['signed_cost_bps']=raw['total_cost_bps']
        raw['total_cost_bps']=str(max(Decimal(0),Decimal(raw['signed_cost_bps'])))
    return raw

def verify(bk,c,parent):
    saved=size.check(bk,c)
    if len(c.items)>len(parent.items):
        raise ValueError('Pre-approval outran its release history')
    for rec,teacher in zip(c.items,parent.items):
        if (rec['teacher']!=teacher['oof'] or rec['origin']!=teacher['origin']
                or rec['forward']!=teacher['forward'] or rec['stop']!=teacher['stop']):
            raise ValueError('Misaligned historical teacher')
    return saved

def fit_group(common,label,cfg,meter,limit=0):
    begin=perf_counter()
    bk=bank.Bank(common,label)
    parent=disk.complete(label,releases.GROUP)
    if not parent or parent.get('source')!=storage.digest(bk.commits):
        raise ValueError('Need the full release chain first')
    if parent['design']!=storage.digest(dict(stage='fit',spec=releases.protocol(bk,cfg['releases']))):
        raise ValueError('T4.2 release configuration changed')
    spec=protocol(bk,cfg,[parent['design'],parent['head']])
    folds=bk.folds()
    log=v.path('training','progress',GROUP+'-'+label+'.json')
    with (study.track(w.scope(),'fit',spec) as trial,single_writer(v.path('training','locks',label+'-'+GROUP)),
          disk.open_release(label,releases.GROUP) as teacher):
        size.check(bk,teacher)
        if len(teacher.items)!=len(folds):
            raise ValueError('Incomplete T4.2 series')
        receipt=disk.complete(label,GROUP)
        if receipt:
            if receipt['design']!=trial.key or receipt['source']!=storage.digest(bk.commits):
                raise ValueError('T4.1 identity changed')
            with disk.open_release(label,GROUP) as c:
                verify(bk,c,teacher)
                if len(c.items)!=len(folds):
                    raise ValueError('Short sealed series')
            trial.result=dict(attempt=trial.attempt,label=label,new_fits=0,new_bytes=0,complete=True,reused=True)
            return trial.result
        src=f.Source(common,cfg['sources'])
        def batches(ids):
            out=None if forecast is None else teacher.output(name)
            for j in range(0,len(ids),cfg['batch']):
                pressure.headroom(meter,1300)
                w.guard(meter)
                sl=slice(j,j+cfg['batch'])
                b=src.block(bk,ids[sl])
                yield src,b,({k:x[sl] for k,x in out.items()} if out is not None else None)
        with disk.Chain(label,GROUP,trial.key) as c:
            before=c.size_on_disk()
            verify(bk,c,teacher)
            at=len(c.items)
            hist=phase.History(bk.day0)
            forecast=name=None
            new=0
            if folds[0]>bk.day0:
                hist.advance(bk,folds[0],batches,None,save=False)
            upto=min(len(folds),at+limit) if limit else len(folds)
            for j in range(upto):
                o=folds[j]
                if hist.at!=o:
                    raise ValueError('Missing prior update')
                pressure.headroom(meter,1250)
                w.guard(meter)
                terminal=o==bk.stop
                end=o if terminal else folds[j+1]
                name='terminal' if terminal else bk.name(o)
                start=perf_counter()
                if j<at:
                    # Consume saved as-of projections for the error ring. Never refit a committed node.
                    if terminal:
                        continue
                    prior=c.output(name)
                    forecast=True
                    ids=bk.history(end,end-o)
                    offset=0
                    for _,b,oof in batches(ids):
                        k=slice(offset,offset+len(b.ids))
                        if not np.array_equal(prior['row'][k],bk.meta['row'][b.ids]):
                            raise ValueError('Wrong T4.1 checkpoint')
                        yhat,_=phase.prediction(prior,k)
                        y=list(cost.observed(src,bk,b,oof))
                        hist.tail.add(b,upper.residual(yhat,y))
                        hist.pool.ingest(b,y)
                        offset=k.stop
                    if offset!=len(ids):
                        raise ValueError('Lost observations')
                    hist.at=hist.pool.until=end
                    continue
                forecast=hist.fit()
                count=int(forecast['ready'].sum())
                info=dict(origin=o,stop=end,cutoff_ns=int(bk.cutoff(o)),terminal=terminal,forward=len(bk.dates(o,end)),
                    label=label,fits=count,teacher=teacher.items[j]['oof'],risk_supported=int(np.isfinite(forecast['q95']).sum()))
                out=None if terminal else hist.advance(bk,end,batches,forecast)
                info['seconds']=round(perf_counter()-start,6)
                c.add(name,info,forecast,out)
                new+=count
                storage.atomic_write(log,dict(group=label,phase=GROUP,trial=trial.attempt,design=trial.key,
                    pid=os.getpid(),done=j+1,total=len(folds),step=name,elapsed=round(perf_counter()-begin,3),
                    new_fits=new,meter=meter.snapshot(),**info))
                del out
            n=sum(x['fits'] for x in c.items)
            rows=sum(x['forward'] for x in c.items)
            complete=len(c.items)==len(folds)
            if complete:
                verify(bk,c,teacher)
                c.seal(arms=cost.POLICIES,source=storage.digest(bk.commits),rows=rows,fits=n,
                       sizes=v.SHARES,sides=w.SIDES,teacher=parent['head'],reason='no eligible data' if not bk.n else None)
            trial.result=dict(label=label,attempt=trial.attempt,phase=GROUP,key=trial.key,fits=n,new_fits=new,
                 new_bytes=c.size_on_disk()-before,rows=rows,origins=len(c.items),complete=complete,
                 elapsed=round(perf_counter()-begin,4),peak=meter.snapshot()['job_peak_commit_bytes'])
            return trial.result

def run(labels,limit=0):
    meter=v.JobMeter()
    pressure.headroom(meter,1800)
    common=bank.Shared()
    candidates=[k for k in common.names if k!='per_security' and disk.complete(k,releases.GROUP)]
    todo=labels or sorted(candidates,key=lambda k:(bool(disk.complete(k,GROUP)),k))
    if not todo or len(set(todo))!=len(todo) or not set(todo)<=set(candidates) or limit<0:
        raise ValueError('Missing frozen T4.2 cohort')
    cfg=settings()
    path=v.path('training','progress',GROUP+'.json')
    spec=v.register('Finite T4.1 pre-approval training queue',CODE,cohorts=todo,limit=limit,settings=cfg)
    with (single_writer(v.path('training','locks',GROUP+'-controller')),study.track(w.scope(),'fit',spec) as trial,
          safe.progress() as retry,threadpool_limits(limits=1)):
        started=perf_counter()
        completed={}
        def report(current):
            info=dict(attempt=trial.attempt,current=current,pid=os.getpid(),completed=completed,total=len(todo),
                      elapsed=round(perf_counter()-started,3),meter=meter.snapshot(),retry=retry)
            storage.atomic_write(path,info)
            return info
        for label in todo:
            pressure.headroom(meter,1760)
            report(label)
            completed[label]=result=fit_group(common,label,cfg,meter,limit)
            w.emit('preapproval_fit',**result)
            common.maps.clear()
            gc.collect()
        trial.result=dict(report(None),new_fits=0,subtrials=[r['attempt'] for r in completed.values()])
        w.emit('preapproval_end',attempt=trial.attempt,returned=len(completed))
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('labels',nargs='*')
    p.add_argument('--limit',type=int,default=0)
    args=p.parse_args()
    run(args.labels,args.limit)
