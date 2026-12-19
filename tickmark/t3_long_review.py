"""Per-sector, per-review daily models trained on the minute execution target, never on open-to-close proxies."""
from collections import Counter
from types import SimpleNamespace
import json
import shutil
import sys
import gc

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import (storage,study,t3_long_bank as bank,t3_long_baseline as baseline,t3_long_inputs as li,
               t3_long_runner as runner,t3_long_minutes as minute,t3_sector_plan as sectors,
               t3_sector_estimators as models)
from .resources import JobMeter
from .layout import safe_child

NAME='review'
HEAVY=False
PARAMS=dict(target='T3',design=li.NAME+'-'+NAME,cutoff_exclusive=li.END,
        history=minute.MINUTE,weights='equal session then eligible asset',
        features='prior day 8 and 34 on equal observations, fold-only top 12 histogram tree; XLP short Ridge only',
        selection='absolute date-weighted demeaned training correlations with same-clock mature outcome',
        price='same-feed review minute open ratio through fifth close minus corresponding sector return',
        fit='120 dates, 240 rows, 40 multi-stock dates, prior fold origin; separate origin and sector models',
        evaluation='paired AB34 vs AB8 and subsequent OOF-only minute correction; no leaf-fund minute substitution',
        methods=sectors.PARAMS,minimum=sectors.MINIMUM,versions=runner.VERSIONS)


def design(layout,b):
    data,_=minute.inventory(layout,b)
    spec=dict(protocol=PARAMS,source=storage.digest(b),minute=data,
              code=[storage.file_hash(f) for f in (__file__,bank.__file__,runner.__file__,
                                     baseline.__file__,models.__file__,sectors.__file__)])
    key=storage.digest(dict(stage='fit',spec=spec))
    roots={r:li.path(layout,r,NAME,key) for r in ('training','results')}
    return key,spec,roots


def site(bench,slot):
    return f'{bench}_{slot:03d}'


def get_group(d,f,bench,slot):
    t=pq.read_table(f/f'slot_{slot}.parquet',filters=[('benchmark','=',bench)],use_threads=False)
    p=d.p
    prev=bank.strings(t,'prior_clock')
    keys=bank.strings(t,'prior_id')
    ids=np.array([d.index.get(k,-1) for k in keys],dtype=int)
    day=np.array([d.clock_id[v] for v in prev],dtype=int)
    entry=bank.strings(t,'available_at')
    end=bank.strings(t,'end_at')
    asset=bank.strings(t,'asset')
    rank=np.asarray(t['rank'])
    trade=np.asarray(t['score'],bool)
    valid=ids>=0
    ix=ids[valid]
    if (np.any(d.end[ix]!=end[valid]) or np.any(d.asset[ix]!=asset[valid]) or
            np.any(day[valid]!=p.day[ix]) or np.any(p.sector[ix]!=p.code[bench]) or
            np.any(entry[valid]<=d.entry[ix]) or np.any(entry[valid]>=end[valid])):
        raise ValueError('Mismatched historical endpoints')
    cols=('custom',) if bench==sectors.SHORT else ('base','enhanced')
    names={k:sectors.feature_names(bench,k) for k in cols}
    x={k:bank.extend(p.x[k][:,:len(names[k])],ids) for k in cols}
    names['minute']=minute.history.FEATURES
    x['minute']=bank.matrix(t,'features',len(names['minute']))
    mat=bank.strings(t,'label_available_at','z')
    return bank.validate(SimpleNamespace(name=site(bench,slot),kind='minute',parent=bench,target=bench,
        ids=bank.strings(t,'sample_id'),asset=asset,rank=rank,idx=ids,day=day,trade=trade,
        fit=valid,shadow=np.zeros(len(day),bool),decision=prev,entry=entry,end=end,y=t['y'].to_numpy(),
        mature=mat,own=np.full(len(day),np.nan),own_mature=mat,reason=bank.strings(t,'missing_reason'),
        names=names,x=x,prior=keys,slot=slot))


def fit(g,start,origin,test,terminal):
    short=g.parent==sectors.SHORT
    arms=({'Short':('ridge','custom')} if short else
          {'EN8':('en','base'),'Tree8':('tree','base'),'EN34':('en','enhanced'),
           'Tree34':('tree','enhanced'),'Selected':('hist','selected')})
    use=g.ok['custom'] if short else g.ok['base'] & g.ok['enhanced']
    ids=bank.training(g,start,origin,use)
    stats,ok=models.support(g.day[ids])
    pred,reason,trained,chosen={},{},{},[]
    if len(ids):
        stats['last']=str(max(g.mature[ids]))
    valid=use[test]
    if ok:
        w=bank.date_weights(g.day[ids])
        if not short:
            sel,_=bank.select(g.x['enhanced'][ids],g.y[ids],g.day[ids],12)
            chosen=sel.tolist()
    for k,(method,view) in arms.items():
        pred[k]=np.full(len(test),np.nan)
        reason[k]=np.where(valid,2,1).astype(np.uint8)
        if not ok:
            continue
        if view=='selected':
            x=g.x['enhanced'][:,sel]
            cols=tuple(sectors.ENHANCED[i] for i in sel)
        else:
            x=g.x[view]
            cols=g.names[view]
        trained[k]=models.fit(method,cols,x[ids],g.y[ids],w)
        pred[k][valid]=models.predict(trained[k],x[test[valid]])
        reason[k][valid]=0
    if not short:
        for suffix in ('8','34'):
            a,c='EN'+suffix,'Tree'+suffix
            pred['AB'+suffix]=.5*(pred[a]+pred[c])
            reason['AB'+suffix]=np.maximum(reason[a],reason[c])
    return dict(pred=pred,status=reason,stats=dict(daily=stats),units={k:'review_excess_return' for k in pred},
                selected=chosen,fits=len(trained),model=trained)


def schedule(slots):
    return [(bench,slot) for slot in sorted(map(int,slots))
            for bench in ('XLK',*(s for s in sectors.ACTIVE if s!='XLK'))]


def save_group(g,d,records,roots,key,verify):
    result=dict(fit=key,group=g.name,target=g.target,folds=records,eligible=int(g.trade.sum()),
            rows=len(g.day),summary=dict(matched=int(np.sum(g.fit & g.trade)),
            input_and_label=int(np.sum(g.trade & g.fit & g.ok['minute'] & np.isfinite(g.y)))),
            total_fits=sum(r['fits'] for r in records),final=records[-1]['fits'])
    dest=roots['training']/g.name/'summary'
    if not verify:
        storage.publish(dest,lambda f:storage.write(f/'fit.json',result))
    if storage.digest(storage.read(dest/'fit.json'))!=storage.digest(result):
        raise ValueError('Changed review group')
    return dict(manifest=storage.digest(result),fits=result['total_fits'],final=result['final'],
                rows=result['rows'],eligible=result['eligible'])


def run(layout,b,*,verify=False,probe=False,slots=None):
    key,spec,roots=design(layout,b)
    meter=JobMeter()
    with study.track(li.scope(layout),'fit',spec) as trial,threadpool_limits(limits=1):
        li.record(trial)
        if key!=trial.key:
            raise ValueError('Wrong minute registration')
        f,m=minute.verified(layout,spec['minute'])
        d=bank.Bank(layout,b,leaves=False)
        if m['version']!=d.meta['version']:
            raise ValueError('Mismatched minute source')
        before=sum(storage.tree_bytes(v) for v in roots.values())
        n=0
        groups={}
        tasks=schedule(m['slots'])
        which=sys.modules[__name__]
        if (not verify and not (roots['training']/'probe'/'budget.json').is_file()) or probe:
            g=get_group(d,f,*tasks[0])
            rec=runner.checkpoint(d,g,which,d.starts[-1],key,roots,verify=verify)
            n+=rec['created']
            snap=meter.snapshot()
            free=shutil.disk_usage(roots['training']).free
            size=sum(storage.tree_bytes(root/g.name/rec['tag']) for root in roots.values())
            count=len(tasks)*len(d.windows())
            budget=dict(system=snap,group=g.name,origin=rec['tag'],elapsed_fold_s=rec['elapsed_s'],
                fits=rec['fits'],thread_count=1,estimated_bytes=count*size,
                estimated_upper_s=round(count*rec['elapsed_s']),disk_free=free)
            print('probe',json.dumps(budget),flush=True)
            if (not rec['fits'] or free<2*count*size or
                    snap['system_available_physical_bytes']<(snap['job_peak_commit_bytes'] or snap['process_peak_working_set_bytes'])):
                raise RuntimeError('Minute probe not ready for batch')
            if not verify:
                storage.publish(roots['training']/'probe',lambda f:storage.write(f/'budget.json',budget))
            del g
        if not probe:
            if slots and not set(slots)<=set(map(int,m['slots'])):
                raise ValueError('Unknown review slot')
            for bench,slot in tasks:
                if slots and slot not in slots:
                    continue
                g=get_group(d,f,bench,slot)
                records=[]
                for s in d.windows():
                    r=runner.checkpoint(d,g,which,s,key,roots,verify=verify)
                    n+=r.pop('created')
                    r.pop('elapsed_s')
                    records.append(r)
                groups[g.name]=save_group(g,d,records,roots,key,verify)
                if not verify:
                    print(g.name,groups[g.name]['fits'],round(meter.snapshot()['elapsed_s']),flush=True)
                del g
                gc.collect()
            if not slots:
                dest=roots['training']/'summary'
                value=dict(fit=key,source=m['id'],groups=groups)
                if not verify:
                    storage.publish(dest,lambda f:storage.write(f/'fit.json',value))
                if storage.digest(storage.read(dest/'fit.json'))!=storage.digest(value):
                    raise ValueError('Changed review summary')
        after=sum(storage.tree_bytes(v) for v in roots.values())
        trial.result=dict(fit=key,new_fits=n,total_fits=sum(v['fits'] for v in groups.values()),
            groups=list(groups),manifest=storage.digest(groups),new_bytes=after-before,resources=meter.snapshot())
        print(key,'fits',n,'groups',len(groups),'bytes',after-before,meter.snapshot(),flush=True)
        return trial.result
