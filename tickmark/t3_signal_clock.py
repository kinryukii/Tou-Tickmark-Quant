"""Reconstruct only the unarchived correction trees against their recorded OOF outputs."""
from collections import defaultdict
from copy import copy
import gc

import numpy as np

from . import (storage,study,t3_signal_math as sm,t3_signal_daily as daily,t3_signal_study as parent,
               t3_long_inputs as li,t3_long_metrics as mt,t3_continuous_review as current,
               t3_long_intraday_metrics as minutes,t3_review_replay as replay,
               t3_long_bank as bank,t3_long_compare as paired,t3_fold_projection as columns)
from .resources import JobMeter

RULES=dict(protocol=replay.PROTOCOL,arms=replay.CORRECTIONS,
      reason='nonterminal review weights deliberately not persisted; reconstruct the same correction only',
      strategy='no selection or change of model; fixed base OOF, replay original shallow residual trees on mature OOF errors',
      methods='Cum34 and Cum8 cumulative and Last8 final-minute; true outcome and baseline residual IC',
      validation='no change to eligibility or signs; refuse a score difference >1e-10, wrong fold or class',
      timing='only completed pre-review features. Execution price only for target. Equal review times inside each date',
      short='XLP only short ridge, no residual model; preserve baseline evidence separately',
      persistence='child fit entry counts reconstructions, no second prediction or model publication; checkpoint by group')
DEPS=[*daily.DEPS,daily.__file__,current.__file__,minutes.__file__,replay.__file__,minutes.theme.__file__,
      replay.bars.__file__,replay.base.__file__]


def get_inputs(job):
    args=job.layout,job.b,job.early
    if job.scope=='sector':
        k,meta,r,clock,ready=current.design(*args)
        items={'replay':(k,meta,r,clock)}
    else:
        items=minutes.batches(*args,'themes')
        ready=bank.Bank(job.layout,job.b)
    mapping=minutes.routes(items,job.scope)
    if set(mapping)!=set(job.mapping):
        raise ValueError('Different clock cohort')
    sources={tag:parent.bind(job,paired.source(k,r)) for tag,(k,_,r,_) in items.items()}
    clocks={tag:v[3] for tag,v in items.items()}
    ranks=replay.ranks(next(iter(clocks.values())))
    return mapping,ready,sources,clocks,ranks


def load(d,g,source):
    key,roots,report=source
    proof=report['groups'][g.name]
    base=columns.stage(d,g,key,roots,['AB8','AB34'],expected=proof['baseline']['manifest'])
    c=copy(g)
    c.decision=c.entry
    c.name+='_minute'
    c.oof=base.values
    stage=columns.stage(d,c,key,roots,expected=proof['correction']['manifest'])
    if set(stage.values)!=set(replay.CORRECTIONS):
        raise ValueError('Changed correction set')
    return c,stage


def reproduce(c,d,s,stage,work):
    tag=d.origin(s)
    if tag>=li.END or d.days[s]!=tag[:10]:
        raise ValueError('Terminal or invalid clock')
    ids=bank.forward(c,s,len(d.days))
    result=replay.residual(c,s,tag,ids,False)
    if any(v.get('last','')>=tag for v in result['stats'].values()):
        raise ValueError('Immature training outcome')
    for arm,(k,view) in replay.CORRECTIONS.items():
        yhat=result['pred'][arm]
        original=stage.values[arm][ids]
        if not np.allclose(yhat,original,rtol=0.,atol=1.e-10,equal_nan=True):
            raise ValueError('Original minute scores not reproduced '+c.name+' '+arm+' '+tag)
        a=work[arm]
        loc=a.positions(s)
        ix=a.ids[loc]
        if not len(ix):
            continue
        model=result['model'][arm]
        y0=c.oof[k][ix]
        if tuple(model['columns'])!=tuple(c.names[view]) or not np.isfinite(y0).all():
            raise ValueError('Unsupported minute replay')
        a.update(c,s,lambda x,take:y0[take]+daily.estimators.predict(model,x))
    return result['fits']


def evaluate_clock(g,d,src):
    c,stage=load(d,g,src)
    mask=mt.eligible(d,c)
    work={k:daily.Replay(d,c,stage.values[k],mask,view) for k,(_,view) in replay.CORRECTIONS.items()}
    fits=0
    folds=0
    for i,s in enumerate(d.starts):
        if not any(v.positions(s).stop>v.positions(s).start for v in work.values()):
            continue
        nf=reproduce(c,d,s,stage,work)
        if nf!=stage.receipt['folds'][i]['fits']:
            raise ValueError('Correction count changed')
        folds+=1
        fits+=nf
    out={}
    for arm,(base,view) in replay.CORRECTIONS.items():
        a=work[arm]
        series=a.evaluate(d,c)
        ix=a.ids[np.isfinite(c.y[a.ids])]
        diff=c.y[ix]-c.oof[base][ix]
        series['residual_ic']=np.column_stack([sm.spearman(len(d.days),c.day[ix],col,diff)
                                             for col in c.x[view][ix].T])
        raw=mask&c.ok[view]&np.isfinite(c.y)&c.ok['enhanced' if base=='AB34' else 'base']
        series['all_ic']=np.column_stack([sm.spearman(len(d.days),c.day[raw],col,c.y[raw])
                                         for col in c.x[view][raw].T])
        out[arm]=dict(series=series,feature_set=view,names=a.names,rows=len(a.ids),observed=len(ix),
             universe=int(mask.sum()),feature_rows=int(raw.sum()),gap=a.gap,
             moved=[int(np.any(np.abs(a.pred[:,j]-a.score[a.ids,None])>1.e-12,axis=1).sum()) for j in range(len(a.names))])
    del c,stage,work
    return out,dict(slot=g.slot,folds=folds,reconstructed=fits,
              scores=sum(z['rows'] for z in out.values()),gap=max(z['gap'] for z in out.values()))


def aggregate(d,by_slot):
    result={}
    for arm in replay.CORRECTIONS:
        entries=[(slot,v[arm]) for slot,v in by_slot.items()]
        def total(key):
            return sum(v[key] for _,v in entries)
        r=entries[0][1]
        paths={k:sm.mean(np.stack([v['series'][k] for _,v in entries])) for k in r['series']}
        fields=sm.summarize(d,r['names'],paths)
        for j,row in enumerate(fields):
            row.update(moved_scores=sum(v['moved'][j] for _,v in entries),observed_rows=total('observed'),
                       raw_ic=row['all_ic'],raw_days=row['all_ic_days'])
            row['slots']={str(slot):dict(rows=v['rows'],observed=v['observed'],
                 **{k:mt.average(p[:,j]) for k,p in v['series'].items()},
                 days=int(np.isfinite(v['series']['high'][:,j]).sum())) for slot,v in entries}
        result[arm]=dict(feature_set=r['feature_set'],fields=fields,rows=total('rows'),realized=total('observed'),
             gap=max(v['gap'] for _,v in entries),feature_rows=total('feature_rows'),universe=total('universe'))
    return result


def group(job,name,d,clock,ranks,src):
    raw=d.group(name)
    flags=replay.select_flags(ranks,raw)
    records=[]
    series={}
    spec=dict(protocol=dict(target='T3',design=li.NAME+'-paired-minute-reproduction',
                       scope='diagnostic reconstruction of existing nonterminal fits only',group=name,
                       cutoff_exclusive=li.END,rules=RULES,parameters=daily.plan.TREE),
              panel=d.id,input=src[0],manifest=storage.digest(src[2]),evaluation=job.uid,
              code=job.spec['code'])
    meter=JobMeter()
    with study.track(li.scope(job.layout),'fit',spec) as trial:
        for slot in replay.bars.SLOTS:
            g=replay.group(raw,job.scope,clock,flags,slot)
            series[slot],report=evaluate_clock(g,d,src)
            records.append(report)
            if slot==30:
                snap=meter.snapshot()
                peak=max(snap['process_peak_working_set_bytes'],snap.get('job_peak_commit_bytes') or 0)
                if snap['system_available_physical_bytes']<peak:
                    raise RuntimeError('Insufficient memory for full clock evaluation')
            del g
        count=sum(v['reconstructed'] for v in records)
        trial.result=dict(fit=trial.key,new_fits=count,reconstructions=count,new_bytes=0,new_oof=0,
                       group=name,original=src[0],slots=records,resources=meter.snapshot())
        identity=trial.key
    return dict(anchor=raw.target,methods=aggregate(d,series),replay=dict(fit=identity,count=count,slots=records))


def run(job,names):
    mapping,ready,sources,clocks,ranks=get_inputs(job)
    for name in names:
        if name==daily.plan.SHORT:
            yield name,dict(anchor=name,methods={},reason='short_model_only')
            continue
        d=daily.deep.Extended(job.layout,job.b,ready,name) if job.scope=='sector' else ready
        tag=mapping[name]
        record=group(job,name,d,clocks[tag],ranks,sources[tag])
        del d
        gc.collect()
        yield name,record
