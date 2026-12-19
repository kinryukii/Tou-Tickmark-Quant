"""Paired checks after the benchmark-only repair, with separate new coverage and unchanged slates."""
from collections import defaultdict
import gc

import numpy as np

from . import (storage,t3_long_inputs as li,t3_continuous_models as models,t3_continuous_review as intraday,
               t3_continuous_market as market,t3_deep as deep,t3_sector_plan as plan,
               t3_long_compare as paired,t3_long_secondary as secondary,t3_long_read as read,
               t3_long_metrics as mt,t3_long_same as same,t3_long_numerics as num,
               t3_long_iteration_metrics as retry,t3_long_intraday_metrics as minutes,
               t3_long_three as triple)

TASKS=('coverage','common','numerics','iterations','methods','minutes')
CONFIG={'coverage':dict(paired.CFG,three=triple.RULE,native='same long calendar, registered before continuous ETF repair',
            additional='before and after forecasts on the same identifiers and corrected labels. Separately count new ranking days; recompute RS20 comparison across the entire updated slate before isolating dates',
            rank_days='two finite scores before observing outcomes. Count gains/losses irrespective of realized coverage'),
        'common':same.RULES,'numerics':num.RULE,'iterations':retry.RULE,'methods':secondary.RULES,
        'minutes':dict(minutes.CFG,legacy='same clocks and original long pre-repair industry forecasts')}
CODES=[__file__,paired.__file__,read.__file__,secondary.__file__,secondary.scores.__file__,same.__file__,
       num.__file__,retry.__file__,minutes.__file__,models.__file__,intraday.__file__,market.__file__,
       triple.__file__,*mt.DEPS]


def design(layout,b,ek,task,*,prepared=None):
    if task not in TASKS:
        raise ValueError('Unsupported continuous assessment')
    inputs={}
    if task=='minutes':
        k,s,r,clock,ready=intraday.design(layout,b,ek)
        if prepared is not None:
            prepared['minute']=(k,s,clock,ready)
        inputs['replay']=paired.source(k,r)
        p=s['inputs']['original_design']
        roots={v:li.path(layout,v,intraday.replay.NAME,'sector',p) for v in ('training','results')}
        inputs['original']=paired.source(p,roots)
    else:
        cat=models.Catalog(layout,b,ek)
        if task=='coverage':
            k,_,r,_=deep.design(layout,b,ek)
            inputs=dict(repaired=cat.source('controls'),prior=paired.source(k,r),
                        features=cat.source('features'))
        elif task=='common':
            inputs=dict(control=cat.source('controls'),rank=cat.source('ranking'),pool=cat.source('joint-pool'))
        elif task in ('numerics','iterations'):
            inputs=dict(mlp=cat.source('ranking'),logistic=cat.source('structure'))
            if task=='iterations':
                inputs['more']=cat.source('iterations')
        else:
            inputs['control']=cat.source('controls')
            for k in (*models.core.CORE,*models.METHODS):
                if k not in ('controls','iterations'):
                    inputs[k]=cat.source(k)
    cohorts=plan.ACTIVE if task in ('coverage','minutes') else plan.PRIMARY
    return paired.identity(layout,'sector',market.NAME+'-'+task,dict(config=CONFIG[task],
            basis=market.RULES,exposure='post-coverage exploratory diagnostics, no model selection'),
            inputs,list(cohorts),CODES)


def controls(src):
    k,r,m=src
    ref=read.reference(k,r,weights=True)
    if storage.digest(ref.manifest)!=storage.digest(m):
        raise ValueError('Inconsistent reference')
    return ref


def restored(d,g,new,before):
    mask=mt.eligible(d,g)
    key='J' if g.name==plan.SHORT else 'AB34'
    measured=mask&np.isfinite(new[key])
    old=mask&np.isfinite(before[key])
    def seats(x):
        return np.bincount(g.day[x],minlength=len(d.days))>=2
    a,c=seats(measured),seats(old)
    top,path,picks=mt.selection(d,g,new[key],g.rs,mask,keep=True)
    extra=a&~c
    observed=extra&np.isfinite(path)
    indices=np.flatnonzero(extra)
    return dict(arm=key,prior_rows=int(old.sum()),current_rows=int(measured.sum()),
        prior_days=int(c.sum()),current_days=int(a.sum()),lost=int((c&~a).sum()),new_days=int(extra.sum()),
        newly_scored=int((measured&~old).sum()),no_longer_scored=int((~measured&old).sum()),
        same_candidates=int((measured&old).sum()),new_paired=int(observed.sum()),
        first_new=d.days[indices[0]] if len(indices) else None,last_new=d.days[indices[-1]] if len(indices) else None,
        new_vs_rs20=mt.average(path[extra]),all_vs_rs20=top,
        years={y:int(sum(d.days[i][:4]==y for i in indices)) for y in sorted({d.days[i][:4] for i in indices})})


def counts(d,g):
    out={}
    for field in g.x:
        rows=mt.bank.training(g,len(d.days),d.origin(len(d.days)),g.ok[field])
        first,last=(int(rows[0]),int(rows[-1])) if len(rows) else (None,None)
        out[field]=dict(rows=len(rows),dates=len(np.unique(g.day[rows])),
            first=d.days[g.day[first]] if len(rows) else None,last=d.days[g.day[last]] if len(rows) else None,
            last_mature=str(max(g.mature[rows])) if len(rows) else None)
    return out


def coverage(layout,b,ek,inputs):
    ready=market.panels(layout,b,ek)
    before,after=(controls(inputs[k]) for k in ('prior','repaired'))
    if after.origins!=before.origins:
        raise ValueError('Different outer folds')
    k,r,m=inputs['features']
    groups,paths={},{}
    for name in plan.ACTIVE:
        d=deep.Extended(layout,b,ready,name)
        g=d.broad(name)
        current,original=(read.aligned(d,g,x) for x in (after,before))
        scores=dict(current,rs20=g.rs)
        scores.update({'native'+arm:original[arm] for arm in ('J','AB8','AB34') if arm in original})
        if name!=plan.SHORT:
            stage=read.stage(d,g,k,r,expected=m['groups'][name]['manifest'],weights=True)
            scores.update(stage.values)
        rec,series=paired.compare(d,g,scores,'sector')
        rec['restored']=restored(d,g,current,original)
        rec['terminal_support']=counts(d,g)
        if name!=plan.SHORT:
            rec['three']=triple.compare(d.days,rec['contrasts'])
            rec['selection']=paired.selection_counts(stage,r['training'])
            rec['warnings']=dict(stage.warning)
            del stage
        groups[name]=rec
        paths[name]=series
        print('paired continuity',name,rec['restored']['new_days'],rec['restored']['new_paired'],flush=True)
        del d,g,scores,current,original
        gc.collect()
    paired.add_bounds('sector',groups,paths)
    return dict(scope='sector',groups=groups,calendar=ready[1]['id'],comparisons=paired.PRIMARY['sector'])


def daily(layout,b,ek,task,inputs):
    ready=market.panels(layout,b,ek)
    groups,paths={},{}
    ref=controls(inputs['control']) if 'control' in inputs else None
    for name in plan.PRIMARY:
        d=deep.Extended(layout,b,ready,name)
        g=d.broad(name)
        if task=='methods':
            values,units,_,_,audit=secondary.load(d,g,inputs,ref)
            scores=secondary.scores.diagnostic(d,g,values,units,'AB34')
            groups[name]=dict(anchor=name,control='AB34',audit=audit,models=scores)
            del values
        elif task=='numerics':
            groups[name]={k:num.inspect(d,g,k,v) for k,v in inputs.items()}
        elif task=='iterations':
            groups[name],paths[name]=retry.measure(d,g,*retry.recode(d,g,inputs))
        elif task=='common':
            primary=read.aligned(d,g,ref)
            v=dict(AB8=primary['AB8'],AB34=primary['AB34'],industry=primary['J'],rs20=g.rs)
            for label,cols in (('rank',same.RANK),('pool',[same.LEARN])):
                v.update(retry.read_stage(d,g,inputs[label],cols).values)
            groups[name]=same.compare(d,g,v)
            del v,primary
        else:
            raise ValueError('Unregistered daily comparison')
        print('reconciled',task,name,flush=True)
        del d,g
        gc.collect()
    if paths:
        bounds=mt.bounds(paths)
        for s,v in groups.items():
            v['top'].update(lower=mt.lower(bounds,s),family_size=len(paths))
    return dict(scope='sector',groups=groups)


def review(layout,b,ek,inputs,prepared):
    key,spec,clock,ready=prepared
    if key!=inputs['replay'][0] or spec['inputs']['original_design']!=inputs['original'][0]:
        raise ValueError('Stale intraday input')
    ranks=intraday.replay.ranks(clock)
    groups,series={},{}
    for name in spec['protocol']['groups']:
        d=deep.Extended(layout,b,ready,name)
        raw=d.broad(name)
        flags=intraday.replay.select_flags(ranks,raw)
        slots={}
        paths=defaultdict(list)
        for slot in spec['protocol']['slots']:
            g=intraday.replay.group(raw,'sector',clock,flags,slot)
            values,warning=minutes.fold_predictions(d,g,inputs)
            field='Short' if name==plan.SHORT else 'AB34'
            k,r,m=inputs['original']
            stage=read.stage(d,g,k,r,[field],weights=True,expected=m['groups'][g.name]['baseline']['manifest'])
            values['native']=stage.values[field]
            rec,by_day=minutes.clock(d,g,values,'sector')
            rec['warnings']=warning
            slots[str(slot)]=rec
            for field,v in by_day.items():
                paths[field].append(v)
            del g,values,stage
        paired_results,series[name]=minutes.aggregate(paths,d)
        groups[name]=dict(slots=slots,paired=paired_results,anchor=raw.target)
        print('paired minutes',name,len(slots),flush=True)
        del d,raw,flags,paths
        gc.collect()
    minutes.periods('sector',groups,series)
    return dict(scope='sector',slots=spec['protocol']['slots'],groups=groups)


def run(layout,b,ek,task,*,verify=False):
    prepared={}
    def compute(inputs):
        if task=='coverage':
            return coverage(layout,b,ek,inputs)
        if task=='minutes':
            return review(layout,b,ek,inputs,prepared['minute'])
        return daily(layout,b,ek,task,inputs)
    return paired.run_evaluation(layout,design(layout,b,ek,task,prepared=prepared),compute,verify)
