"""Clock-for-clock historical review comparisons. Each session has equal final weight."""
from collections import Counter,defaultdict
from copy import copy
import gc

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import (t3_deep as deep,t3_long_bank as bank,t3_sector_plan as plan,t3_long_metrics as mt,
               t3_long_read as read,t3_long_compare as paired,t3_long_review as native,
               t3_review_replay as replay,t3_review_bars as bars,t3_theme_review as theme)

NAME='paired-intraday'
PAIRS=(('Cum34','AB34'),('Cum8','AB8'),('Last8','AB8'),('Cum8','Last8'),('Cum34','Cum8'),
       ('AB34','AB8'),('Selected','AB34'))
PRIMARY=('Cum34-AB34','Cum8-Last8')
CFG=dict(method=mt.RULES,comparison=PAIRS,other=['Peer14-AB34','AB34-native','Short-native'],
         slots=bars.SLOTS,primary=PRIMARY,subsets='all shared forecasts and separately all minutes observed',
         aggregation='equal eligible stocks within slot, then clocks within date, then dates. No clock selection',
         clock='completed inputs strictly before execution minute, retain missing execution outcomes',
         legacy='2019 onward fitted review controls, require identical prior identity, same endpoint and review',
         claims='clock effects and eligibility, no simultaneous portfolio or capital feasibility claim')


def batches(layout,b,ek,scope):
    if scope=='sector':
        return {'replay':replay.design(layout,b,ek,scope)}
    if scope!='themes':
        raise ValueError('Unknown minute study scope')
    return {batch:theme.design(layout,b,ek,scope,batch=batch) for batch in theme.BATCHES}


def routes(items,scope):
    mapping={}
    shared=set()
    for tag,(_,ds,_,clocks) in items.items():
        shared.add(clocks['shared'][1]['id'])
        if (set(clocks)!={'shared',scope} or tuple(ds['protocol']['slots'])!=tuple(bars.SLOTS)
            or clocks['shared'][1]['calendar']!=clocks[scope][1]['calendar']):
            raise ValueError('Clock and session mismatch')
        for group in ds['protocol']['groups']:
            if group in mapping:
                raise ValueError('Repeated review group')
            mapping[group]=tag
    if len(shared)!=1 or (set(mapping)!=set(plan.ACTIVE) if scope=='sector' else
            len(mapping)!=36 or sum(n.startswith('fund_') for n in mapping)!=27):
        raise ValueError('Unpaired historical cohorts')
    return mapping


def design(layout,b,ek,scope):
    items=batches(layout,b,ek,scope)
    mapping=routes(items,scope)
    inputs={tag:paired.source(k,r) for tag,(k,_,r,_) in items.items()}
    if scope=='sector':
        k,_,r=native.design(layout,b)
        inputs['native']=paired.source(k,r)
    return paired.identity(layout,scope,NAME,CFG,inputs,list(mapping),
                     [__file__,paired.__file__,read.__file__,replay.__file__,theme.__file__,*mt.DEPS])


def attach_native(g,original,field,stage):
    if len(set(original.prior[original.fit]))!=int(original.fit.sum()):
        raise ValueError('Duplicate eligible prior review keys')
    original_index=np.flatnonzero(original.fit)
    ix=pc.index_in(pa.array(g.prior,type=pa.string()),value_set=pa.array(original.prior[original_index],type=pa.string()))
    use=ix.is_valid().to_numpy(zero_copy_only=False)
    index=original_index[pc.drop_null(ix).to_numpy()]
    if any(not np.array_equal(getattr(g,k)[use],getattr(original,k)[index])
           for k in ('asset','entry','end','decision')):
        raise ValueError('Different review window')
    v,w=g.y[use],original.y[index]
    both=np.isfinite(v)&np.isfinite(w)
    delta=np.abs(v[both]-w[both])
    out=np.full(len(g.ids),np.nan)
    out[use]=stage.values[field][index]
    return out,dict(linked=len(index),observed=int(both.sum()),different=int((delta>1e-10).sum()),
                   maximum=float(max(delta,default=0.)),legacy_missing=int((np.isfinite(v)&~np.isfinite(w)).sum()))


def fold_predictions(d,g,inputs):
    key,roots,receipt=inputs['replay']
    ref=receipt['groups'][g.name]
    z=read.stage(d,g,key,roots,expected=ref['baseline']['manifest'],weights=True)
    warning=z.warning
    values=z.values
    if g.parent!=plan.SHORT:
        c=copy(g)
        c.name=g.name+'_minute'
        c.decision=g.entry
        other=read.stage(d,c,key,roots,expected=ref['correction']['manifest'],weights=True)
        values.update(other.values)
        warning.update(other.warning)
        for arm,(reference,view) in replay.CORRECTIONS.items():
            use=np.isfinite(values[arm])
            if np.any(use&(~np.isfinite(values[reference])|~g.ok[view])):
                raise ValueError('Invented residual correction')
    return values,dict(warning)


def clock(d,g,values,scope):
    mask=mt.eligible(d,g)
    observed=np.isfinite(g.y)
    full=g.coverage==1.
    use=mask&g.ok['minute']
    summary=dict(coverage=dict(possible=g.eligible_original,removed_before_score=g.excluded,
          forward=int(mask.sum()),target=int((mask&observed).sum()),minute=int(use.sum()),
          matched=int((use&observed).sum()),complete_path=int((use&observed&full).sum()),
          last_print_age_at_most_one=int((use&(g.lag<=1)).sum()),
          reasons=dict(Counter(str(v or 'ok') for v in g.reason[mask]))),
          points={k:mt.point(d,g,v,g.y,mask) for k,v in values.items()},contrasts={})
    pairs=(('Short','native'),) if g.parent==plan.SHORT else (
        *PAIRS,('AB34','native') if scope=='sector' else ('Peer14','AB34'))
    paths={}
    for a,b in pairs:
        k=a+'-'+b
        error,delta=mt.errors(d,g,values[a],values[b],g.y,mask)
        q=dict(error=error)
        paths[k+'/mae']=delta
        if k in PRIMARY or k in ('AB34-AB8','Peer14-AB34'):
            top,net,_=mt.selection(d,g,values[a],values[b],mask)
            q['top']=top
            paths[k+'/top']=net
        if k in PRIMARY:
            clean,path=mt.errors(d,g,values[a],values[b],g.y,mask&full)
            q['dense_error']=clean
            paths[k+'/dense_mae']=path
        summary['contrasts'][k]=q
    return summary,paths


def combine(paths):
    m=np.vstack(paths)
    count=np.isfinite(m).sum(axis=0)
    result=np.divide(np.nansum(m,axis=0),count,out=np.full(m.shape[1],np.nan),where=count>0)
    return result,dict(days=int((count>0).sum()),clock_days=int(count.sum()),mean=mt.average(result))


def aggregate(paths,d):
    summary,series={},{}
    for name,vs in paths.items():
        result,detail=combine(vs)
        years=defaultdict(list)
        for date,item in zip(d.days,result,strict=True):
            if np.isfinite(item):
                years[date[:4]].append(item)
        summary[name]=dict(detail,years={y:dict(days=len(v),mean=float(np.mean(v))) for y,v in years.items()})
        if name.split('/')[0] in PRIMARY and not name.endswith('/dense_mae'):
            series[name]=result
    return summary,series


def periods(scope,groups,series):
    sets=[plan.PRIMARY] if scope=='sector' else [
        [n for n in groups if n.startswith('fund_')],[n for n in groups if not n.startswith('fund_')]]
    for family in sets:
        for field in series[family[0]]:
            ci=mt.bounds({name:series[name][field] for name in family})
            for n in family:
                groups[n]['paired'][field].update(lower=mt.lower(ci,n),family_size=len(family))


def execute(layout,b,ek,scope,inputs):
    items=batches(layout,b,ek,scope)
    mapping=routes(items,scope)
    if any(fit!=inputs[tag][0] for tag,(fit,_,_,_) in items.items()):
        raise ValueError('Changed archive bindings')
    ranks=replay.ranks(next(iter(items.values()))[3])
    if scope=='sector':
        ready=deep.panels(layout,b,ek)
        _,old,roots=native.design(layout,b)
        folder,_=native.minute.verified(layout,old['minute'])
        base=bank.Bank(layout,b,leaves=False)
    else:
        d=bank.Bank(layout,b)
    groups={}
    all_paths={}
    for name,tag in mapping.items():
        clocks=items[tag][3]
        if scope=='sector':
            d=deep.Extended(layout,b,ready,name)
        raw=d.group(name)
        flags=replay.select_flags(ranks,raw)
        slots={}
        paths=defaultdict(list)
        for k in bars.SLOTS:
            g=replay.group(raw,scope,clocks,flags,k)
            values,warnings=fold_predictions(d,g,{'replay':inputs[tag]})
            if scope=='sector':
                key,_,prior=inputs['native']
                prev=native.get_group(base,folder,name,k)
                field='Short' if name==plan.SHORT else 'AB34'
                z=read.stage(base,prev,key,roots,[field],expected=prior['groups'][g.name]['manifest'],weights=True)
                values['native'],parity=attach_native(g,prev,field,z)
                del prev,z
            r,series=clock(d,g,values,scope)
            if scope=='sector':
                r['native_parity']=parity
            r['warnings']=warnings
            slots[str(k)]=r
            for field,v in series.items():
                paths[field].append(v)
            del g,values
        summary,all_paths[name]=aggregate(paths,d)
        groups[name]=dict(slots=slots,paired=summary,anchor=raw.target)
        print('review validated',name,len(slots),flush=True)
        del raw,flags,paths
        if scope=='sector':
            del d
        gc.collect()
    periods(scope,groups,all_paths)
    return dict(scope=scope,slots=bars.SLOTS,groups=groups)


def run(layout,b,ek,scope,*,verify=False):
    return paired.run_evaluation(layout,design(layout,b,ek,scope),lambda inp:execute(layout,b,ek,scope,inp),verify)
