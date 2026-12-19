"""Post-exposure sensitivity only. Compare longer optimizer runs with their own frozen folds."""
import gc
import numpy as np

from . import (t3_deep as deep,t3_long_bank as bank,t3_long_compare as paired,
               t3_long_iterations as it,t3_long_metrics as mt,t3_long_numerics as num,
               t3_long_read as read,t3_long_scores as scores,t3_sector_plan as plan,storage)
from .layout import safe_child

NAME='iteration-check'
RULE=dict(intent='sensitivity after observing warnings, no feedback to the original comparison',
    original=it.PARAMS,multiplier=it.FACTOR,rules=mt.RULES,forecast='carry the original only where not triggered',
    selection='MLP vs original MLP on full grid, including effects on turnover',
    losses='relative MAE and own direction Brier. Positive is better. No trading rule on class forecasts',
    uncertainty='MLP high-cost delta only. One family over the six primary groups')


def design(layout,b,ek,scope):
    if scope!='sector':
        raise ValueError('Only the extended sector comparison')
    module=it.More(layout,b,ek)
    key,_,roots,_=deep.design(layout,b,ek,module)
    inputs=dict(module.inputs,more=paired.source(key,roots))
    return paired.identity(layout,scope,NAME,RULE,inputs,list(plan.PRIMARY),
                         [__file__,scores.__file__,num.__file__,read.__file__,paired.__file__,*mt.DEPS])


def read_stage(d,g,source,keys=None):
    key,roots,summary=source
    return read.stage(d,g,key,roots,keys,weights=True,expected=summary['groups'][g.name]['manifest'])


def combine(original,patch,changed):
    if (np.isinf(original).any() or np.isinf(patch).any() or
            not np.array_equal(np.isfinite(patch),np.isfinite(original)&changed)):
        raise ValueError('Inconsistent new prediction coverage')
    return np.where(changed,patch,original)


def recode(d,g,inputs):
    extra=read_stage(d,g,inputs['more'])
    before={label:read_stage(d,g,inputs[label],fields) for label,fields in num.FIELDS.items()}
    changed={label:np.zeros(len(g.ids),bool) for label in before}
    log={key:dict(original=0,triggered=0,at_limit=0,terminal_retry=False,terminal_capped=None,
                  max_steps=0,limit=it.PARAMS[key]['max_iter']*it.FACTOR) for key in before}
    total=0
    for j,(pos,ref) in enumerate(zip(d.windows(),extra.receipt['folds'],strict=True)):
        path=safe_child(inputs['more'][1]['training'],g.name,ref['tag'],'receipt.json')
        receipt=storage.read(path)
        if storage.file_hash(path)!=ref['receipt']:
            raise ValueError('Wrong update receipt')
        ids=bank.forward(g,pos,len(d.days))
        n=0
        for label,stage in before.items():
            v=receipt['stats'].get('retry_'+label)
            prior=stage.receipt['folds'][j]
            if v is None:
                if any(prior['valid'][k] for k in num.FIELDS[label]):
                    raise ValueError('Estimator condition missing')
                continue
            if (prior['receipt']!=v['original_receipt'] or prior['tag']!=ref['tag'] or
                    v['original_limit']!=it.PARAMS[label]['max_iter'] or
                    v['trigger']!=(v['prior']>=v['original_limit'])):
                raise ValueError('Wrong trigger or fold identity')
            r=log[label]
            r['original']+=1
            if v['trigger']:
                if v['cap']!=r['limit'] or v['at_limit']!=(v['steps']>=v['cap']):
                    raise ValueError('Unexpected stopping rule')
                n+=1
                r['triggered']+=1
                r['at_limit']+=int(v['at_limit'])
                r['max_steps']=max(r['max_steps'],v['steps'])
                changed[label][ids]=True
                if receipt['terminal']:
                    r['terminal_retry']=True
                    r['terminal_capped']=v['at_limit']
        if n!=ref['fits']:
            raise ValueError('Inconsistent refit count')
        total+=n
    if total!=extra.receipt['total_fits']:
        raise ValueError('Different number of triggered folds')
    old,new={},{}
    for label,fields in num.FIELDS.items():
        for field in fields:
            if extra.units[field]!=before[label].units[field]:
                raise ValueError('Prediction units changed')
            old[field]=before[label].values[field]
            new[field]=combine(old[field],extra.values[field],changed[label])
        log[label]['updated_rows']=int((changed[label]&np.isfinite(old[fields[0]])).sum())
    return log,old,new


def measure(d,g,log,old,new):
    mask=mt.eligible(d,g)
    err,_=mt.errors(d,g,new['mlp'],old['mlp'],g.y,mask)
    top,path,_=mt.selection(d,g,new['mlp'],old['mlp'],mask,rank=True)
    p0=scores.matrix(old,'logistic')
    p=scores.matrix(new,'logistic')
    forecast=scores.probs(d,g,p,mask,p0)
    ref=scores.probs(d,g,p0,mask)
    if (forecast['rows']!=ref['rows'] or forecast.get('reference_rows',0)!=ref['rows'] or
          ref['rows'] and not np.isclose(ref['brier']-forecast['brier'],forecast['brier_gain'],atol=1.e-12)):
        raise ValueError('Brier loss comparison changed cohorts')
    return dict(log=log,top=top,error=err,direction=forecast,prior=ref),path


def execute(layout,b,ek,inputs):
    ready=deep.panels(layout,b,ek)
    groups={}
    paths={}
    for n in plan.PRIMARY:
        d=deep.Extended(layout,b,ready,n)
        g=d.group(n)
        groups[n],paths[n]=measure(d,g,*recode(d,g,inputs))
        del d,g
        gc.collect()
        print('sensitivity',n,sum(x['triggered'] for x in groups[n]['log'].values()),flush=True)
    bounds=mt.bounds(paths)
    for n,v in groups.items():
        v['top'].update(lower=mt.lower(bounds,n),family_size=len(paths))
    return dict(scope='sector',groups=groups)


def run(layout,b,ek,scope,*,verify=False):
    return paired.run_evaluation(layout,design(layout,b,ek,scope),lambda v:execute(layout,b,ek,v),verify)
