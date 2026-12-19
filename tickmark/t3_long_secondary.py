"""Separate exploratory replay of every unit-specific model output and prior-OOF comparison."""
import gc

import numpy as np

from . import (storage,t3_deep as deep,t3_long_bank as bank,t3_long_baseline as base,
            t3_long_blend as blend,t3_long_calibration as calibration,t3_long_compare as paired,
            t3_long_distribution as distribution,t3_long_features as features,t3_long_kernel as kernel,
            t3_bounded_kernel as bounded,t3_long_metrics as mt,t3_long_members as members,
            t3_long_offsets as offsets,t3_long_rank as rank,t3_long_read as read,
            t3_long_risk as risk,t3_long_runner as runner,t3_long_scores as scores,
            t3_long_sector_heads as heads,t3_long_special as special,t3_long_structure as structure,
            t3_long_wide as wide,t3_sector_plan as plan,t3_long_rounds as rounds,t3_long_downside as downside)

NAME='models'
RULES=dict(scores=scores.RULES,metrics=mt.RULES,
    controls='sector AB34, theme 14-input peer ridge, own direct ridge, historic prior for three-class probabilities',
    feature_replay='34 vs 14 for leaf relative, own and ranking predictors on the same scoreable stocks',
    missing='original support, reason codes, warning counts and terminal estimates alongside OOF rows',
    clocks='2019 native reference is distinct from extended primary sector fits')


def design(layout,b,ek,scope):
    if scope not in ('standard','sector','themes'):
        raise ValueError('No such daily universe')
    sector=scope=='sector'
    inputs={}
    def add(tag,module):
        if sector:
            k,_,r,_=deep.design(layout,b,ek,module)
        else:
            k,_,r=runner.design(layout,b,module)
        inputs[tag]=paired.source(k,r)
    if scope!='themes':
        if sector:
            key,_,roots,_=deep.design(layout,b,ek)
        else:
            key,_,_,_,roots=base.design(layout,b)
        inputs['control']=paired.source(key,roots)
        names=list(plan.PRIMARY)
    else:
        names=sorted(members.verified(layout,b)[1]['mapping'])
    for module in (features,rank,structure,distribution,bounded if sector else kernel):
        add(module.NAME,module)
    k,_,r=calibration.design(layout,b,ek,scope)
    inputs['calibration']=paired.source(k,r)
    if scope!='standard':
        for cls in (blend.Calibrate,blend.Pool,offsets.Offset,downside.Downside):
            m=cls(layout,b,ek,scope)
            add(m.NAME,m)
        if sector:
            add('full-kernels',wide.Full('sector'))
            for cls in (special.Technology,risk.Risk,blend.Fusion,rounds.Health,rounds.Technology):
                m=cls(layout,b,ek)
                add(m.NAME,m)
            for cls,industries in ((heads.Basic,('XLC','XLF','XLV','XLY')),(heads.Actions,('XLI','XLY'))):
                for name in industries:
                    m=cls(layout,b,ek,name)
                    add(m.NAME,m)
        else:
            for m in (wide.Full(scope),wide.Calibration(layout,b,ek),wide.Pool(layout,b,ek)):
                add(m.NAME,m)
    return paired.identity(layout,scope,NAME,RULES,inputs,names,
            [__file__,paired.__file__,scores.__file__,read.__file__,*mt.DEPS])


def load(d,g,inputs,ref):
    values,units={},{}
    full,other={},{}
    audit={}
    if ref is not None:
        values=read.aligned(d,g,ref)
        units={k:'excess_return' for k in values}
    for group,(key,roots,manifest) in inputs.items():
        if group=='control' or g.name not in manifest['groups']:
            continue
        expected=manifest['groups'][g.name]['manifest']
        r=read.stage(d,g,key,roots,expected=expected,weights=True)
        dest,types=(full,other) if group.startswith('leaf34') else (values,units)
        if set(dest)&set(r.units):
            raise ValueError('Conflicting method '+group+' '+str(sorted(set(dest)&set(r.units))))
        dest.update(r.values)
        types.update(r.units)
        audit[group]=dict(manifest=expected,fits=r.receipt['total_fits'],terminal=r.receipt['last_support'],
             warnings=dict(r.warning),missing={k:{runner.CODES[c]:int(r.reasons[k,c])
                   for c in runner.CODES if c and r.reasons[k,c]} for k in r.units})
        del r
    if full:
        for name in ('AB8','AB34','peer'):
            full[name],other[name]=values[name],units[name]
    return values,units,full,other,audit


def feature_delta(d,g,old,extra,units):
    use=mt.eligible(d,g)
    out={}
    for k,unit in units.items():
        if k not in old or k in ('peer','AB8','AB34'):
            continue
        r={}
        if unit in ('excess_return','own_return'):
            actual=g.y if unit=='excess_return' else g.own
            r['error']=mt.errors(d,g,extra[k],old[k],actual,use)[0]
        if k in ('lambdamart','pairwise','relative_ridge','Pool2Learned_relative','extra','mlp'):
            r['top']=mt.selection(d,g,extra[k],old[k],use,rank=k=='lambdamart')[0]
        if unit=='probability_up':
            label=k[:-4]
            a,b=scores.matrix(extra,label),scores.matrix(old,label)
            r['probability']=scores.probs(d,g,a,use&np.isfinite(b).all(axis=1),b)
        if r:
            out[k]=r
    return out


def execute(layout,b,ek,scope,inputs):
    if scope=='sector':
        ready=deep.panels(layout,b,ek)
    else:
        d=bank.Bank(layout,b,leaves=scope=='themes')
    ref=None
    if scope!='themes':
        k,roots,manifest=inputs['control']
        ref=read.reference(k,roots,weights=True)
        if storage.digest(ref.manifest)!=storage.digest(manifest):
            raise ValueError('Incorrect controls')
    groups={}
    for name in plan.PRIMARY if scope!='themes' else sorted(d.groups['mapping']):
        if scope=='sector':
            d=deep.Extended(layout,b,ready,name)
        g=d.group(name)
        values,units,full,other,audit=load(d,g,inputs,ref)
        benchmark='peer' if scope=='themes' else 'AB34'
        v=scores.diagnostic(d,g,values,units,benchmark)
        item=dict(anchor=g.target,control=benchmark,audit=audit,models=v)
        if scope=='themes':
            item.update(full=scores.diagnostic(d,g,full,other,benchmark),
                        difference=feature_delta(d,g,values,full,other))
        groups[name]=item
        print('verified daily',name,len(units),len(other),flush=True)
        del values,units,full,other,g
        if scope=='sector':
            del d
        gc.collect()
    return dict(groups=groups,scope=scope)


def run(layout,b,ek,scope,*,verify=False):
    return paired.run_evaluation(layout,design(layout,b,ek,scope),lambda inp:execute(layout,b,ek,scope,inp),verify)
