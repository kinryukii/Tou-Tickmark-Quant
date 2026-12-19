"""Fixed paired attributions for the extended controls, 34/32/8 and the technology hierarchy."""
from collections import Counter
import gc
import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import (storage,study,t3_deep as deep,t3_long_bank as bank,t3_long_runner as runner,
               t3_long_read as read,t3_long_metrics as mt,t3_long_inputs as li,t3_long_members as members,
               t3_long_baseline as controls,t3_long_features as features,t3_sector_plan as plan)
from .layout import safe_child
from .resources import JobMeter

NAME='paired-controls'
COMMON=(('H34','H8'),('H34','H32'),('H32','H8'),('AB34','AB8'),('EN34','EN8'),('Tree34','Tree8'),
        ('Top12','All34'),('Plus','Top12'),('Plus','RidgePlus'),('RidgePlus','RidgeSelected'))
FACTOR=(('L','P'),('F','L'),('M','L'),('J','L'),('J','F'),('J','M'))
MAIN=(('AB34','nativeAB34'),('AB8','nativeAB8'),('J','nativeJ'),('J','AB8'),('J','rs20'),('J','AB34'))
LEAF=(('peer','local'),('peer','fund'),('fund','local'),('peer_hist','peer'),('peer','parentJ'),
      ('peer','parentAB34'),('AB34','peer'),('All34','peer_hist'),('peer','rs20'))
SHORT=(('J','nativeJ'),('J','rs20'))
FEATURES=('H34-H8','H34-H32','AB34-AB8')
PRIMARY=dict(sector=(*FEATURES,'AB34-nativeAB34','J-AB8'),themes=(*FEATURES,'peer-local','peer-parentAB34'))
CFG=dict(metrics=mt.RULES,protocol=plan.RULES,comparisons=[COMMON,MAIN,FACTOR,LEAF,SHORT],
           primary=PRIMARY,multiplicity='one fixed contrast across six, nine or 27 groups, separate endpoints',
           native='identical labels, clocks, original grid. Independently refit 2019 onward',
           leaf='parent comparisons use picks only, never interpret sector forecast as a theme-relative return',
           supplemental='outside of main comparisons, scored only by eligible leaf models; never in fit',
           evidence='paired high-cost net selection and daily MAE, all observed windows remain exploratory',
           coverage='paired ranking slots / all initial 150-rank days with at least two nonsupplemental candidates')


def source(key,roots):
    receipt=storage.read(safe_child(roots['training'],'summary','fit.json'))
    if receipt['fit']!=key:
        raise ValueError('Wrong upstream version')
    return key,roots,receipt


def design(layout,b,ek,scope):
    ctrl,_,r,_=deep.design(layout,b,ek)
    inputs={'long':source(ctrl,r)}
    if scope=='sector':
        k,_,_,_,r=controls.design(layout,b)
        inputs['short']=source(k,r)
        k,_,r,_=deep.design(layout,b,ek,features)
        names=list(plan.ACTIVE)
    elif scope=='themes':
        k,_,r=runner.design(layout,b,features)
        names=sorted(members.verified(layout,b)[1]['mapping'])
    else:
        raise ValueError('Unknown inspection scope')
    inputs['features']=source(k,r)
    return identity(layout,scope,NAME,CFG,inputs,names,[__file__,read.__file__,*mt.DEPS])


def identity(layout,scope,name,cfg,inputs,names,files):
    protocol=dict(target='T3',design=li.NAME+'-'+name,scope=scope,rules=cfg,cohorts=names,
                  cutoff_exclusive=li.END,versions=runner.VERSIONS)
    spec=dict(fit_identity={k:dict(fit=v[0],manifest=storage.digest(v[2])) for k,v in inputs.items()},
              protocol_id=storage.digest(protocol),protocol=protocol,code=[storage.file_hash(f) for f in files])
    key=storage.digest(dict(stage='evaluation',spec=spec))
    roots={k:li.path(layout,k,name,scope,key) for k in ('results','analysis')}
    return key,spec,roots,inputs


def selection_counts(stage,root):
    counts=Counter()
    augmented=Counter()
    last={}
    for row in stage.receipt['folds']:
        doc=storage.read(safe_child(root,stage.receipt['group'],row['tag'],'receipt.json'))
        chosen=doc['selected']
        if row['tag']=='terminal':
            last={k:[plan.ENHANCED[i] for i in v] for k,v in chosen.items()}
            extra=doc['stats'].get('bindings',{}).get('Plus')
            if extra:
                last['plus_names']=extra[1]
        else:
            counts.update(plan.ENHANCED[i] for i in chosen.get('selected',[]))
            augmented.update(plan.ENHANCED[i] for i in chosen.get('combined',[]))
    return dict(outer_counts=dict(counts),outer_combined=dict(augmented),terminal=last)


def mapping(d,ready,b,ref):
    parent=deep.Extended(d.layout,b,ready,'XLK')
    g=parent.broad('XLK')
    old=read.aligned(parent,g,ref)
    idx=np.array([parent.index.get(k,-1) for k in d.ids],int)
    loc=idx>=0
    if (not np.array_equal(d.asset[loc],g.asset[idx[loc]]) or not np.array_equal(d.entry[loc],g.entry[idx[loc]])
        or not np.array_equal(d.end[loc],g.end[idx[loc]]) or not np.allclose(d.own[loc],g.own[idx[loc]],
                                                          rtol=0,atol=0,equal_nan=True)):
        raise ValueError('Parent clocks or labels mismatch')
    return idx,g.y,{k:old[k] for k in ('J','AB34')}


def inherited(g,parent):
    idx,target,values=parent
    use=~g.shadow
    p=idx[g.idx[use]]
    if np.any(p<0) or np.any(g.idx[use]<0):
        raise ValueError('Absent original tech member')
    def copy(v):
        out=np.full(len(g.ids),np.nan)
        out[use]=v[p]
        return out
    return copy(target),{'parent'+k:copy(v) for k,v in values.items()}


def leaf_coverage(g,values):
    out={}
    for a in sorted(set(g.asset[g.shadow])):
        s=(g.asset==a)&g.trade&g.shadow
        pred=s&np.isfinite(values['peer'])
        out[str(a)]=dict(identified=int((g.shadow&(g.asset==a)).sum()),eligible=int(s.sum()),
                features=int((s&g.ok['peer']).sum()),scored=int(pred.sum()),observed=int((pred&np.isfinite(g.y)).sum()))
    return out


def factorial(d,g,vals,mask):
    use=mask.copy()
    for k in mt.cm.FACTORIAL:
        use&=np.isfinite(vals[k])
    panel=mt.groups(d,g,vals['J'],vals['L'],use)
    for rows in panel.values():
        for item in rows:
            item.update({k:float(vals[k][item['idx']]) for k in mt.cm.FACTORIAL})
    info,*_=mt.cm.compare(d.days,panel,mt.cm.FACTORIAL,FACTOR)
    joint=info['delta']
    part={}
    for k in ('gross','normal','high'):
        a,b,c=(joint[key][k] for key in ('J-L','F-L','M-L'))
        part[k]=a-b-c if None not in (a,b,c) else None
    return dict(common=info,interaction=part)


def compare(d,g,vals,scope,*,parent=None):
    mask=mt.eligible(d,g)
    if g.name==plan.SHORT:
        pairs=SHORT
    else:
        pairs=(*COMMON,*(LEAF if scope=='themes' else (*MAIN,*FACTOR)))
    # The three histogram arms were fitted on one training universe. Require matching score coverage, too.
    if 'H8' in vals and any(not np.array_equal(np.isfinite(vals['H8']),np.isfinite(vals[k])) for k in ('H32','H34')):
        raise ValueError('Bridge arms not computed on identical support')
    attributes=('J-AB8','J-rs20','AB34-nativeAB34','AB34-AB8','H34-H32','peer-local','peer-parentAB34')
    coverage=mt.stats(d,g,mask)
    coverage.update(eligible_slots=int((np.bincount(g.day[mask])>=2).sum()),
        own=int((mask&np.isfinite(g.own)).sum()),relative=int((mask&np.isfinite(g.y)).sum()),
        excluded_shadow=int(g.shadow.sum()),target=g.target,fit_pool=int(g.fit.sum()),
        main_missing_reasons=dict(Counter(str(v or 'available') for v in g.reason[mask])))
    outcome=dict(coverage=coverage,points={},contrasts={})
    if scope=='themes':
        outcome['supplemental']=leaf_coverage(g,vals)
    for k,v in vals.items():
        if not k.startswith('parent') and k!='rs20':
            outcome['points'][k]=mt.point(d,g,v,g.y,mask)
    paths={}
    for a,b in pairs:
        key=a+'-'+b
        pair=mask.copy()
        if (a,b) in FACTOR:
            for head in mt.cm.FACTORIAL:
                pair&=np.isfinite(vals[head])
        rank=key in attributes
        keep=key in PRIMARY[scope] or key=='J-rs20'
        x,net,picks=mt.selection(d,g,vals[a],vals[b],pair,attribute=rank,rank=rank,keep=keep,
                            parent=parent if key=='peer-local' else None)
        result=dict(top=x)
        if keep:
            result['picks']=picks
        if key in PRIMARY[scope]:
            paths[key+'/top']=net
        if not b.startswith('parent') and b!='rs20':
            loss,delta=mt.errors(d,g,vals[a],vals[b],g.y,pair)
            result['error']=loss
            if key in PRIMARY[scope]:
                paths[key+'/mae']=delta
        outcome['contrasts'][key]=result
    if scope=='sector' and g.name!=plan.SHORT:
        outcome['factorial']=factorial(d,g,vals,mask)
    return outcome,paths


def add_bounds(scope,metrics,all_paths):
    sets=[list(plan.PRIMARY)] if scope=='sector' else [
           [k for k in metrics if not k.startswith('fund_')],[k for k in metrics if k.startswith('fund_')]]
    for names in sets:
        if not names or set(names)-set(all_paths):
            raise ValueError('Incomplete evaluation family')
        for endpoint in all_paths[names[0]]:
            label,what=endpoint.split('/')
            ci=mt.bounds({k:all_paths[k][endpoint] for k in names})
            for name in names:
                row=metrics[name]['contrasts'][label]['top' if what=='top' else 'error']
                row.update(lower=mt.lower(ci,name),family_size=len(names))


def execute(layout,b,ek,scope,inputs):
    base,r,doc=inputs['long']
    long=read.reference(base,r,weights=True)
    if storage.digest(long.manifest)!=storage.digest(doc):
        raise ValueError('Wrong control manifest')
    ready=deep.panels(layout,b,ek)
    if scope=='sector':
        key,r,doc=inputs['short']
        short=read.reference(key,r,weights=True)
        if storage.digest(short.manifest)!=storage.digest(doc):
            raise ValueError('Wrong shorter manifest')
        names=plan.ACTIVE
    else:
        d=bank.Bank(layout,b)
        parent=mapping(d,ready,b,long)
        names=sorted(d.groups['mapping'])
    fits,roots,receipt=inputs['features']
    metrics,series={},{}
    for name in names:
        previous=None
        if scope=='sector':
            d=deep.Extended(layout,b,ready,name)
        g=d.group(name)
        vals=dict(rs20=g.rs)
        if scope=='sector':
            vals.update(read.aligned(d,g,long))
            vals.update({'native'+k:v for k,v in read.aligned(d,g,short,shorter=True).items()
                         if k in ('J','AB8','AB34')})
        else:
            previous,prior=inherited(g,parent)
            vals.update(prior)
        if name!=plan.SHORT:
            stage=read.stage(d,g,fits,roots,weights=True,expected=receipt['groups'][name]['manifest'])
            vals.update(stage.values)
        r,path=compare(d,g,vals,scope,parent=previous)
        if name!=plan.SHORT:
            r['selection']=selection_counts(stage,roots['training'])
            r['warnings']=dict(stage.warning)
            del stage
        metrics[name]=r
        series[name]=path
        del g,vals
        if scope=='sector':
            del d
        gc.collect()
    add_bounds(scope,metrics,series)
    return dict(scope=scope,groups=metrics,calendar=ready[1]['id'],comparisons=PRIMARY[scope])


def run_evaluation(layout,request,compute,verify):
    key,spec,roots,inputs=request
    before=storage.tree_bytes(roots['results'])
    meter=JobMeter()
    with study.track(li.scope(layout),'evaluation',spec,planned_fit=next(iter(inputs.values()))[0]) as trial,threadpool_limits(limits=1):
        li.record(trial)
        if trial.key!=key or trial.classification!='exploratory_development':
            raise ValueError('Unregistered exploratory comparison')
        if verify or roots['results'].is_dir():
            saved=storage.read(safe_child(roots['results'],'receipt.json'))
            values=storage.read(safe_child(roots['results'],'evaluation.json'))
            if saved!=dict(evaluation=key,fit_identity=spec['fit_identity'],protocol_id=spec['protocol_id'],
                    classification=trial.classification,metrics=storage.digest(values)):
                raise ValueError('Invalid immutable comparison')
        else:
            values=compute(inputs)
            saved=mt.finish(values,dict(evaluation=key,fit_identity=spec['fit_identity'],
                            protocol_id=spec['protocol_id'],classification=trial.classification),roots,False)
        trial.result=dict(**saved,groups=len(values['groups']),new_fits=0,
                new_bytes=storage.tree_bytes(roots['results'])-before,resources=meter.snapshot())
        print(json.dumps({k:v for k,v in trial.result.items() if k!='fit_identity'}),flush=True)
        return trial.result


def run(layout,b,ek,scope,*,verify=False):
    return run_evaluation(layout,design(layout,b,ek,scope),lambda inputs:execute(layout,b,ek,scope,inputs),verify)
