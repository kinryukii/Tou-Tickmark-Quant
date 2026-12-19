"""Calibrate only aligned, prior, mature OOF forecasts. Never optimize on a later comparison window."""
import gc
import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from . import (storage,study,t3_long_inputs as li,t3_long_bank as bank,t3_long_features as features,
               t3_long_read as read,t3_long_runner as runner,t3_long_anchors as anchors,
               t3_emos as interval,t3_emos_model as emos,t3_sector_plan as plan,t3_deep as deep,
               t3_long_baseline as controls,t3_long_members as members)
from .layout import safe_child
from .resources import JobMeter

NAME='calibration'
HEAVY=False
SPEC=dict(li.PLAN,design=li.NAME+'-'+NAME,stage='second-level OOF learning only',
    arms=[8,34],interval=interval.PROTOCOL,benchmark=anchors.SPEC,
    center='equal weighting of the paired EN and shallow tree using identical historical rows',
    history='date weights, 20 prior informative mature dates for convex least squares, otherwise fixed equal',
    benchmark_choice='five common ETF estimates, at least 20 mature stock OOF dates by absolute error, tie by original order',
    paired='one own forecast equals relative estimate plus predicted benchmark once. Compare direct own separately.',
    sigma='CRPS on prior mature errors using 20-session volatility with or without absolute A/B disagreement',
    sample='all historical eligible stock OOF pairs, including unrankable dates; ranks on comparable dates only',
    reliability='do not infer probabilities from raw PLS/kernel outputs here',versions=runner.VERSIONS)
ROUNDS=anchors.own.ROUNDS
NEEDED=['EN8','Tree8','EN34','Tree34','AB8','AB34']


def parent(layout,b,ek,scope):
    if scope=='themes':
        return runner.design(layout,b,features)[::2]
    if scope=='sector':
        k,_,r,_=deep.design(layout,b,ek)
    elif scope=='standard':
        k,_,_,_,r=controls.design(layout,b)
    else:
        raise ValueError('Unknown calibration universe')
    return k,r


def design(layout,b,ek,scope):
    target='themes' if scope=='themes' else 'sector'
    basis,_,ref,_=anchors.design(layout,b,ek,target)
    proof=read.checked_group(ref,basis,target)
    p,roots=parent(layout,b,ek,scope)
    receipt=storage.read(safe_child(roots['training'],'summary','fit.json'))
    if receipt['fit']!=p:
        raise ValueError('Unverified baseline')
    names=(sorted(members.verified(layout,b)[1]['mapping'],key=lambda n:(n!='ai_and_robotics',n)) if scope=='themes'
           else sorted(plan.PRIMARY,key=lambda n:(n!='XLK',n)))
    spec=dict(protocol=dict(SPEC,universe=scope,cohorts=names),anchor=basis,anchor_hash=storage.digest(proof),
         upstream=p,upstream_hash=storage.digest(receipt),source=storage.digest(b),
         code=[storage.file_hash(f) for f in (__file__,runner.__file__,bank.__file__,read.__file__,
            interval.__file__,emos.__file__,anchors.__file__,anchors.own.__file__)])
    key=storage.digest(dict(stage='fit',spec=spec))
    return key,spec,{v:li.path(layout,v,NAME,scope,key) for v in ('training','results')}


def attach(g,values,lookup):
    g.oof={k:values[k] for k in NEEDED}
    g.anchor=np.full((len(g.ids),len(ROUNDS)),np.nan)
    for k in ('8','34'):
        if not np.allclose(g.oof['AB'+k],(g.oof['EN'+k]+g.oof['Tree'+k])/2,atol=0,rtol=0,equal_nan=True):
            raise ValueError('Different upstream blend')
    for i in np.flatnonzero(g.trade):
        known=lookup.get((g.target,g.decision[i]))
        if known is None:
            if np.isfinite(g.oof['AB8'][i]) or np.isfinite(g.oof['AB34'][i]):
                raise ValueError('Missing benchmark forecast row')
            continue
        if known[:2]!=(g.entry[i],g.end[i]):
            raise ValueError('ETF horizon does not match stock horizon')
        g.anchor[i]=known[2]
    g.volatility=(g.x['peer'][:,bank.PEER.index('vol_20')] if g.kind=='leaf' else
                  g.x['base'][:,interval.VOLATILITY])
    return g


def weight(diff,actual_minus_b,days):
    if not len(days):
        return .5,0
    count=len(np.unique(days[diff!=0]))
    w=bank.date_weights(days)
    den=np.dot(w,diff*diff)
    if count<plan.BLOCK or not den>0:
        return .5,count
    return float(np.clip(np.dot(w,diff*actual_minus_b)/den,0.,1.)),count


def fit(g,start,origin,test,terminal):
    out=dict(pred={},units={},status={},stats={},model={},selected={},fits=0)
    def put(key,unit,v,reason=5):
        out['pred'][key]=v
        out['units'][key]=unit
        out['status'][key]=np.where(np.isfinite(v),0,reason).astype(np.uint8)
    for k in ('8','34'):
        a,b,y0=[g.oof[m+k] for m in ('EN','Tree','AB')]
        mask=np.isfinite(y0)&g.trade
        ids=bank.training(g,start,origin,mask)
        w,info=weight(a[ids]-b[ids],g.y[ids]-b[ids],g.day[ids])
        out['stats']['blend'+k]=dict(last=str(max(g.mature[ids])) if len(ids) else '',
                 rows=len(ids),informative=info,learned=info>=plan.BLOCK)
        out['fits']+=int(info>=plan.BLOCK)
        out['selected']['weight'+k]=w
        out['model']['weight'+k]=w
        put('Learned'+k,'excess_return',w*a[test]+(1-w)*b[test])
        inputs=np.column_stack((g.y[ids]-y0[ids],g.volatility[ids],a[ids]-b[ids]))
        params,history=interval._estimate(inputs,g.day[ids],g.mature[ids],origin)
        out['stats']['interval'+k]=dict(history,last=history['label_maturity_through'] or '')
        out['model']['sigma'+k]=params
        out['fits']+=2*int(params is not None)
        for j,head in enumerate(('VolSigma','SpreadSigma')):
            val=np.full(len(test),np.nan)
            if params is not None:
                valid=np.isfinite(y0[test])&np.isfinite(g.volatility[test])
                i=test[valid]
                val[valid]=emos.predict(params[j],g.volatility[i],a[i]-b[i])
            put(head+k,'relative_sigma',val)
        mature=bank.training(g,start,origin,mask&np.isfinite(g.anchor).all(axis=1),own=True)
        selected=0
        dates=len(np.unique(g.day[mature]))
        loss=None
        if dates>=20:
            err=np.abs(y0[mature,None]+g.anchor[mature]-g.own[mature,None])
            loss=np.average(err,axis=0,weights=bank.date_weights(g.day[mature]))
            selected=int(np.argmin(loss))
            out['fits']+=1
        out['stats']['second'+k]=dict(last=str(max(g.own_mature[mature])) if len(mature) else '',
                   rows=len(mature),dates=dates,mae=loss.tolist() if loss is not None else None)
        out['selected']['choice'+k]=ROUNDS[selected]
        out['model']['choice'+k]=ROUNDS[selected]
        for j,name in enumerate(ROUNDS):
            put('Own'+k+'_'+name,'own_return',y0[test]+g.anchor[test,j])
        for name,p in (('selected',y0),('A',a),('B',b)):
            put('Own'+k+'_'+name,'own_return',p[test]+g.anchor[test,selected])
    return out


def run(layout,b,ek,scope,*,verify=False):
    key,spec,roots=design(layout,b,ek,scope)
    meter=JobMeter()
    with study.track(li.scope(layout),'fit',spec) as trial,threadpool_limits(limits=1):
        li.record(trial)
        if key!=trial.key:
            raise ValueError('Wrong calibration registration')
        before=deep.sizes(roots)
        prior,inputs=parent(layout,b,ek,scope)
        anchor_id,checksum,lookup=anchors.predictions(layout,b,ek,'themes' if scope=='themes' else 'sector')
        if (spec['anchor'],spec['anchor_hash'])!=(anchor_id,checksum):
            raise ValueError('Changed anchor predictions')
        if scope=='themes':
            manifest=storage.read(inputs['training']/'summary'/'fit.json')
        else:
            ref=read.reference(prior,inputs)
            manifest=ref.manifest
        if storage.digest(manifest)!=spec['upstream_hash']:
            raise ValueError('Changed base')
        if scope=='sector':
            panels=deep.panels(layout,b,ek)
        else:
            d=bank.Bank(layout,b,leaves=scope=='themes')
        obj=SimpleNamespace(fit=fit,HEAVY=False)
        count=0
        groups={}
        names=spec['protocol']['cohorts']
        for name in names:
            if scope=='sector':
                d=deep.Extended(layout,b,panels,name)
            g=d.group(name)
            values=(read.stage(d,g,prior,inputs,NEEDED,expected=manifest['groups'][name]['manifest']).values
                       if scope=='themes' else read.aligned(d,g,ref))
            attach(g,values,lookup)
            if not verify and not (roots['training']/'probe'/'budget.json').is_file():
                q=runner.checkpoint(d,g,obj,d.starts[-1],key,roots)
                count+=q['created']
                if not q['fits']:
                    raise ValueError('Untrained representative calibration')
                deep.register_probe(roots,q['tag'],q['elapsed_s'],g.name+'/'+q['tag'],g.name,meter,
                       len(names)*len(d.windows()),int(np.isfinite(g.oof['AB34']).sum()))
            records=[]
            for start in d.windows():
                r=runner.checkpoint(d,g,obj,start,key,roots,verify=verify)
                count+=r.pop('created')
                r.pop('elapsed_s')
                records.append(r)
            report=dict(fit=key,group=g.name,target=g.target,folds=records,rows=len(g.ids),
                    eligible=int(g.trade.sum()),total_fits=sum(v['fits'] for v in records),last_support=records[-1]['fits'])
            dest=roots['training']/name/'summary'
            if not verify:
                storage.publish(dest,lambda f:storage.write(f/'fit.json',report))
            read.checked_group(roots,key,name,expected=storage.digest(report))
            groups[name]=dict(manifest=storage.digest(report),fits=report['total_fits'],terminal=report['last_support'])
            if not verify:
                print(name,groups[name]['fits'],groups[name]['terminal'],round(meter.snapshot()['elapsed_s']),flush=True)
            del g,values
            if scope=='sector':
                del d
            gc.collect()
        summary=dict(fit=key,groups=groups,baseline=prior,benchmark=anchor_id)
        dest=roots['training']/'summary'
        if not verify:
            storage.publish(dest,lambda f:storage.write(f/'fit.json',summary))
        if storage.digest(storage.read(dest/'fit.json'))!=storage.digest(summary):
            raise ValueError('Calibration summary mismatch')
        trial.result=dict(fit=key,scope=scope,manifest=storage.digest(summary),new_fits=count,
               fits=sum(v['fits'] for v in groups.values()),new_bytes=sum(deep.sizes(roots).values())-sum(before.values()),
               resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
