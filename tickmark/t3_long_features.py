"""Predeclared same-support ablations and fold-local feature selection."""
import numpy as np
from . import (t3_long_bank as bank,t3_sector_estimators as models,t3_sector_plan as plan,
               t3_peer_groups as peer,t3_long_inputs as li)

NAME='features'
KEEP=12
LEAF=dict(local=('ridge','stock'),fund=('ridge','fund'),peer=('ridge','peer'),peer_hist=('hist','peer'),
          EN8=('en','base'),Tree8=('tree','base'),EN34=('en','enhanced'),Tree34=('tree','enhanced'),
          H8=('hist','base'),H32=('hist','bridge'),H34=('hist','enhanced'))
ALL=dict(All34=('hist','enhanced'),Top12=('hist','selected'),Plus=('hist','combined'),
         RidgePlus=('ridge','combined'),RidgeSelected=('ridge','selected'))
SPEC=dict(target='T3',design=li.NAME+'-'+NAME,cutoff_exclusive=li.END,stage='new fold-local 34 and leaf controls',
          selection='largest absolute date-weighted within-day demeaned Pearson correlation with mature excess, training only; original column order ties',
          selected=KEEP,parameters=plan.PARAMS,leaf=LEAF,main=ALL,
          comparison='H8 H32 H34 identical train + evaluation support; AB fixed half EN half Tree',
          combined='selected plus 14 prior peer values for leaf or previously designated industry extras, unique at most 34',
          peer_inputs='stock five, ten including fund, fourteen including peer; previous confirmed close for 8/32/34',
          base=list(plan.BASE),enhanced=list(plan.ENHANCED),adapted=list(plan.ADAPTED),extra=plan.EXTRA,
          ablation=peer.ARMS)
DEPENDENCIES=(__file__,models.__file__,plan.__file__,peer.__file__)
HEAVY=False


def include(name):
    return name!=plan.SHORT


def inputs(g,subset):
    ok=bank.eligibility(g,'enhanced')
    if subset=='long':
        ok&=g.ok['bridge']
    elif subset=='peer':
        ok=bank.eligibility(g,'peer')
    elif subset=='combined':
        ok&=g.ok['peer' if g.kind=='leaf' else 'custom']
    return ok


def augment(g,indices):
    names=[plan.ENHANCED[i] for i in indices]
    if g.kind=='leaf':
        a,b=bank.PEER,g.x['peer']
        extras=list(range(len(a)))
    else:
        a,b=g.names['custom'],g.x['custom']
        extras=[j for j,v in enumerate(a) if v in plan.EXTRA[g.name] and v not in names]
    extra_names=[('peer.' if g.kind=='leaf' else '')+a[i] for i in extras]
    if not extras:
        return tuple(names),g.x['enhanced'][:,indices]
    if len(extras)+len(names)>34:
        raise ValueError('Feature budget exceeded')
    return tuple(names+extra_names),np.column_stack((g.x['enhanced'][:,indices],b[:,extras]))


def prepare(g,start,origin,required):
    mask=inputs(g,required)
    ids=bank.training(g,start,origin,mask)
    stats,ok=models.support(g.day[ids])
    if len(ids):
        stats.update(last=str(max(g.mature[ids])))
    if not ok:
        return None,stats,mask
    w=bank.date_weights(g.day[ids])
    return (ids,w),stats,mask


def fit(g,start,origin,test,terminal):
    arms={**(LEAF if g.kind=='leaf' else {}),**ALL}
    trained,stats,preds,status,units={},{},{},{},{}
    support={}
    data=dict(g.x)
    names=dict(g.names)
    fits=0
    chosen={}
    for arm,(method,view) in arms.items():
        required=('long' if arm in ('H8','H32','H34') else 'peer' if arm in peer.ARMS or arm=='peer_hist'
                  else 'combined' if view=='combined' else 'enhanced')
        if required not in support:
            support[required],stats[required],mask=prepare(g,start,origin,required)
        else:
            mask=inputs(g,required)
        use=mask[test]
        status[arm]=np.where(use,2,1).astype(np.uint8)
        preds[arm]=np.full(len(test),np.nan)
        units[arm]='excess_return'
        if support[required] is None:
            continue
        ids,w=support[required]
        if view in ('selected','combined') and view not in data:
            idx,_=bank.select(data['enhanced'][ids],g.y[ids],g.day[ids],KEEP)
            chosen[view]=[int(j) for j in idx]
            if view=='combined':
                names[view],data[view]=augment(g,idx)
            else:
                names[view]=tuple(plan.ENHANCED[i] for i in idx)
                data[view]=data['enhanced'][:,idx]
        key=(method,names[view],required)
        # Reuse identical views with identical support inside this training origin.
        for ref in list(trained):
            if ref[:2]==key[:2] and np.array_equal(ids,support[ref[2]][0]):
                key=ref
                break
        if key not in trained:
            trained[key]=models.fit(method,names[view],data[view][ids],g.y[ids],w)
            fits+=len(trained[key]['models'])
        pred=models.predict(trained[key],data[view][test[use]])
        preds[arm][use]=pred
        status[arm][use]=0
        stats.setdefault('bindings',{})[arm]=[key[0],list(key[1]),key[2]]
    if g.kind=='leaf':
        for suffix in ('8','34'):
            a,c='EN'+suffix,'Tree'+suffix
            k='AB'+suffix
            preds[k]=(preds[a]+preds[c])/2
            status[k]=np.maximum(status[a],status[c])
            units[k]='excess_return'
    return dict(pred=preds,status=status,stats=stats,selected=chosen,units=units,fits=fits,
                model=dict(estimators=trained,views=chosen,bindings=stats.get('bindings',{})))
