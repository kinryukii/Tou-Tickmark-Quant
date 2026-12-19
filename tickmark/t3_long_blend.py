"""Chronological calibration, earlier two-round simplex blends and the technology F01-F04 replays."""
from collections import Counter
import hashlib

import numpy as np

from . import (methods,storage,t3_direction_calibration as direction,t3_sector_five as five,
               t3_long_inputs as li,t3_long_targets as heads,t3_long_special as special,
               t3_long_structure as structure,t3_long_kernel as kernel,t3_bounded_kernel as bounded,
               t3_long_distribution as distribution,t3_long_bank as bank,t3_long_read as read,
               t3_long_runner as runner,t3_deep as deep,t3_long_anchors as anchors,
               t3_long_context as context,t3_sector_plan as plan,t3_next_risk_fusion as risk)
from .layout import safe_child

PROBS=('pdown','pflat','pup')
MODELS=tuple(dict(zip(five.FAMILIES,v,strict=True)) for v in (
                  ('qrf10','pls2','krr0','knn25','mixed0'),('qrf25','pls4','krr1','knn50','mixed1')))
RAW=('pls2','pls4','krr0','krr1')
TEMPERATURE=('logistic','gam')
PROB_UNITS={k:heads.MOMENTS[k] for k in PROBS}
UNITS=('up','down','relative')
RULES=dict(original=five.PARAMS,direction=direction.RULES,series=MODELS,
      folds='raw scores are linkable only to the same qualified folds; historical calibration excludes current validation',
      features='maximum-history sector 34 or disclosed fine-industry 14. No supplemental name enters estimation',
      temperature='logistic and GAM by original grid, plus affine own ridge on matured earlier observations',
      missing='no uncalibrated KRR or PLS class scores in a probability blend',
      weights='equal or nonnegative sum-to-one per output on earlier OOF; keep equal fallback separate',
      comparisons='first and second option of every family fixed without looking at later scores')
DEPS=(__file__,direction.__file__,five.__file__,read.__file__,special.__file__,risk.__file__,
            context.__file__,anchors.__file__,*heads.DEPS)


def registered(layout,b,ek,scope,module):
    if scope=='sector':
        k,_,roots,_=deep.design(layout,b,ek,module)
    elif scope=='themes':
        k,_,roots=runner.design(layout,b,module)
    else:
        raise ValueError('Unsupported scope')
    receipt=storage.read(safe_child(roots['training'],'summary','fit.json'))
    if receipt['fit']!=k:
        raise ValueError('Upstream calibration binding changed')
    return k,roots,receipt


class Wave:
    DEPENDENCIES=DEPS
    HEAVY=False
    def __init__(self,layout,b,ek,scope,name,inputs):
        self.NAME=name
        self.scope=scope
        self.links={k:registered(layout,b,ek,scope,m) for k,m in inputs.items()}
        self.SPEC=dict(target='T3',design=li.NAME+'-'+name,cutoff_exclusive=li.END,
               scope=scope,rules=RULES,upstream={k:[v[0],storage.digest(v[2])] for k,v in self.links.items()})
        meta=deep.panels(layout,b,ek)[1] if scope=='sector' else li.verified(layout,b)[1]
        self.d=anchors.Windows(meta)

    def include(self,name):
        return name in plan.PRIMARY if self.scope=='sector' else name not in plan.ACTIVE

    def layer(self,g,key,fields):
        fit,r,receipt=self.links[key]
        return read.stage(self.d,g,fit,r,fields,expected=receipt['groups'][g.name]['manifest']).values

    def run(self,layout,b,ek,verify):
        return (deep.run(layout,b,ek,self,verify=verify) if self.scope=='sector' else
                     runner.run(layout,b,self,verify=verify))


def matrix(source,prefix,fields=PROBS):
    return np.column_stack([source[prefix+'_'+name] for name in fields])


def last(g,start,origin):
    result={}
    for own in (True,False):
        idx=bank.training(g,start,origin,g.trade,own=own)
        when=g.own_mature if own else g.mature
        result['own' if own else 'relative']=dict(last=str(max(when[idx])) if len(idx) else '',rows=len(idx))
    return result


class Calibrate(Wave):
    def __init__(self,layout,b,ek,scope):
        super().__init__(layout,b,ek,scope,'joint-calibration',dict(structure=structure,
                                   kernel=bounded if scope=='sector' else kernel))

    def attach(self,g):
        part=self.layer(g,'structure',['own_ridge',*[p+'_'+k for p in (*RAW[:2],*TEMPERATURE) for k in PROBS]])
        part.update(self.layer(g,'kernel',[p+'_'+k for p in RAW[2:] for k in PROBS]))
        g.raw_scores={p:matrix(part,p) for p in (*RAW,*TEMPERATURE)}
        g.ridge=part['own_ridge']
        g.past=five._Past()
        g.directions=direction.History()
        indices=np.flatnonzero(g.fit&g.trade&np.isfinite(g.own))
        cls=heads.direction.classify(g.own[indices])
        for j,i in enumerate(indices):
            day=g.decision[i][:10]
            known=g.own_mature[i]
            for k in RAW:
                if np.isfinite(g.raw_scores[k][i]).all():
                    g.past.raw[k].append((known,day,g.raw_scores[k][i],int(cls[j])))
            forecasts={k:dict(probabilities=g.raw_scores[k][i]) for k in TEMPERATURE if np.isfinite(g.raw_scores[k][i]).all()}
            if np.isfinite(g.ridge[i]):
                forecasts['own_ridge']={'return':g.ridge[i]}
            if forecasts:
                g.directions.remember(dict(industry=g.name,own_return=g.own[i],own_label_available_at=known,
                            decision_at=g.decision[i],direction_predictions=forecasts))

    def fit(self,g,start,origin,test,terminal):
        if not hasattr(g,'past'):
            self.attach(g)
        estimators=g.past.calibrators(origin)
        scale=g.directions.fit(origin).get(g.name,{})
        units=heads.prefix_units([f'C_{k}' for k in (*RAW,*TEMPERATURE)],PROB_UNITS)
        units['C_own_ridge']='own_return'
        out=special.Forecast(g,test,units)
        # A 14-column leaf is valid even when the optional prior 34-column parent is absent.
        if g.kind=='leaf':
            for z in out.reason.values():
                z[:]=np.where(g.ok['peer'][test],2,1)
        for k in (*RAW,*TEMPERATURE):
            v=g.raw_scores[k][test]
            valid=np.isfinite(v).all(axis=1)
            if not valid.any():
                continue
            if k in estimators:
                probs=estimators[k].predict_proba(v[valid])
            elif k in scale and 'temperature' in scale[k]:
                probs=direction._temperature(v[valid],scale[k]['temperature'])
            else:
                continue
            for sample,p in zip(g.ids[test[valid]],probs,strict=True):
                out.probability('C_'+k,sample,p)
        if 'own_ridge' in scale:
            for i in test[np.isfinite(g.ridge[test])]:
                out.add('C_own_ridge',g.ids[i],direction._apply_affine(g.ridge[i],scale['own_ridge']['return']))
        stats=last(g,start,origin)
        stats.update(affine=scale,probability=list(estimators))
        return out.result(len(estimators)+len(scale),stats,dict(scores=estimators,transform=scale))


def layers(fetch):
    banks={}
    for family,modules in (('structure',('mixed0','mixed1','pls2','pls4')),
                           ('kernel',('krr0','krr1')),('distribution',('qrf10','qrf25','knn25','knn50'))):
        source=fetch(family,[k+'_'+p for k in modules for p in ((*UNITS,*PROBS) if k not in RAW else UNITS)])
        for k in modules:
            banks[k]={p:source[k+'_'+p] for p in UNITS}
            if k not in RAW:
                banks[k]['probability']=matrix(source,k)
    calibrated=fetch('calibration',['C_'+k+'_'+p for k in RAW for p in PROBS])
    for name in RAW:
        banks[name]['probability']=matrix(calibrated,'C_'+name)
    return banks


def frozen(banks,option,i):
    result={}
    for name,k in MODELS[option].items():
        out={}
        for head,values in banks[k].items():
            val=values[i]
            if np.isfinite(val).all():
                out[head]=val.tolist() if head=='probability' else float(val)
        if out:
            result[name]=out
    return result


def sources(layout,b,ek,scope):
    return dict(structure=structure,distribution=distribution,kernel=bounded if scope=='sector' else kernel,
                calibration=Calibrate(layout,b,ek,scope))


class Pool(Wave):
    def __init__(self,layout,b,ek,scope):
        super().__init__(layout,b,ek,scope,'joint-pool',sources(layout,b,ek,scope))

    def attach(self,g):
        g.banks=layers(lambda name,cols:self.layer(g,name,cols))
        g.pasts=[five._Past(),five._Past()]
        for i in np.flatnonzero(g.fit & g.trade & (np.isfinite(g.own)|np.isfinite(g.y))):
            own,rel=np.isfinite(g.own[i]),np.isfinite(g.y[i])
            row=dict(decision_at=g.decision[i],own_return=float(g.own[i]) if own else None,
                     _own_maturity=g.own_mature[i] if own else None,y=float(g.y[i]) if rel else None,
                     _relative_maturity=g.mature[i] if rel else None)
            for j,past in enumerate(g.pasts):
                past.append(row,frozen(g.banks,j,i))

    def fit(self,g,start,origin,test,terminal):
        if not hasattr(g,'pasts'):
            self.attach(g)
        names=['Pool'+str(n)+suffix for n in (1,2) for suffix in ('Equal','Learned')]
        out=special.Forecast(g,test,heads.prefix_units(names,heads.MOMENTS))
        if g.kind=='leaf':
            for z in out.reason.values():
                z[:]=np.where(g.ok['peer'][test],2,1)
        models={}
        stats=last(g,start,origin)
        fits=0
        for j,past in enumerate(g.pasts):
            key='Pool'+str(j+1)
            w=past.weights(origin)
            stats[key]={k:v.tolist() for k,v in w.items()}
            models[key]=w
            fits+=len(w)
            for i in test:
                points=frozen(g.banks,j,i)
                for suffix in ('Equal','Learned'):
                    pred={}
                    for h in five.HEADS:
                        values=[points.get(m,{}).get(h) for m in five.FAMILIES]
                        if any(v is None for v in values):
                            continue
                        p=np.asarray(values)
                        pred[h]=w[h]@p if suffix=='Learned' and h in w else p.mean(axis=0)
                    if pred:
                        out.heads(key+suffix,g.ids[i],pred)
        return out.result(fits,stats,models)


def regimes(layout,calendar):
    m=context.tech.residual.inventory(layout.data,li.END)
    path,digest=m['sector_quotes']['XLK']
    h=hashlib.sha256()
    quotes={}
    for batch in context.early.history._parquet(safe_child(layout.data,path),'session',['session','adj_open','adj_close'],li.END):
        h.update(batch.serialize())
        for r in batch.to_pylist():
            quotes[str(r['session'])[:10]]=r['adj_close']
    if h.hexdigest()!=digest:
        raise ValueError('Changed XLK profile')
    result={}
    for i in range(21,len(calendar)):
        v=[quotes.get(d) for d in calendar[i-21:i]]
        if all(x is not None and np.isfinite(x) and x>0 for x in v):
            result[calendar[i]]=('positive' if v[-1]>=v[0] else 'negative',calendar[i-1])
    return result


class Fusion(special.Unit):
    def __init__(self,layout,b,ek):
        links=sources(layout,b,ek,'sector')
        self.inputs={}
        for k,v in links.items():
            fit,_,r,_=deep.design(layout,b,ek,v)
            rec=read.checked_group(r,fit,'XLK')
            self.inputs[k]=(fit,r,storage.digest(rec))
        inputs={k:(f,m) for k,(f,_,m) in self.inputs.items()}
        inputs['adjusted_xlk']=context.tech.residual.inventory(layout.data,li.END)['sector_quotes']['XLK']
        config=dict(history=RULES,options=MODELS[1],parameters=risk.PARAMS,
           regime='previous complete 20-session XLK adjusted return sign as in T2, not a future state',
           comparison='fixed second options; F01 sparse, F02 rank-only, F03 reliability, F04 shrunk regime reliability')
        super().__init__(layout,b,ek,'technology-fusion',('XLK',),config,DEPS,inputs=inputs,context_required=False)

    def attach(self,g):
        def fetch(k,fields):
            key,roots,digest=self.inputs[k]
            return read.stage(self.d,g,key,roots,fields,expected=digest).values
        bank_data=layers(fetch)
        state=regimes(self.layout,self.d.days)
        g.raw={}
        for i in np.flatnonzero(g.fit & g.trade & g.ok['enhanced']):
            r=context.raw(g,self.d,i)
            r['frozen']=frozen(bank_data,1,i)
            date=r['decision_at'][:10]
            if date in state:
                label,prev=state[date]
                r.update(t2_regime=label,t2_regime_available_at=self.d.meta['calendar'][prev])
            g.raw[int(i)]=r
        g.history=list(g.raw.values())

    def fit(self,g,start,origin,test,terminal):
        if not hasattr(g,'raw'):
            self.attach(g)
        prior=[r for r in g.history if r['decision_at']<origin]
        validation=self.subset(g,test)
        models,audit=risk._fit_fusion(prior,methods._utc(origin),plan.MINIMUM['dates'])
        points={}
        risk._fuse(models,validation,points)
        units=heads.prefix_units(('F01','F03','F04'),heads.MOMENTS)
        units['F02_relative']='rank_score'
        out=special.Forecast(g,test,units)
        counters=Counter()
        for sample,group in points.items():
            for name,p in group.items():
                out.heads(name,sample,p)
                for head,state in p.get('head_states',{}).items():
                    counters[name+'_'+head+'_'+state]+=1
        counts=sum(int(m['sparse_estimated'])+int(m['reliability_estimated'])+len(m['F04']) for m in models.values())
        return out.result(counts,dict(**last(g,start,origin),audit=audit,method_states=counters),models)


def run(layout,b,ek,scope,*,verify=False):
    for cls in (Calibrate,Pool):
        cls(layout,b,ek,scope).run(layout,b,ek,verify)
    if scope=='sector':
        deep.run(layout,b,ek,Fusion(layout,b,ek),verify=verify)
