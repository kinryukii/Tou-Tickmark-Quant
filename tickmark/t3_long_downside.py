"""Historical empirical downside probabilities with fixed calendar refits and a one-way selection lock."""
from dataclasses import asdict,replace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import (methods,storage,t3_long_inputs as li,t3_long_read as read,t3_long_bank as bank,
    t3_long_blend as blend,t3_long_calibration as cal,
    t3_long_scales as scales,t3_downside as prior,t3_sector_plan as plan)
from .layout import safe_child

LOCK=methods._utc(prior.REVIEW,cutoff=True).isoformat()
ROUNDS=prior.ROUNDS
HORIZONS=('loss','below_10bp')
OUTPUTS=('frequency','industry_raw','industry_ab_raw','industry_adjusted','industry_ab_adjusted')
RULES=dict(target='T3',cutoff_exclusive=li.END,method=prior.PROTOCOL,
    changes='fixed 20-session refit grid, separately calibrated per industry or actual ETF cohort. Original five steps with 2025 lock.',
    historical='original default recipe for all earlier predictions. Selection never changes earlier OOF forecasts.',
    inputs='same ranked membership as the 8/34 controls. For leaf use prior-day volatility and never a supplemental row',
    reference='industry expanding mean alone and plus fixed EN/tree. Complete volatility for shared forecasts only.',
    defaults='original default until at least 60 distinct pre-review eligible OOF dates; no probability until 60 mature dates',
    own='strict own-label maturity. Never condition forecast eligibility on future outcomes.')


def material(panel,origin,start,recipe):
    mask=(panel.session<start)&(panel.maturity<origin)&np.isfinite(panel.own)
    past=panel.block(mask)
    if len(past.own)<prior.MIN_HISTORY:
        return None
    sigma=prior._sigma(past.volatility,recipe)
    if not np.isfinite(sigma).all() or np.any(sigma<=0):
        raise ValueError('Invalid historical scaling')
    state=prior._fit_state(past,past.own[:,None]-past.centers,sigma,recipe,start)
    if state:
        state['last']=str(max(past.maturity))
    return state


def optimize(d,panel):
    """Walk earlier OOF blocks; past unobserved labels cannot create or change a fit."""
    panel=panel.block((panel.maturity<LOCK)&np.isfinite(panel.own)&(panel.day<prior.REVIEW))
    current=prior.Recipe()
    if len(np.unique(panel.session))<prior.MIN_HISTORY*2:
        return current,[]
    eligible=[]
    for start in d.starts:
        if d.origin(start)>=LOCK:
            break
        valid=(panel.session>=start)&(panel.session<start+plan.BLOCK)
        if valid.any():
            eligible.append((start,valid))
    def forecast(recipe):
        p=np.full((len(panel.own),2,2),np.nan)
        hist=np.full((len(panel.own),2),np.nan)
        for start,valid in eligible:
            state=material(panel,d.origin(start),start,recipe)
            if state is None:
                continue
            h=panel.block(valid)
            hist[valid]=state['base_rate']
            p[valid]=prior._predict(state,h.centers,prior._sigma(h.volatility,recipe),h.sector,recipe.base_mix)
        return p,hist
    baseline,_=forecast(current)
    support=np.isfinite(baseline[:,0,0])
    if len(np.unique(panel.session[support]))<prior.MIN_HISTORY:
        return current,[]
    scores={current:prior._score(panel,baseline,support)}
    evidence=[]
    for title,field,options in ROUNDS:
        choices=list(dict.fromkeys([current,*(replace(current,**{field:x}) for x in options)]))
        if field=='base_mix':
            fixed,freq=forecast(current)
        for c in choices:
            if c not in scores:
                p=((1.-c.base_mix)*fixed+c.base_mix*freq[:,None,:] if field=='base_mix' else forecast(c)[0])
                if not np.array_equal(np.isfinite(p[:,0,0]),support):
                    raise ValueError('Unequal selection masks')
                scores[c]=prior._score(panel,p,support)
        winner=min(choices,key=lambda c:scores[c]['mean_brier'])
        if scores[current]['mean_brier']-scores[winner]['mean_brier']>prior.MIN_GAIN:
            current=winner
        evidence.append(dict(title=title,chosen=asdict(current),dates=len(np.unique(panel.session[support])),
                     candidates=[dict(recipe=asdict(c),**scores[c]) for c in choices]))
    return current,evidence


class Downside(blend.Wave):
    HEAVY=True
    DEPENDENCIES=(__file__,scales.__file__,prior.__file__,prior.metrics.__file__,cal.__file__,*blend.DEPS)

    def __init__(self,layout,b,ek,scope):
        super().__init__(layout,b,ek,scope,'downside',{})
        s,_,_=scales.design(layout,b,ek)
        self.path,m=scales.verified(layout,s)
        key,_,roots=cal.design(layout,b,ek,scope)
        receipt=storage.read(safe_child(roots['training'],'summary','fit.json'))
        if receipt['fit']!=key:
            raise ValueError('Wrong chronological own source')
        self.links['two']=key,roots,receipt
        v,base=cal.parent(layout,b,ek,scope)
        manifest=storage.read(safe_child(base['training'],'summary','fit.json'))
        if manifest['fit']!=v:
            raise ValueError('Wrong chronological relative source')
        self.links['base']=v,base,manifest
        self.SPEC.update(rules=RULES,volatility=storage.digest(m),
                     upstream={k:[v[0],storage.digest(v[2])] for k,v in self.links.items()})
        self.reference=None
        self.lookup=None
        self.layout=layout
        self.binding=b

    def attach(self,g):
        if self.lookup is None:
            t=pq.read_table(self.path,columns=['sample_id','decision_at','vol'],use_threads=False)
            self.lookup=t['sample_id'],bank.strings(t,'decision_at'),bank.matrix(t,'vol',3)
            if self.scope=='themes':
                folder,_=li.verified(self.layout,self.binding)
                self.ids=bank.strings(pq.read_table(folder/'panel.parquet',columns=['sample_id'],use_threads=False),'sample_id')
            else:
                self.reference=read.reference(*self.links['base'][:2])
        ids,when,vol=self.lookup
        pos=np.flatnonzero(g.ok['enhanced']&g.fit)
        names=g.ids[pos] if self.scope=='sector' else self.ids[g.source[pos]]
        ix=pc.index_in(pa.array(names,type=pa.string()),value_set=ids)
        if ix.null_count or np.any(when[ix.to_numpy()]>g.decision[pos]):
            raise ValueError('Missing or future volatility')
        g.vol=np.full((len(g.ids),3),np.nan)
        g.vol[pos]=vol[ix.to_numpy()]
        levels=self.layer(g,'two',['Own'+k+'_expanding_mean' for k in ('8','34')])
        base=(self.layer(g,'base',['AB8','AB34']) if self.scope=='themes' else read.aligned(self.d,g,self.reference))
        g.review={}
        for k in ('8','34'):
            own=levels['Own'+k+'_expanding_mean']
            centers=np.column_stack((own-base['AB'+k],own))
            complete=np.isfinite(g.vol).all(axis=1)&np.isfinite(centers).all(axis=1)
            active=g.trade&g.fit&complete
            panel=prior.Panel(g.own[active],centers[active],g.vol[active],g.decision[active],g.own_mature[active],
                  np.asarray(self.d.days)[g.day[active]],np.full(int(active.sum()),g.name,object),g.day[active])
            g.review[k]=(panel,centers,complete)
        g.optimized={}

    def fit(self,g,start,origin,test,terminal):
        if not hasattr(g,'review'):
            self.attach(g)
        pred,status,units,stats,selected,models={},{},{},{},{},{}
        count=0
        for k,(panel,centers,complete) in g.review.items():
            if origin>=LOCK:
                if k not in g.optimized:
                    g.optimized[k]=optimize(self.d,panel)
                recipe,history=g.optimized[k]
            else:
                recipe,history=prior.Recipe(),[]
            selected[k]=dict(recipe=asdict(recipe),rounds=history if terminal else len(history),locked=origin>=LOCK)
            state=material(panel,origin,start,recipe)
            raw_recipe=replace(recipe,scale_floor=('raw',1.))
            raw=material(panel,origin,start,raw_recipe)
            valid=complete[test]
            use=test[valid]
            out=np.full((len(test),5,2),np.nan)
            if state is not None:
                count+=2
                models[k]=dict(raw=raw,adjusted=state,recipe=asdict(recipe))
                stats[k]={j:state[j] for j in ('days','rows','last')}
                out[valid,0]=state['base_rate']
                for col,s,r in ((1,raw,raw_recipe),(3,state,recipe)):
                    out[valid,col:col+2]=prior._predict(s,centers[use],prior._sigma(g.vol[use],r),
                                            np.full(len(use),g.name,object),r.base_mix)
            for j,name in enumerate(OUTPUTS):
                for m,unit in enumerate(HORIZONS):
                    code='Empirical'+k+'_'+name+'_'+unit
                    units[code]='probability_'+unit
                    pred[code]=out[:,j,m]
                    status[code]=np.where(~valid,5,0 if state is not None else 2).astype(np.uint8)
        return dict(pred=pred,status=status,units=units,stats=stats,model=models,fits=count,selected=selected)


def run(layout,b,ek,scope,*,verify=False):
    return Downside(layout,b,ek,scope).run(layout,b,ek,verify)
