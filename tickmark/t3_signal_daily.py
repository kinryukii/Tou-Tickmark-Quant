"""Cross-sectional signals and fixed-model sensitivity by declared cohort."""
import gc
import io
import pickle
import zlib

import joblib
import numpy as np

from . import (storage,t3_long_metrics as mt,t3_long_bank as bank,t3_sector_plan as plan,
         t3_deep as deep,t3_continuous_fit as fit,t3_long_compare as paired,t3_long_runner as runner,
         t3_long_features as features,t3_fold_projection as columns,t3_long_read as read,
         t3_sector_estimators as estimators,t3_signal_math as sm,t3_signal_study as parent)
from .layout import safe_child

MAIN=dict(AB8='base',AB34='enhanced',H8='base',H32='bridge',H34='enhanced')
FINE=dict(**MAIN,local='stock',fund='fund',peer='peer',peer_hist='peer')
DAILY=dict(**MAIN,J='custom')
RULES=dict(primary=['AB8','AB34','H32','J','peer'],confirmation=['H8','H34','peer_hist','local','fund'],
           views=dict(sector=DAILY,themes=FINE,short={'J':'custom'}),method=features.SPEC,
           scoring='Same as-of eligible non-shadow 13F securities, no observed target needed at selection',
           raw='direct rank IC on full feature-complete support separate from original OOF IC',
           exposure='post-hoc perturbation of stored models, no refit, no transaction or future use',
           availability='Enhanced *_present paired with value. Original sector custom view as fitted',
           validation='exact date/identity and max 1e-10 difference on all replayed finite OOF outputs',
           cohorts='sector controls after repair; 9 original technology themes + 27 funds without moving history')
DEPS=[bank.__file__,estimators.__file__,fit.__file__,fit.market.__file__,paired.__file__,deep.__file__,
      deep.controls.__file__,columns.__file__,features.__file__,read.__file__]


def data(job):
    if job.scope=='sector':
        key,_,roots,ready=fit.design(job.layout,job.b,job.early)
        source=parent.bind(job,paired.source(key,roots))
        ref=read.reference(key,roots,weights=True)
        if storage.digest(ref.manifest)!=storage.digest(source[2]):
            raise ValueError('Mismatched historical control')
        return source,ref,ready
    key,_,roots=runner.design(job.layout,job.b,features)
    source=parent.bind(job,paired.source(key,roots))
    return source,None,bank.Bank(job.layout,job.b)


def control(src,origin,tag):
    key,roots,_=src
    home=safe_child(roots['training'],tag)
    rec=deep.controls.checked(home,'fit.joblib',key,origin)
    if rec['terminal'] or any(x['last_maturity']>=origin for x in rec['models'].values()):
        raise ValueError('Terminal or late-label fit')
    buf=columns.payload(safe_child(home,'fit.joblib'),rec['sha256'])
    state=joblib.load(io.BytesIO(buf))
    if state['origin']!=origin:
        raise ValueError('Wrong control origin')
    return state


def folded(src,g,origin,tag,fold):
    key,roots,_=src
    home=safe_child(roots['training'],g.name,tag)
    rec=runner.read_checkpoint(home,roots['results']/g.name/tag,key,origin,tag,g.name,deep=False)
    if (not rec['model'] or rec['terminal'] or fold['tag']!=tag
        or storage.file_hash(safe_child(home,'receipt.json'))!=fold['receipt']
        or any(k.get('last','')>=origin for k in rec['stats'].values() if isinstance(k,dict))):
        raise ValueError('Invalid stored historical fold')
    payload=columns.payload(safe_child(home,'weights.z'),rec['model'])
    return pickle.loads(zlib.decompress(payload))


def models(g,state,arm,names):
    keys=['EN'+arm[2:],'Tree'+arm[2:]] if arm in ('AB8','AB34') else [arm]
    objs=[]
    for k in keys:
        if g.kind=='sector':
            ref=state['bindings'][g.name,k][0]
        else:
            algo,cols,view=state['bindings'][k]
            ref=(algo,tuple(cols),view)
        obj=state['estimators'][ref]
        if tuple(obj['columns'])!=tuple(names):
            raise ValueError('Wrong feature order '+g.name+' '+arm)
        objs.append(obj)
    return objs


class Replay:
    def __init__(self,d,g,score,mask,view):
        self.view=view
        self.names=g.names[view]
        self.score=score
        self.ids=np.flatnonzero(mask&np.isfinite(score))
        self.day=g.day[self.ids]
        self.pred=np.full((len(self.ids),len(self.names),2),np.nan)
        self.gap=0.
        self.folds=0

    def positions(self,start):
        i,j=self.day.searchsorted([start,start+plan.BLOCK])
        return slice(i,j)

    def update(self,g,start,fun):
        loc=self.positions(start)
        ix=self.ids[loc]
        if not len(ix):
            return
        x=g.x[self.view][ix]
        pred,gap=sm.permute(g.day[ix],g.asset[ix],x,self.names,self.score[ix],fun,sm.TEST['seed']+int(start))
        self.pred[loc]=pred
        self.gap=max(self.gap,gap)
        self.folds+=1

    def evaluate(self,d,g):
        if not np.isfinite(self.pred).all():
            raise ValueError('Skipped fold')
        ix=self.ids
        return sm.paths(len(d.days),self.day,g.asset[ix],g.x[self.view][ix],self.names,
                        g.own[ix],g.y[ix],self.score[ix],self.pred)

    def record(self,d,g,raw):
        series=self.evaluate(d,g)
        rows=sm.summarize(d,self.names,series)
        x=g.x[self.view]
        y=raw&np.isfinite(g.y)
        names=self.names
        for j,(_,flag,kind) in enumerate(sm.features(names)):
            v=x[:,j]
            m=y if flag is None else y&(x[:,flag]==1.)
            ic=sm.spearman(len(d.days),g.day[m],v[m],g.y[m])
            impact=np.abs(self.pred[:,j]-self.score[self.ids,None])>1.e-12
            row=rows[j]
            row.update(raw_ic=mt.average(ic),raw_days=int(np.isfinite(ic).sum()),
                       observed_rows=int(m.sum()),raw_unique=len(np.unique(v[m])),
                       moved_scores=int(impact.any(axis=1).sum()),
                       raw_dates=int((np.bincount(g.day[m])>=2).sum()))
        return dict(feature_set=self.view,fields=rows,rows=len(self.ids),folds=self.folds,gap=self.gap,
                    feature_rows=int(raw.sum()),realized=int(np.isfinite(g.y[self.ids]).sum()))


def scores(d,g,ref,src):
    if g.kind=='sector':
        vals=read.aligned(d,g,ref)
        return vals,None
    result=columns.load(d,g,src,list(FINE),weights=False)
    return result.values,result.receipt


def evaluate(d,g,src,ref):
    eligible=mt.eligible(d,g)
    vals,manifest=scores(d,g,ref,src)
    specs=FINE if g.kind=='leaf' else ({'J':'custom'} if g.name==plan.SHORT else DAILY)
    work={a:Replay(d,g,vals[a],eligible,v) for a,v in specs.items()}
    if any(np.any(~g.ok[v][work[k].ids]) for k,v in specs.items()):
        raise ValueError('Invalid feature support')
    for f,s in enumerate(d.starts):
        arms=[a for a,v in work.items() if v.positions(s).stop>v.positions(s).start]
        if not arms:
            continue
        origin=d.origin(s)
        if origin>=read.li.END or d.days[s]!=origin[:10]:
            raise ValueError('Unregistered training origin')
        state=control(src,origin,d.days[s]) if g.kind=='sector' else folded(src,g,origin,d.days[s],manifest['folds'][f])
        for a in arms:
            objects=models(g,state,a,work[a].names)
            def predict(x,take):
                return sum(estimators.predict(m,x) for m in objects)/len(objects)
            work[a].update(g,s,predict)
        del state
    details={}
    for k,v in specs.items():
        raw=eligible&bank.eligibility(g,v)
        if g.kind=='sector':
            raw&=d.p.valid[g.idx]
        if k in ('H8','H32','H34'):
            raw&=g.ok['bridge']&g.ok['enhanced']
        if k in ('AB8','AB34'):
            raw&=g.ok['enhanced']
        if np.any(~raw[work[k].ids]):
            raise ValueError('Misaligned factor universe')
        details[k]=work.pop(k).record(d,g,raw)
    counts=np.bincount(g.day[eligible],minlength=len(d.days))
    return dict(anchor=g.target,rows=len(g.ids),eligible=int(eligible.sum()),shadow=int(g.shadow.sum()),
                available=int(np.isfinite(g.y[eligible]).sum()),assets=len(set(g.asset[eligible])),
                days=int((counts>0).sum()),ranking_days=int((counts>=2).sum()),singletons=int((counts==1).sum()),
                methods=details)


def run(job,names):
    src,ref,ready=data(job)
    for name in names:
        d=deep.Extended(job.layout,job.b,ready,name) if job.scope=='sector' else ready
        g=d.group(name)
        metrics=evaluate(d,g,src,ref)
        del g,d
        gc.collect()
        yield name,metrics
