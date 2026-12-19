"""Post-exposure convergence sensitivity. Refit only original runs reaching the iteration cap."""
import hashlib
import json
import pickle
import zlib

import numpy as np
from sklearn.base import clone

from . import (storage,t3_deep as deep,t3_long_bank as bank,t3_long_inputs as li,
               t3_long_numerics as num,t3_long_read as read,t3_long_targets as target,
               t3_sector_plan as plan)
from .layout import safe_child

PARAMS={'mlp':num.rank.SPEC['neural'],'logistic':num.structure.SPEC['logistic']}
FACTOR=10
UNITS=dict(mlp='excess_return',**target.prefix_units(['logistic'],num.structure.PROB))


def reestimate(label,sc,old,d):
    num.check_scale(sc)
    params=old.get_params()
    if any(params[k]!=v for k,v in PARAMS[label].items()):
        raise ValueError('Different baseline parameters')
    reached=int(np.max(old.n_iter_))
    log=dict(prior=reached,original_limit=int(old.max_iter),trigger=reached>=old.max_iter)
    if not log['trigger']:
        return None,log
    rel=label=='mlp'
    mask=d.rel if rel else d.own
    x=sc.transform(d.x[mask])
    y=d.y[mask,5] if rel else d.y[mask,:3].argmax(axis=1)
    w=bank.date_weights(d.day[mask])
    cap=old.max_iter*FACTOR
    new=clone(old).set_params(max_iter=cap).fit(x,y,sample_weight=w)
    coefs=(*new.coefs_,*new.intercepts_) if rel else (new.coef_,new.intercept_)
    if not all(np.isfinite(c).all() for c in coefs):
        raise ValueError('Invalid weights')
    steps=int(np.max(new.n_iter_))
    log.update(steps=steps,cap=cap,at_limit=steps>=cap)
    return new,log


class More:
    NAME='iterations'
    HEAVY=False
    DEPENDENCIES=(__file__,num.__file__,read.__file__,*target.DEPS)
    @staticmethod
    def include(name):
        return name in plan.PRIMARY

    def __init__(self,layout,b,ek):
        self.inputs=num.design(layout,b,ek,'sector')[3]
        self.cache={}
        self.SPEC=dict(target='T3',design=li.NAME+'-'+self.NAME,cutoff_exclusive=li.END,
             prior={k:dict(fit=v[0],manifest=storage.digest(v[2])) for k,v in self.inputs.items()},
             support=target.CHOICE,params=PARAMS,multiplier=FACTOR,cohorts=plan.PRIMARY,
             adjustment='only original n_iter_ >= max_iter; refit from original seed, frozen fold-specific scaler',
             role='post-exposure sensitivity only, no tuning, no portfolio action, other forecasts unchanged')

    def previous(self,label,g,tag,origin,d):
        key,roots,summary=self.inputs[label]
        pair=(label,g.name)
        if pair not in self.cache:
            r=read.checked_group(roots,key,g.name,expected=summary['groups'][g.name]['manifest'])
            self.cache[pair]={v['tag']:v['receipt'] for v in r['folds']}
        digest=self.cache[pair][tag]
        folder=safe_child(roots['training'],g.name,tag)
        raw=safe_child(folder,'receipt.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError('Unbound original fold')
        r=json.loads(raw)
        if (r['fit']!=key or r['origin']!=origin or r['group']!=g.name or r['tag']!=tag or
                any(r['stats'][s]!=d.stats[s] for s in ('relative','own'))):
            raise ValueError('Different training cohort')
        if not r['model']:
            return None,digest
        raw=safe_child(folder,'weights.z').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=r['model']:
            raise ValueError('Incorrect original estimator')
        return pickle.loads(zlib.decompress(raw)).get(label),digest

    def fit(self,g,start,origin,test,terminal):
        d=target.prepare(g,start,origin,test)
        out=target.Block(d,UNITS)
        tag='terminal' if terminal else origin[:10]
        classes=np.bincount(d.y[d.own,:3].argmax(axis=1),minlength=3)
        supported={'mlp':d.rel.any(),'logistic':min(classes)>=num.structure.SPEC['minimum_class']}
        for label,fields in num.FIELDS.items():
            previous,digest=self.previous(label,g,tag,origin,d)
            if (previous is not None)!=bool(supported[label]):
                raise ValueError('Support differs from original')
            if previous is None:
                if label=='logistic' and d.own.any():
                    for k in fields:
                        out.status[k][d.valid]=3
                continue
            sc,old=previous
            new,log=reestimate(label,sc,old,d)
            d.stats['retry_'+label]=dict(log,original_receipt=digest)
            if new is None:
                for k in fields:
                    out.status[k][d.valid]=6
                continue
            out.model[label]=(sc,new)
            out.fits+=1
            if not len(d.z):
                continue
            z=sc.transform(d.z)
            score=new.predict(z)[:,None] if label=='mlp' else new.predict_proba(z)
            if not np.isfinite(score).all():
                raise ValueError('Nonfinite sensitivity forecast')
            for k,value in zip(fields,score.T,strict=True):
                out.put(k,value)
        return out.result()


def run(layout,b,ek,*,verify=False):
    return deep.run(layout,b,ek,More(layout,b,ek),verify=verify)
