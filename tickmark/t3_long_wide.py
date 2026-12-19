"""Full 34-column branch for every supported tech leaf plus full-width random features for both levels."""
from copy import copy
from functools import lru_cache
from math import sqrt,tau

import numpy as np
from sklearn.preprocessing import StandardScaler

from . import (t3_long_bank as bank,t3_long_targets as target,t3_long_inputs as li,t3_sector_plan as plan,
       t3_long_rank as rank,t3_long_structure as structure,t3_long_distribution as dist,
       t3_bounded_kernel as kernel,t3_long_blend as blend,t3_long_runner as runner,t3_deep as deep)

rff=rank.rff
RULE=dict(target='T3',design='wide-34',cutoff_exclusive=li.END,names=plan.ENHANCED,
    inputs='all 34 verified daily variables. In a leaf require membership, original 14-view support and prior-day 34-vector',
    alignment='training and scoring masks identical to the 34-column local tree. Own and relative label masks separate.',
    options='all existing settings. GAM retains the same three designated sources, RFF compares first 8 and all 34',
    rff=dict(kernel='Gaussian, gamma=1/p',penalties=rff.LAMBDAS,seed=rff.SEED,features=rff.FEATURES_RFF,
             fit='standardize inside fold, original unweighted estimator, no lambda choice'),
    supplementary='14-variable leaf fits remain separately available for longer coverage. Do not use outcomes to replace missing features')
MODULES=(rank,structure,dist,kernel)
CODE=tuple(dict.fromkeys((__file__,*blend.DEPS,*(p for m in MODULES for p in m.DEPENDENCIES))))


@lru_cache(maxsize=2)
def projection(width):
    if width not in (8,34):
        raise ValueError('Unregistered embedding width')
    rng=np.random.Generator(np.random.PCG64(rff.SEED))
    weights=rng.normal(0.,sqrt(2/width),size=(width,rff.FEATURES_RFF))
    offset=rng.uniform(0.,tau,size=rff.FEATURES_RFF)
    weights.flags.writeable=offset.flags.writeable=False
    return weights,offset


def embed(x):
    weights,offsets=projection(x.shape[1])
    return sqrt(2/rff.FEATURES_RFF)*np.cos(x@weights+offsets)


def grid(x,y,z):
    standard=StandardScaler().fit(x)
    data=standard.transform(x)
    forward=(z-standard.mean_)/standard.scale_
    mean=float(y.mean())
    model={'standard':standard}
    output={}
    for k in rff.METHODS:
        u,v=(embed(data),embed(forward)) if k=='rff_ridge' else (data,forward)
        coef,bias=rff._fit_branch(u,y-mean,mean,5,rff=False)
        model[k]=coef,bias
        output[k]=v@coef+bias
    return model,output


def enriched(g):
    if g.kind!='leaf':
        return g
    if not hasattr(g,'wide'):
        h=copy(g)
        h.kind='leaf34'
        h.ok=dict(g.ok,enhanced=bank.eligibility(g,'enhanced'))
        if (tuple(g.names['enhanced'])!=plan.ENHANCED or np.any(h.ok['enhanced']&g.shadow)
            or np.any((g.source<0)&h.ok['enhanced'])):
            raise ValueError('Unavailable enhanced leaf source')
        g.wide=h
    return g.wide


def random_features(g,start,origin,test):
    d=target.prepare(g,start,origin,test,'enhanced')
    out=target.Block(d,{f'full_{m}{i}':'excess_return' for m in rff.METHODS for i in range(len(rff.LAMBDAS))})
    if d.rel.any():
        model,pred=grid(d.x[d.rel],d.y[d.rel,5],d.z)
        out.model.update(model)
        for k,x in pred.items():
            for i,v in enumerate(x.T):
                out.put('full_'+k+str(i),v)
                out.fits+=1
    return out.result()


class Full:
    HEAVY=True
    DEPENDENCIES=CODE
    def __init__(self,scope):
        if scope not in ('sector','themes'):
            raise ValueError('Unknown full daily scope')
        self.scope=scope
        self.NAME='full-kernels' if scope=='sector' else 'leaf34'
        self.modules=() if scope=='sector' else MODULES
        self.SPEC=dict(RULE,design=li.NAME+'-'+self.NAME,scope=scope,components={k.NAME:k.SPEC for k in self.modules},
                    cohort='confirmed broad' if scope=='sector' else 'confirmed 14 plus prior-parent 34',
                    active=list(plan.PRIMARY) if scope=='sector' else 'only the 36 theme or fund-based cohorts')

    def include(self,name):
        return name in plan.PRIMARY if self.scope=='sector' else name not in plan.ACTIVE

    def fit(self,g,start,origin,test,terminal):
        h=enriched(g)
        out=random_features(h,start,origin,test)
        for module in self.modules:
            v=module.fit(h,start,origin,test,terminal)
            if set(out['pred'])&set(v['pred']):
                raise ValueError('Ambiguous method')
            for field in ('pred','status','units'):
                out[field].update(v[field])
            out['fits']+=v['fits']
            out['model'][module.NAME]=v['model']
            for name,c in v['stats'].items():
                out['stats'][module.NAME+'_'+name]=c
        return out


def fit_full(layout,b,ek,scope,*,verify=False):
    module=Full(scope)
    return (deep.run(layout,b,ek,module,verify=verify) if scope=='sector' else
                runner.run(layout,b,module,verify=verify))


class WideStage:
    DEPENDENCIES=CODE

    def layer(self,g,key,fields):
        source='calibration' if key=='calibration' else 'full'
        if not hasattr(g,'full_cache'):
            g.full_cache={}
        if source not in g.full_cache:
            g.full_cache[source]=blend.Wave.layer(self,g,source,None)
        return {k:g.full_cache[source][k] for k in fields}

    def fit(self,g,start,origin,test,terminal):
        return super().fit(enriched(g),start,origin,test,terminal)


class Calibration(WideStage,blend.Calibrate):
    def __init__(self,layout,b,ek):
        blend.Wave.__init__(self,layout,b,ek,'themes','leaf34-calibration',dict(full=Full('themes')))
        self.SPEC['inputs']=RULE


class Pool(WideStage,blend.Pool):
    def __init__(self,layout,b,ek):
        blend.Wave.__init__(self,layout,b,ek,'themes','leaf34-pool',dict(full=Full('themes'),
                                        calibration=Calibration(layout,b,ek)))
        self.SPEC['inputs']=RULE


def second_stage(layout,b,ek,*,verify=False):
    for module in (Calibration,Pool):
        module(layout,b,ek).run(layout,b,ek,verify)
