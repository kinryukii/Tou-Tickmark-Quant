"""Three-way direction, spline offset, PLS and mixed stock effects on the new T3 groups."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import (t3_long_bank as bank,t3_long_inputs as li,t3_long_targets as target,
               t3_direction_models as direction,t3_gam as gam,t3_joint_models as joint,
               t3_mixed_probability_repair as repair,t3_next_tech as tech,
               t3_sector_estimators as models)

NAME='structure'
SPEC=dict(target='T3',design=li.NAME+'-'+NAME,cutoff_exclusive=li.END,variables=target.CHOICE,
          logistic=direction.PARAMS['logistic'],spline=gam.PARAMS,shared=joint.PARAMS,
          intercept=repair.PARAMS,slope=tech.PARAMS['random_slope'],
          slope_values='sector standardized RS10 with absence mask; leaf vs lead fund 20 sessions',
          direction='own down, flat, up; use corrected solver for stock intercept; record conditional slope fallback',
          risk='PLS two/four calibrated separately on prior OOF only, other scores are probabilities',
          direction_context='ret5, volatility, gap; direct own/relative ridge plus weighted magnitude projections',
          minimum_class=direction.PARAMS['minimum_rows_per_direction_class'])
DEPENDENCIES=(__file__,joint.__file__,repair.__file__,tech.__file__,gam.__file__,*target.DEPS)
include=target.include
HEAVY=False
PLS={n:'pls'+str(n) for n in joint.OPTIONS['pls']}
MIX={option:'mixed'+str(i) for i,option in enumerate(joint.OPTIONS['mixed'])}
PROB={k:v for k,v in target.MOMENTS.items() if k.startswith('p')}


def strength(x,names,leaf):
    if leaf:
        return x[:,names.index('vs_fund_20')]
    return np.where(x[:,names.index('relative_strength_10_present')]>0,
                    x[:,names.index('relative_strength_10')],np.nan)


def regressions(d,out):
    for k,mask,y in (('own_ridge',d.own,d.y[:,3]-d.y[:,4]),('relative_ridge',d.rel,d.y[:,5])):
        if mask.any():
            w=bank.date_weights(d.day[mask])
            model=models.fit('ridge',d.names,d.x[mask],y[mask],w)
            out.model[k]=model
            out.fits+=1
            out.put(k,models.predict(model,d.z))


def ordinary(d,out,leaf):
    y=d.y[d.own,:3].argmax(axis=1)
    count=np.bincount(y,minlength=3)
    d.stats['classes']=count.tolist()
    if not len(y):
        return
    prior=(count+1)/(count.sum()+3)
    out.model['prior']=prior
    for i,name in enumerate(direction.CLASSES):
        out.put('prior_p'+name,np.full(len(d.z),prior[i]))
    if np.min(count)<SPEC['minimum_class']:
        for k in ('logistic','gam','linear3'):
            for name in direction.CLASSES:
                out.status[k+'_p'+name][d.valid]=3
        return
    x=d.x[d.own]
    w=bank.date_weights(d.day[d.own])
    sc=StandardScaler().fit(x,sample_weight=w)
    reg=LogisticRegression(**SPEC['logistic']).fit(sc.transform(x),y,sample_weight=w)
    out.model['logistic']=(sc,reg)
    out.fits+=1
    if len(d.z):
        proba=reg.predict_proba(sc.transform(d.z))
        for i,name in enumerate(direction.CLASSES):
            out.put('logistic_p'+name,proba[:,i])
    ids=[1,3,4] if leaf else list(gam.BASE_INDEXES)
    for k,add in (('gam',True),('linear3',False)):
        tr,z=gam._transformed(x[:,ids],additive=add)
        model=gam._Offset(tr,gam._coefficients(z,y,np.log(prior)))
        out.model[k]=(model,ids)
        out.fits+=1
        if len(d.z):
            proba=model.predict(d.z[:,ids],np.log(prior))
            for i,name in enumerate(direction.CLASSES):
                out.put(k+'_p'+name,proba[:,i])


def mixed(d,out,leaf):
    z,y,assets,days,center,scale=joint._prepare(d.x,d.y,d.asset,d.day)
    x=np.column_stack([np.ones(len(z)),z])
    raw=strength(d.x,d.names,leaf)
    knots=tech._slope_scale(raw,joint._weights(days))
    spread=tech._standardized_slope(raw,*knots)
    test_strength=strength(d.z,d.names,leaf)
    anchor=None
    slope_penalty=None
    for k,option in [*((v,q) for q,v in MIX.items()),('slope',None)]:
        if option:
            reg=repair.fit(d.x,y,assets,days,option)
            prob=reg.direction
            audit=dict(reg.audit)
            if option==tech.OPTION:
                anchor=prob
                slope_penalty=audit.get('stock_penalty')
            if prob is not None:
                out.fits+=1
        else:
            prob=None
            audit=dict(status='insufficient_direction_support')
            if anchor is not None and min(d.stats['classes'])>=SPEC['minimum_class']:
                prob,audit=tech._logistic_slope(x[d.own],y[d.own,:3],assets[d.own],days[d.own],
                                               spread[d.own],anchor,slope_penalty)
                out.fits+=int(audit['status']=='converged')
        heads={}
        for mask,cols in joint._mask_groups(y[:,3:]):
            labels=y[np.ix_(mask,[v+3 for v in cols])]
            if option:
                model,_=joint._mixed_continuous(x[mask],labels,assets[mask],days[mask],
                    joint.PARAMS['mixed']['empirical_multiplier'][option])
            else:
                model,_=tech._continuous(x[mask],labels,assets[mask],days[mask],spread[mask],'slope')
            heads[tuple(('up','down','relative')[i] for i in cols)]=model
            out.fits+=1
        trained=tech.Mixed(center,scale,knots,prob,heads,())
        out.model[k]=trained
        d.stats[k]=audit
        if len(d.z):
            values=trained.score(d.z,d.names_test,test_strength)
            for name in ('up','down','relative'):
                values.setdefault(name,np.full(len(d.z),np.nan))
            values.setdefault('probability',np.full((len(d.z),3),np.nan))
            out.moments(k,values)


def fit(g,start,origin,test,terminal):
    d=target.prepare(g,start,origin,test)
    units=target.prefix_units(PLS.values(),target.RAW)
    units.update(target.prefix_units([*MIX.values(),'slope'],target.MOMENTS))
    units.update(target.prefix_units(['prior','logistic','gam','linear3'],PROB))
    units.update(own_ridge='own_return',relative_ridge='excess_return')
    out=target.Block(d,units)
    if not len(d.ids):
        return out.result()
    regressions(d,out)
    ordinary(d,out,g.kind=='leaf')
    for n,model in joint.fit_candidates('pls',d.x,d.y,d.asset,d.day).items():
        k=PLS[n]
        out.model[k]=model
        d.stats[k]=model.audit
        out.fits+=1
        out.moments(k,joint.predict(model,d.z,d.names_test))
    mixed(d,out,g.kind=='leaf')
    return out.result()
