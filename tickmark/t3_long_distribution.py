"""Conditional distributions, own-return quantiles and downside event probabilities."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.linear_model import QuantileRegressor,Ridge
from sklearn.preprocessing import StandardScaler

from . import (t3_long_inputs as li,t3_long_targets as target,t3_long_bank as bank,
               t3_distribution_models as dist,t3_next_risk_fusion as risk,t3_consumer_tail as tail)

NAME='distribution'
SPEC=dict(target='T3',design=li.NAME+'-'+NAME,cutoff_exclusive=li.END,variables=target.CHOICE,
          distribution=dist.PARAMS,options=dist.OPTIONS,risk=risk.PARAMS,conditional=tail.PARAMS,
          quantile='own conditional quantile regression for original XLY negative losses; histogram q10,q90 all',
          tail='event own return at most -5%, logistic and histogram, conditional severity ridge',
          comparison='same qualified rows, no cross-head target imputation')
DEPENDENCIES=(__file__,dist.__file__,risk.__file__,tail.__file__,*target.DEPS)
include=target.include
HEAVY=True
ARMS={(k,v):k+str(v) for k,vs in dist.OPTIONS.items() for v in vs}
TAIL={'q10':'own_quantile_10','q90':'own_quantile_90','tail_logit':'probability_tail',
      'tail_tree':'probability_tail','severity':'conditional_excess_loss'}
MOMENTS=dict(target.MOMENTS,q10='own_quantile_10',relative_q10='relative_quantile_10')


def downside(d,out,industry):
    obs=d.own
    if not obs.any():
        return
    x=d.x[obs]
    y=d.y[obs,3]-d.y[obs,4]
    dates=d.day[obs]
    w=bank.date_weights(dates)
    scale=StandardScaler().fit(x,sample_weight=w)
    z=scale.transform(x)
    out.model['scale']=scale
    cutoff=risk.PARAMS['tail_boundary_inclusive']
    severe=y<=cutoff
    d.stats['tail']=dict(severe=int(severe.sum()),days=int(len(np.unique(dates[severe]))))
    logit=risk._logit(z,severe.astype(int),w)
    if logit is not None:
        tree=HistGradientBoostingClassifier(**risk.PARAMS['tree']).fit(x,severe,sample_weight=w)
        out.model.update(tail_logit=logit,tail_tree=tree)
        out.fits+=2
        if len(d.z):
            out.put('tail_logit',logit.predict_proba(scale.transform(d.z))[:,1])
            out.put('tail_tree',tree.predict_proba(d.z)[:,1])
    else:
        for k in ('tail_logit','tail_tree'):
            out.status[k][d.valid]=3
    model=risk._ridge(z,np.maximum(cutoff-y,0.),dates,severe)
    if model is not None:
        out.model['severity']=model
        out.fits+=1
        if len(d.z):
            out.put('severity',np.maximum(0,model.predict(scale.transform(d.z))))
    for q in risk.PARAMS['quantiles']:
        model=HistGradientBoostingRegressor(loss='quantile',quantile=q,
                    **risk.PARAMS['tree']).fit(x,y,sample_weight=w)
        k='q'+str(round(100*q))
        out.model[k]=model
        out.fits+=1
        if len(d.z):
            out.put(k,model.predict(d.z))
    if industry==tail.INDUSTRY:
        losses=y<0
        if len(np.unique(dates[losses]))<risk.PARAMS['severity_minimum_dates']:
            return
        sc=StandardScaler().fit(x[losses])
        training=sc.transform(x[losses])
        out.model['loss_scale']=sc
        for k,cls,option in (('loss_q90',QuantileRegressor,'quantile_regressor'),('loss_mean',Ridge,'ridge')):
            model=cls(**tail.PARAMS[option]).fit(training,-y[losses])
            out.model[k]=model
            out.fits+=1
            if len(d.z):
                out.put(k,np.maximum(0,model.predict(sc.transform(d.z))))


def fit(g,start,origin,test,terminal):
    d=target.prepare(g,start,origin,test)
    units=target.prefix_units(ARMS.values(),MOMENTS)
    units.update(TAIL)
    if g.name==tail.INDUSTRY:
        units.update(loss_q90='conditional_loss_q90',loss_mean='conditional_loss_mean')
    out=target.Block(d,units)
    if not len(d.ids):
        return out.result()
    downside(d,out,g.name)
    for (name,option),key in ARMS.items():
        model=dist.fit(name,d.x,d.y,d.asset,d.day,option)
        pred=dist.predict(model,d.z,d.names_test)
        out.moments(key,pred)
        for k in ('q10','relative_q10'):
            out.put(key+'_'+k,pred[k])
        out.model[key]=model
        out.fits+=int(model.own is not None)+int(model.relative is not None)
        d.stats[key]=model.audit
    return out.result()
