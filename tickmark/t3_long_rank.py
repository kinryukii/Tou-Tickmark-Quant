"""Same-date ranking, neural and random-feature regressions. All ranks follow the published parent."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor,GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from . import (methods,t3_long_bank as bank,t3_long_inputs as li,t3_long_targets as target,
               t3_sector_plan as sectors,t3_pairwise as pair,t3_next_tech as tech,
               t3_rff_kernel as rff,t3_industrial_trees as forest)

NAME='ranking'
SPEC=dict(target='T3',design=li.NAME+'-'+NAME,cutoff_exclusive=li.END,variables=target.CHOICE,
          pair=pair.PARAMS,lambda_mart=tech.RANK,lambda_tree=tech.TREE,trees=forest.PARAMS,
          rff=dict(seed=rff.SEED,lambdas=rff.LAMBDAS,columns=rff.FEATURES_RFF,gamma=rff.GAMMA,
                   inputs='first 8 of active view; leaf includes three fund variables; original unweighted grid'),
          neural=methods.T3_CHALLENGER_PARAMS,rank_dates=sectors.MINIMUM['multi'],
          models='same-feature ridge/pairwise, LambdaMART, extra trees, leaf20 industrial, MLP, RFF and linear ridge',
          labels='rank and regress relative returns; never train on supplemental statuses; no tuning')
DEPENDENCIES=(__file__,methods.__file__,pair.__file__,tech.__file__,rff.__file__,forest.__file__,*target.DEPS)
include=target.include
HEAVY=False


def pair_rows(g,d):
    for j in np.flatnonzero(d.rel):
        i=d.ids[j]
        yield dict(sample_id=g.ids[i],industry=g.name,decision_at=g.decision[i],features=d.x[j],
                   features_available_at=g.decision[i],end_at=g.end[i],label_available_at=g.mature[i],y=g.y[i])


def fit(g,start,origin,test,terminal):
    d=target.prepare(g,start,origin,test)
    units={n:'excess_return' for n in ('paired_ridge','mlp','extra')}
    units.update(pairwise='rank_score',lambdamart='rank_score')
    if g.name==forest.INDUSTRY:
        units['leaf20']='excess_return'
    for method in rff.METHODS:
        units.update({method+str(i):'excess_return' for i in range(len(rff.LAMBDAS))})
    out=target.Block(d,units)
    if not d.rel.any():
        return out.result()
    x,y,dates=d.x[d.rel],d.y[d.rel,5],d.day[d.rel]
    w=bank.date_weights(dates)
    count=sectors.MINIMUM['multi']
    result,info=pair.fit_fold(pair_rows(g,d),origin,min_train_dates=count,feature_names=d.names)
    d.stats['pairs']=info
    for method,model in result.items():
        k='pairwise' if method==pair.PAIRWISE else 'paired_ridge'
        out.model[k]=model
        out.fits+=1
        if len(d.z):
            out.put(k,model.predict(d.z))
    valid=tech._paired_dates(y,dates)
    if len(valid)>=count:
        grades=np.zeros(len(x),dtype=int)
        for ids,values in valid:
            grades[ids]=values
        model,pairs=tech._fit_lambda(x,grades,[ids for ids,_ in valid])
        d.stats['lambdamart']=dict(days=len(valid),pairs=pairs,trees=len(model.steps))
        out.model['lambdamart']=model
        out.fits+=1
        if len(d.z):
            out.put('lambdamart',model.predict(d.z))
    sc=StandardScaler().fit(x,sample_weight=w)
    mlp=MLPRegressor(**methods.T3_CHALLENGER_PARAMS).fit(sc.transform(x),y,sample_weight=w)
    out.model['mlp']=(sc,mlp)
    d.stats['mlp']=dict(iterations=int(mlp.n_iter_),final_loss=float(mlp.loss_))
    out.fits+=1
    if len(d.z):
        out.put('mlp',mlp.predict(sc.transform(d.z)))
    for name,cls,settings in (('extra',ExtraTreesRegressor,forest.EXTRA),
                              ('leaf20',GradientBoostingRegressor,forest.LEAF20)):
        if name not in units:
            continue
        model=cls(**forest.PARAMS[settings]).fit(x,y,sample_weight=w)
        out.model[name]=model
        out.fits+=1
        if len(d.z):
            out.put(name,model.predict(d.z))
    grid=rff.fit_grid(x[:,:8],y)
    out.model['rff_grid']=grid
    out.fits+=len(rff.LAMBDAS)*len(rff.METHODS)
    if len(d.z):
        for method,pred in rff.predict_grid(grid,d.z[:,:8]).items():
            for i in range(len(rff.LAMBDAS)):
                out.put(method+str(i),pred[:,i])
    return out.result()
