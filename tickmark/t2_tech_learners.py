"""A frozen panel experiment. All candidate fits on one time origin are one recoverable unit."""
import sys
import numpy as np
from . import t2_tech_shared as shared
from .t2_tech_aligned import f,fit

RUNTIME='runtime-lgb46-cb128'
TREE_VERSIONS=dict(lightgbm='4.6.0',catboost='1.2.8')
LIGHT=dict(learning_rate=.055,max_depth=3,num_leaves=7,min_data_in_leaf=60,
           lambda_l2=10.,max_bin=48,seed=4267,num_threads=1,deterministic=True,
           force_col_wise=True,verbosity=-1)
RANKER=dict(objective='lambdarank',metric='ndcg',label_gain=list(range(11)),
            lambdarank_truncation_level=7)
CAT=dict(iterations=32,depth=3,learning_rate=.05,loss_function='RMSE',l2_leaf_reg=15.,
         random_seed=4267,random_strength=0.,thread_count=1,allow_writing_files=False,
         verbose=False,bootstrap_type='No',border_count=48,boosting_type='Plain')
ROUNDS=32
MIN_RANK=120
MODEL_FILES=['coefficients.npz','catboost.cbm','light.txt','rank.txt']
ABLAT=('lag','base','path','peer','all34','sector')
CONTROL=('local','pool','hier','weak','strong','rolling','decay','elastic')
LINEAR=CONTROL+ABLAT
TREES=('light','cat')
RANKS=('rank_pool','rank_hier','rank_light','rank_anchor')
HEADS=('total','excess_xlk','win')
CANDIDATES=('hier','weak','strong','rolling','decay')
DERIVED=('adaptive','calibrated')
CORE_CASES=[('local','local',.5),('pool','pool',.5),('hier','hier',.5),
            ('weak','hier',shared.GRID[0]),('strong','hier',shared.GRID[-1])]
PLAN=dict(regression=CORE_CASES,ablation=ABLAT,penalty='lambda times total training weight; global intercept free',
         hierarchy='shared + theme + fund intercept and slope deviations, distinct shrinkage floors',
         penalty_scales=shared.SHRINK,weights=shared.WEIGHT_POLICY,standardize='fold weighted global per feature',
         clip_sigma=shared.CLIP,elastic=shared.NET,ranking=RANKS,min_rank_days=MIN_RANK,
         rank_objective='pooled or hierarchical ridge on centered percentiles, plus LambdaRank on relevance 0..10',
         regularization=.5,window=shared.WINDOW,decay_half_life=shared.HALF,trees=TREE_VERSIONS,light=LIGHT,
         rounds=ROUNDS,ranker=RANKER,cat=CAT,heads=HEADS,probability='linear probability constrained to [0,1]',
         prediction='total, excess, probability for linear methods; trees target excess; ranks are distinct units')


def libraries(project):
    env=project.path('training','engineering','t2','tech_vtwo',RUNTIME)
    if env.is_dir() and str(env) not in sys.path:
        sys.path.insert(0,str(env))
    import lightgbm as lgb, catboost as cb
    for library in [lgb,cb]:
        if library.__version__!=TREE_VERSIONS[library.__name__]:
            raise ValueError('Incorrect tree dependency version')
    return lgb,cb


def feature_key(name):
    if name in ABLAT:
        return name
    if name in RANKS:
        return 'rank9' if name=='rank_anchor' else 'rank'
    return 'core'


def mask_key(name):
    return {'rank9':'rank9_ok','rank':'rank_ok'}.get(feature_key(name),'eligible')


def cases(name):
    if name in TREES:
        return ('excess_xlk',)
    if name in RANKS:
        return ('score',)
    return HEADS


def columns():
    return [name+'_'+h for name in LINEAR+TREES+RANKS+DERIVED for h in cases(name)]


def batches(P,s):
    n=len(P['days'])
    left=max(0,s-f.MATURITY)
    groups={}
    for k,mask in [('main',P['valid']),('rank',np.isfinite(P['rank'])),('rank9',np.isfinite(P['rank9']))]:
        time,ids=np.nonzero(mask[:left])
        if len(time) and time[-1]+f.MATURITY>=s:
            raise ValueError('Future training row')
        dates=len(np.unique(time))
        ready=dates>=(fit.MIN['etf'] if k=='main' else MIN_RANK)
        if k!='main' and s<n and not P[k+'_ok'][s:s+f.plan.BLOCK].any():
            ready=False
        groups[k]=(time,ids,ready)
    return groups


def summary(P,s,groups):
    dates=P['days']
    def one(t,ids,ready):
        return dict(rows=len(t),dates=len(np.unique(t)),fitted=bool(ready),
                    per_fund=np.bincount(ids,minlength=len(P['symbols'])).tolist(),
                    first=dates[t[0]] if len(t) else None,
                    last_label_clock=P['panel']['decision_at'][t[-1]+f.MATURITY] if len(t) else None)
    return dict(origin=int(s),decision=dates[s] if s<len(dates) else 'terminal',
                training={k:one(*v) for k,v in groups.items()})


def tree_train(lib,dest,x,y,day,ids,theme,rank=False):
    lgb,cb=lib
    w=shared.weights(day,theme[ids])
    if rank:
        sizes=np.unique(day,return_counts=True)[1]
        if (sizes<3).any() or (np.diff(day)<0).any():
            raise ValueError('Bad rank queries')
        dataset=lgb.Dataset(x,label=np.rint((y+1)*5).astype('int32'),group=sizes,weight=w)
        booster=lgb.train(dict(LIGHT,**RANKER),dataset,num_boost_round=ROUNDS)
        booster.save_model(str(dest/'rank.txt'))
        return {'rank_light':booster}
    dataset=lgb.Dataset(x,label=y,weight=w)
    booster=lgb.train(dict(LIGHT,objective='regression'),dataset,num_boost_round=ROUNDS)
    booster.save_model(str(dest/'light.txt'))
    cat=cb.CatBoostRegressor(**CAT).fit(x,y,sample_weight=w)
    cat.save_model(str(dest/'catboost.cbm'))
    return dict(light=booster,cat=cat)


def train(P,s,groups,lib,dest):
    day,ids,ready=groups['main']
    if not ready:
        raise ValueError('Ineligible model fold')
    theme=P['theme']
    y=P['y'][day,ids]
    y=np.column_stack((y,y[:,1]>0))
    x=P['x']['core'][day,ids]
    linear=shared.ridge_models(x,y,day,ids,theme,CORE_CASES)
    for name in ABLAT:
        z=P['x'][name][day,ids]
        linear.update(shared.ridge_models(z,y,day,ids,theme,[(name,'hier',.5)]))
    window=day>=s-f.MATURITY-shared.WINDOW
    linear.update(shared.ridge_models(x[window],y[window],day[window],ids[window],theme,
                                      [('rolling','hier',.5)]))
    linear.update(shared.ridge_models(x,y,day,ids,theme,[('decay','hier',.5)],age=s-f.MATURITY-1-day))
    linear['elastic']=shared.elastic(x,y,day,ids,theme)
    trees=tree_train(lib,dest,x,y[:,1],day,ids,theme)
    for k,settings in [('rank',[('rank_hier','hier',.5),('rank_pool','pool',.5)]),
                       ('rank9',[('rank_anchor','hier',.5)])]:
        d,j,ready=groups[k]
        if not ready:
            continue
        z=P['x'][k][d,j]
        target=P[k][d,j]
        linear.update(shared.ridge_models(z,target[:,None],d,j,theme,settings))
        if k=='rank':
            trees.update(tree_train(lib,dest,z,target,d,j,theme,rank=True))
    if 'rank_light' not in trees:
        (dest/'rank.txt').write_bytes(b'')
    np.savez_compressed(dest/'coefficients.npz',**{k+'__'+v:a for k,m in linear.items() for v,a in m.items()})
    return linear,trees


def restore(dest,names,lib):
    lgb,cb=lib
    linear={}
    with np.load(dest/'coefficients.npz',allow_pickle=False) as src:
        for name in src.files:
            k,key=name.split('__')
            linear.setdefault(k,{})[key]=src[name]
    trees={'light':lgb.Booster(model_file=str(dest/'light.txt')),
           'cat':cb.CatBoostRegressor().load_model(str(dest/'catboost.cbm'))}
    if 'rank_light' in names:
        trees['rank_light']=lgb.Booster(model_file=str(dest/'rank.txt'))
    if sorted([*linear,*trees])!=names:
        raise ValueError('Incomplete fitted method set')
    return linear,trees


def forecast(P,s,models):
    linear,trees=models
    out={}
    terminal=s==len(P['days'])
    start=s-1 if terminal else s
    stop=min(len(P['days']),s+f.plan.BLOCK)
    for name,model in [*linear.items(),*trees.items()]:
        support=P[mask_key(name)][start:stop]
        d,j=np.nonzero(support)
        if not len(d):
            if not terminal:
                raise ValueError('No forward support for fitted method')
            continue
        x=P['x'][feature_key(name)][d+start,j]
        if name in linear:
            values=shared.predict(model,x,j)
            if name in LINEAR:
                values[:,2]=np.clip(values[:,2],0,1)
        elif name=='cat':
            values=model.predict(x,thread_count=1)[:,None]
        else:
            values=model.predict(x,num_threads=1)[:,None]
        if not np.isfinite(values).all():
            raise ValueError('Invalid predictions')
        for col,head in enumerate(cases(name)):
            arr=np.full(support.shape,np.nan)
            arr[d,j]=values[:,col]
            out[name+'_'+head]=arr
    return out
