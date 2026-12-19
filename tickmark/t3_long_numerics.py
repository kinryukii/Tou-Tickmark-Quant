"""Check fixed historical scaling and optimizer warnings without fitting another estimator."""
import gc
import hashlib
import pickle
import zlib
import numpy as np

from . import (t3_deep as deep,t3_long_bank as bank,t3_long_compare as paired,
               t3_long_rank as rank,t3_long_read as read,t3_long_structure as structure,
               t3_sector_plan as plan,storage)
from .layout import safe_child

NAME='scaling-check'
FIELDS={'mlp':('mlp',),'logistic':tuple('logistic_p'+n for n in structure.direction.CLASSES)}
RULE=dict(arms=FIELDS,view='frozen enhanced sector inputs',role='read back all saved MLP and logistic scorers',
   checks='bound receipts, scale, parameter finiteness, negative variance treatment, iteration limits, reproduction',
   tolerance=1.e-10,restriction='no optimization, thresholding, new prediction payload or model changes')


def design(layout,b,ek,scope):
    if scope!='sector':
        raise ValueError('Audit limited to sector MLP and logistic checkpoints')
    inputs={}
    for label,mod in [('mlp',rank),('logistic',structure)]:
        key,_,roots,_=deep.design(layout,b,ek,mod)
        inputs[label]=paired.source(key,roots)
    return paired.identity(layout,scope,NAME,RULE,inputs,list(plan.PRIMARY),
                             [__file__,read.__file__,paired.__file__,bank.__file__])


def check_scale(sc):
    if (not all(np.isfinite(v).all() for v in (sc.mean_,sc.scale_,sc.var_)) or
            np.any(sc.scale_<=0) or len(sc.scale_)!=len(plan.ENHANCED)):
        raise ValueError('Invalid stored feature scaler')
    negative=sc.var_<0
    if np.any(sc.scale_[negative]!=1.):
        raise ValueError('Negative variance was used without a constant-column safeguard')
    return int(negative.sum()),float(min(0.,np.min(sc.var_)))


def inspect(d,g,label,source):
    key,roots,summary=source
    fields=FIELDS[label]
    stage=read.stage(d,g,key,roots,fields,weights=True,expected=summary['groups'][g.name]['manifest'])
    stats=dict(folds=0,scalers=0,at_limit=0,negative_variance=0,negative_folds=0,minimum_variance=0.,
               compared_rows=0,compared_values=0,max_abs_gap=0.,terminal_limit=None,
               warning_folds=0,sqrt_warning_folds=0,convergence_warning_folds=0)
    for pos,record in zip(d.windows(),stage.receipt['folds'],strict=True):
        tag=record['tag']
        stats['folds']+=1
        folder=safe_child(roots['training'],g.name,tag)
        rp=safe_child(folder,'receipt.json')
        receipt=storage.read(rp)
        if (storage.file_hash(rp)!=record['receipt'] or receipt['fit']!=key or
            receipt['origin']!=d.origin(pos)):
            raise ValueError('Unbound stored scorer')
        warnings=receipt['warnings']
        stats['warning_folds']+=int(bool(warnings))
        stats['sqrt_warning_folds']+=int(any('invalid value encountered in sqrt' in w for w in warnings))
        stats['convergence_warning_folds']+=int(any('ConvergenceWarning' in w for w in warnings))
        ids=bank.forward(g,pos,len(d.days))
        scores=np.column_stack([stage.values[k][ids] for k in fields])
        if not receipt['model']:
            if np.isfinite(scores).any():
                raise ValueError('Prediction without saved estimator')
            continue
        # Only these locally trained models, already verified against the group and fold SHA256.
        data=safe_child(folder,'weights.z').read_bytes()
        if hashlib.sha256(data).hexdigest()!=receipt['model']:
            raise ValueError('Wrong retained model')
        models=pickle.loads(zlib.decompress(data))
        if label not in models:
            if np.isfinite(scores).any():
                raise ValueError('Missing fitted method')
            continue
        sc,est=models[label]
        count,minimum=check_scale(sc)
        stats['scalers']+=1
        stats['negative_variance']+=count
        stats['negative_folds']+=int(count>0)
        stats['minimum_variance']=min(stats['minimum_variance'],minimum)
        params=(*est.coefs_,*est.intercepts_) if label=='mlp' else (est.coef_,est.intercept_)
        if not all(np.isfinite(value).all() for value in params):
            raise ValueError('Invalid estimator weights')
        limit=bool(np.max(est.n_iter_)>=est.max_iter)
        stats['at_limit']+=int(limit)
        if tag=='terminal':
            stats['terminal_limit']=limit
        use=g.ok['enhanced'][ids]
        if not np.array_equal(np.isfinite(scores),np.repeat(use[:,None],len(fields),axis=1)):
            raise ValueError('Nonfinite prediction on supported rows')
        if not use.any():
            continue
        x=sc.transform(g.x['enhanced'][ids[use]])
        if not np.isfinite(x).all():
            raise ValueError('Invalid transformed features')
        predicted=est.predict(x)[:,None] if label=='mlp' else est.predict_proba(x)
        if not np.allclose(scores[use],predicted,rtol=0.,atol=RULE['tolerance']):
            raise ValueError('Unable to reproduce a saved fold')
        stats['compared_rows']+=len(x)
        stats['compared_values']+=predicted.size
        stats['max_abs_gap']=max(stats['max_abs_gap'],float(np.max(np.abs(predicted-scores[use]))))
    if stats['compared_rows']!=np.isfinite(stage.values[fields[0]]).sum():
        raise ValueError('Forecast coverage changed')
    return stats


def execute(layout,b,ek,inputs):
    ready=deep.panels(layout,b,ek)
    groups={}
    for n in plan.PRIMARY:
        d=deep.Extended(layout,b,ready,n)
        g=d.group(n)
        groups[n]={k:inspect(d,g,k,source) for k,source in inputs.items()}
        del d,g
        gc.collect()
        print('reproduced',n,sum(v['compared_rows'] for v in groups[n].values()),flush=True)
    return dict(scope='sector',groups=groups)


def run(layout,b,ek,scope,*,verify=False):
    return paired.run_evaluation(layout,design(layout,b,ek,scope),lambda v:execute(layout,b,ek,v),verify)
