"""Version-bound validation and iteration sensitivity for previously observed 34-column leaf warnings."""
import gc
import hashlib
import json
import pickle
import zlib
import numpy as np

from . import (t3_long_metrics as mt,t3_long_members as members,t3_long_bank as bank,
               t3_theme_recovery as restore,t3_long_iteration_metrics as effects,
               t3_long_numerics as num,t3_long_compare as paired,t3_long_read as read)
from .layout import safe_child

NAME='leaf34-numeric-check'
RULE=dict(effects.RULE,uncertainty='fixed high-cost endpoint separately over nine topics and 27 funds',
   equality='reproduce original forecast masks and values. Check final parameters against retained full fit',
   threshold=num.RULE['tolerance'],role='diagnose existing optimization warnings only. No selection or replacement')


def design(layout,b,ek,scope):
    if scope!='themes':
        raise ValueError('Only registered technology groups')
    sub=restore.Extended(layout,b)
    raw=restore.Replay(layout,b)
    inputs=dict(full=raw.original,replica=sub.inputs['mlp'],more=restore.source(layout,b,sub))
    names=sorted(members.verified(layout,b)[1]['mapping'])
    if any(sorted(r[2]['groups'])!=names for r in inputs.values()):
        raise ValueError('Unpaired replica groups')
    return paired.identity(layout,scope,NAME,RULE,inputs,names,
            [__file__,restore.__file__,effects.__file__,num.__file__,paired.__file__,read.__file__,
             effects.scores.__file__,*mt.DEPS])


def terminal(source,name,ref):
    key,roots,_=source
    folder=safe_child(roots['training'],name,'terminal')
    raw=safe_child(folder,'receipt.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ref['receipt']:
        raise ValueError('Unknown terminal weights')
    record=json.loads(raw)
    if record['group']!=name or record['fit']!=key or record['tag']!='terminal' or not record['terminal']:
        raise ValueError('Wrong terminal model')
    if not record['model']:
        if record['fits']:
            raise ValueError('Terminal model missing')
        return {}
    data=safe_child(folder,'weights.z').read_bytes()
    if hashlib.sha256(data).hexdigest()!=record['model']:
        raise ValueError('Unverified model payload')
    return pickle.loads(zlib.decompress(data))


def equality(a,b):
    if (a.shape!=b.shape or np.isinf(a).any() or np.isinf(b).any() or
        not np.array_equal(np.isfinite(a),np.isfinite(b))):
        raise ValueError('Changed coverage or nonfinite weights')
    mask=np.isfinite(a)
    gap=float(np.max(np.abs(a[mask]-b[mask]),initial=0.))
    if gap>RULE['threshold']:
        raise ValueError('Different output or parameters')
    return gap


def same_terminal(a,b):
    def vectors(pair):
        sc,model=pair
        num.check_scale(sc)
        common=(sc.mean_,sc.scale_,sc.var_,np.atleast_1d(model.n_iter_))
        return common+((*model.coefs_,*model.intercepts_) if hasattr(model,'coefs_') else
                        (model.classes_,model.coef_,model.intercept_))
    if (a is None)!=(b is None):
        raise ValueError('Changed final support')
    if a is None:
        return None
    x,y=vectors(a),vectors(b)
    if not all(np.isfinite(v).all() for v in (*x,*y)):
        raise ValueError('Invalid final weights')
    return max(equality(v,w) for v,w in zip(x,y,strict=True))


def check_group(d,g,inputs):
    reference=effects.read_stage(d,g,inputs['full'],list(restore.FIELDS))
    patched={k:inputs['replica'] for k in num.FIELDS}
    log,old,new=effects.recode(d,g,dict(patched,more=inputs['more']))
    initial=terminal(inputs['full'],g.name,reference.receipt['folds'][-1])
    fit,roots,summary=inputs['replica']
    manifest=read.checked_group(roots,fit,g.name,expected=summary['groups'][g.name]['manifest'])
    replica=terminal(inputs['replica'],g.name,manifest['folds'][-1])
    stats={}
    for label,keys in num.FIELDS.items():
        v=num.inspect(d,g,label,inputs['replica'])
        v['replication_gap']=max(equality(reference.values[k],old[k]) for k in keys)
        component='ranking' if label=='mlp' else 'structure'
        v['terminal_gap']=same_terminal(initial.get(component,{}).get(label),replica.get(label))
        if (v['compared_values']!=sum(reference.counts[k] for k in keys) or
            v['scalers']!=log[label]['original'] or v['at_limit']!=log[label]['triggered']):
            raise ValueError('Unreconciled predictions or trigger count')
        stats[label]=v
    result,path=effects.measure(d,g,log,old,new)
    return dict(result,verification=stats),path


def execute(layout,b,inputs):
    d=bank.Bank(layout,b)
    groups,paths={},{}
    for name in sorted(d.groups['mapping']):
        g=restore.wide.enriched(d.group(name))
        groups[name],paths[name]=check_group(d,g,inputs)
        del g
        gc.collect()
        print('reproduced leaf',name,sum(v['compared_values'] for v in groups[name]['verification'].values()),flush=True)
    for fund in (False,True):
        family={k:v for k,v in paths.items() if k.startswith('fund_')==fund}
        bounds=mt.bounds(family)
        for k in family:
            groups[k]['top'].update(lower=mt.lower(bounds,k),family_size=len(family))
    return dict(scope='themes',groups=groups)


def run(layout,b,ek,scope,*,verify=False):
    return paired.run_evaluation(layout,design(layout,b,ek,scope),lambda v:execute(layout,b,v),verify)
