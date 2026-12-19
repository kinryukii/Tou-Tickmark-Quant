"""Paired scoring and risk diagnostics for each archived T3 algorithm."""
from collections import defaultdict
from types import SimpleNamespace
import gc

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import (storage,t3_signal_study as parent,t3_signal_math as sm,t3_long_metrics as mt,
      t3_optimized_compare as fast,t3_long_secondary as secondary,t3_long_scores as scores,
      t3_long_read as read,t3_fold_projection as columns,t3_deep as deep,t3_long_bank as bank,
      t3_continuous_context as extra,t3_long_context as context,t3_long_rounds as rounds,t3_long_scales as scales,
      t3_sector_plan as plan,t3_long_runner as runner)
from .layout import safe_child

TARGETS=('excess_return','own_return','rank_score')
RULES=dict(targets=TARGETS,rank='paired identical tradable slate, sector AB34, leaf peer ridge, XLP RS20',
           measure='no outcome screen at ranking; five-session turnover on full calendar; each date equal',
           controls='own forecasts compare MAE with own_ridge; excess with selection control; no MAE for pure rank',
           directional='3-class Brier skill relative to own mature prior or designated medical prior',
           other='native units and comparators from archived diagnostic ledger, no conversion to investment returns',
           coverage='audit every previously published output and its missing state, duplicate controls labeled',
           mechanism='specialist-only ETF, exposure, vote and variance columns: direct rank IC when available; no refit',
           uncertainty='per cohort, branch and endpoint over all supported methods. Do not select across groups',
           study='exploratory follow-up for explanation, zero new fits and no choices')
DEPS=[*fast.CODES,fast.__file__,extra.__file__,context.__file__,context.tech.__file__,rounds.__file__,
      scales.__file__,rounds.tech.__file__,runner.__file__]


def validate(a,b):
    if (a is None)!=(b is None) or a is not None and not np.isclose(a,b,rtol=0,atol=1.e-8):
        raise ValueError('Published and replayed paired values differ '+str((a,b)))


def describe(d,x):
    y=np.asarray([k[:4] for k in d.days])
    ix=np.flatnonzero(np.isfinite(x))
    return dict(mean=mt.average(x),days=len(ix),first=d.days[ix[0]] if len(ix) else None,
                last=d.days[ix[-1]] if len(ix) else None,years={str(k):[int(np.sum(y[ix]==k)),mt.average(x[y==k])]
                                                             for k in sorted(set(y[ix]))})


def uncertainty(results,paths,endpoint):
    if not paths:
        return
    array=np.column_stack(list(paths.values()))
    for key,bounds in zip(paths,sm.intervals(array),strict=True):
        results[key][endpoint+'_interval']=bounds
        results[key][endpoint+'_family']=len(paths)


def rank(d,g,values,units,base,original,branches):
    mask=mt.eligible(d,g)
    n=len(d.days)
    available=int(mask.sum())
    total=int(np.count_nonzero(np.bincount(g.day[mask])>=2))
    groups=defaultdict(list)
    items={}
    paths={}
    errors={}
    for key,unit in units.items():
        if unit not in TARGETS:
            continue
        raw=mask&np.isfinite(values[key])
        common=raw&np.isfinite(values[base])
        res=items[key]=dict(unit=unit,branch=branches[key],reference=base,eligible=available,
                 scored=int(raw.sum()),paired_rows=int(common.sum()),possible=total,
                 own_or_relative='own' if unit=='own_return' else 'relative')
        if unit!='rank_score' and base!='rs20':
            target,reference=(g.own,'own_ridge') if unit=='own_return' else (g.y,base)
            if reference in values:
                r,a=mt.errors(d,g,values[key],values[reference],target,mask)
                res.update(mae_reference=reference,mae=r['candidate_mae'],ref_mae=r['reference_mae'],
                       mae_gain=r['gain'],mae_rows=r['rows'])
                if key!=reference:
                    errors[key]=a
                z=original.get('points',{}).get(key,{}).get('paired')
                if z:
                    validate(z['gain'],r['gain'])
        groups[np.packbits(common).tobytes()].append(key)
    for keys in groups.values():
        ix=np.flatnonzero(mask&np.isfinite(values[base])&np.isfinite(values[keys[0]]))
        days=g.day[ix]
        scoreset=np.column_stack([values[k][ix] for k in [base,*keys]])
        asset=g.asset[ix]
        own,y=g.own[ix],g.y[ix]
        perf=sm.payoffs(n,days,asset,own,y,scoreset)
        picks=sm.choices(n,days,asset,scoreset)
        entrants=int((picks[:,0]>=0).sum())
        for j,k in enumerate(keys):
            path=-perf['high'][:,j]
            if k!=base:
                paths[k]=path
            valid=np.isfinite(path)
            obs=np.isfinite(y)&valid[days]
            ic=sm.spearman(n,days[obs],scoreset[obs,j+1],y[obs])
            select=picks[valid,j+1]
            ref=picks[valid,0]
            info=items[k]
            info.update(describe(d,path),slots=entrants,changed=int(perf['flip'][valid,j].sum()),
                       gross=mt.average(-perf['gross'][:,j]),normal=mt.average(-perf['normal'][:,j]),
                       high=mt.average(path),ic=mt.average(ic),ic_days=int(np.isfinite(ic).sum()),
                       first_excess=mt.average(y[select]*10000),first_excess_days=int(np.isfinite(y[select]).sum()),
                       base_excess=mt.average(y[ref]*10000),base_excess_days=int(np.isfinite(y[ref]).sum()),
                       own=mt.average(own[select]*10000),paired_picks=int(valid.sum()),
                       coverage=entrants/total if total else None)
            v=original.get('selection',{}).get(k+'-'+base)
            if v:
                if v['days']!=info['days'] or v['different']!=info['changed']:
                    raise ValueError('Turnover or selection mismatch '+k)
                for label in ('gross','normal','high'):
                    validate(v[label],info[label])
                info['reconciled']=True
    uncertainty(items,paths,'high')
    uncertainty(items,errors,'mae_gain')
    return items


def direction(d,g,values,original):
    mask=mt.eligible(d,g)&np.isfinite(g.own)
    records={}
    paths={}
    for name,prior in original.get('probabilities',{}).items():
        if '-' in name:
            a,b=name.split('-',1)
        else:
            a,b=name,('medical_prior' if name in ('H01','H02') else 'prior')
        if a+'_pup' not in values or b+'_pup' not in values:
            raise ValueError('Missing probability series '+name)
        x,z=scores.matrix(values,a),scores.matrix(values,b)
        ix=np.flatnonzero(mask&np.isfinite(x).all(axis=1)&np.isfinite(z).all(axis=1))
        actual=np.eye(3)[scores.direction.classify(g.own[ix])]
        diff=((z[ix]-actual)**2).sum(1)-((np.clip(x[ix],0.,1.)-actual)**2).sum(1)
        path=mt.dates(g.day[ix],diff,len(d.days))
        report=describe(d,path)
        validate(report['mean'],prior.get('brier_gain'))
        if a!=b:
            paths[name]=path
        records[name]=dict(report,reference=b,rows=len(ix),candidate=a,brier=prior.get('brier'),
                 brier_gain=report['mean'],logloss=prior.get('logloss'),hit=prior.get('hit'),
                 calibration=prior.get('confidence',{}).get('ece'))
    uncertainty(records,paths,'brier_gain')
    return records


def field(d,g,key,values,ok):
    mask=mt.eligible(d,g)&ok&np.isfinite(values)&np.isfinite(g.y)
    t=g.day[mask]
    series=sm.spearman(len(d.days),t,values[mask],g.y[mask])
    return series,dict(field=key,rows=int(mask.sum()),raw_unique=int(len(np.unique(values[mask]))),
                        multi=int((np.bincount(t)>=2).sum()),**describe(d,series))


def mechanism(d,g,paths):
    """Direct within-date variation in inputs outside the standard sector panels."""
    data={}
    names={}
    def take(name,v,present=None):
        if name in names:
            raise ValueError('Shadowed mechanism column')
        arr=np.asarray(v,float)
        if present is None:
            present=np.ones(len(arr),bool)
        data[name],names[name]=field(d,g,name,arr,present)
    if g.name in context.tech.SECTORS:
        records=context.rows(g,d,paths['mechanisms'])
        for key in context.FIELDS:
            fields=(key,) if key!='next_exposure' else tuple('beta_'+k for k in context.tech.technology.ETFS)+tuple(
                 'beta_move_'+k for k in context.tech.technology.ETFS)
            for j,name in enumerate(fields):
                z=np.full(len(g.ids),np.nan)
                for i,r in records.items():
                    if key in r:
                        if len(fields)>1 and len(r[key])!=len(fields):
                            raise ValueError('Exposure width')
                        z[i]=r[key][j] if len(fields)>1 else r[key]
                take(name,z)
                take(name+'_present',np.isfinite(z).astype(float),g.ok['enhanced'])
        del records
    if g.name=='XLK':
        stub=SimpleNamespace(d=d,path=paths['scales'])
        rounds.Technology.attach(stub,g)
        for subset in ('soxx','compact',*rounds.tech.CORRELATION):
            columns_=rounds.NAMES[subset]
            x=np.full((len(g.ids),len(columns_)),np.nan)
            for i,r in g.raw.items():
                if subset in r['vectors']:
                    x[i]=r['vectors'][subset]
            for j,c in enumerate(columns_):
                if c in plan.ENHANCED:
                    continue
                key='Tech_'+subset+'_'+c
                present=x[:,columns_.index(c+'_present')]==1. if c+'_present' in columns_ else None
                take(key,x[:,j],present)
        del g.raw,g.history
    f=paths['vol']
    ids=pc.index_in(pa.array(g.ids),value_set=f['sample_id'])
    subset=pc.take(f['vol'],ids).to_pylist()
    for j,k in enumerate(scales.previous.VOL_NAMES):
        take('scale_'+k,[v[j] if v is not None else np.nan for v in subset])
    uncertainty(names,data,'ic')
    return names


def inventory(job):
    args=job.layout,job.b,job.early
    sector=job.scope=='sector'
    design=fast.design(*args,'methods') if sector else secondary.design(*args,'themes')
    key,spec,roots,inputs=design
    for v in inputs.values():
        parent.bind(job,v)
    rec=storage.read(safe_child(roots['results'],'receipt.json'))
    part='models-'+job.scope
    if storage.digest(rec)!=job.proof['protocol']['source'][part] or key!=rec['evaluation'] or (
            spec['fit_identity']!=rec['fit_identity'] or rec['classification']!='exploratory_development'):
        raise ValueError('Unregistered method inventory')
    payload=storage.read(safe_child(roots['results'],'evaluation.json'))
    if storage.digest(payload)!=rec['metrics']:
        raise ValueError('Changed method ledger')
    paths={}
    ref=None
    if sector:
        ready=fast.base.market.panels(*args)
        ref=fast.base.controls(inputs['control'])
        paths['mechanisms']=extra.verified(*args,'mechanisms')[0]
        paths['scales']=extra.verified(*args,'scales')[0]
        paths['vol']=pq.read_table(paths['scales'],columns=['sample_id','vol'],use_threads=False)
    else:
        ready=bank.Bank(job.layout,job.b)
    return ready,inputs,ref,payload['groups'],paths


def load(d,g,inputs,ref):
    sets={'models':({},{},{})}
    if ref is not None:
        raw=read.aligned(d,g,ref)
        sets['models']=(raw,dict.fromkeys(raw,'excess_return'),dict.fromkeys(raw,'controls'))
    else:
        sets['full']=({},{},{})
    for tag,item in inputs.items():
        if tag=='control' or g.name not in item[2]['groups']:
            continue
        r=columns.load(d,g,item,weights=False)
        branch='full' if tag.startswith('leaf34') else 'models'
        v,u,b=sets[branch]
        if v.keys()&r.units.keys():
            raise ValueError('Conflicting score name '+tag)
        v.update(r.values)
        u.update(r.units)
        b.update(dict.fromkeys(r.units,tag))
        del r
    if 'full' in sets:
        raw,units,names=sets['models']
        v,u,b=sets['full']
        for k in ('AB8','AB34','peer'):
            v[k],u[k],b[k]=raw[k],units[k],names[k]
    return sets


def evaluate(d,g,inputs,ref,original,paths):
    sets=load(d,g,inputs,ref)
    if g.name==plan.SHORT:
        v,u,b=sets['models']
        v['rs20'],u['rs20'],b['rs20']=g.rs,'rank_score','comparison'
        return dict(anchor=g.name,mechanisms={},models=dict(selection=rank(d,g,v,u,'rs20',{},b),
                    probabilities={},units=u,branches=b))
    result=dict(anchor=g.target,mechanisms=mechanism(d,g,paths) if g.kind=='sector' else {})
    base=original['control']
    for branch,(v,u,b) in sets.items():
        source=original[branch]
        if sorted(u)!=sorted(source['coverage']):
            raise ValueError('Some algorithm outputs lost')
        for k,unit in u.items():
            old=source['coverage'][k]
            if old['unit']!=unit or old['scored']!=int((mt.eligible(d,g)&np.isfinite(v[k])).sum()):
                raise ValueError('Different method coverage '+k)
        result[branch]=dict(selection=rank(d,g,v,u,base,source,b),probabilities=direction(d,g,v,source),
                            units=u,branches=b)
    return result


def run(job,names):
    ready,inputs,ref,groups,paths=inventory(job)
    for name in names:
        d=deep.Extended(job.layout,job.b,ready,name) if job.scope=='sector' else ready
        g=d.group(name)
        value=evaluate(d,g,inputs,ref,groups.get(name),paths)
        del d,g
        gc.collect()
        yield name,value
