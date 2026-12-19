"""Recoverable expanding-origin folds, nested selection and leakage-safe calibration."""
from collections import Counter
from time import perf_counter
import numpy as np
import pyarrow as pa
from . import storage,t2_tech_learners as alg
from .layout import safe_child
from .t2_tech_aligned import f,fit,resource_check

BURN=120
PLAN=dict(min_inner_dates=BURN,arms=alg.CANDIDATES,default=alg.CANDIDATES[0],
          selection='per head minimum equal-date historical OOF squared error, order breaks ties',
          calibration='mature past adaptive OOF through-origin slope in [0,1], win centered at 0.5, initial 1',
          min_age=f.MATURITY+1,train_only_before_fold=True)
FILES=['forecast.parquet','history.json']


def past_average(values,mask):
    counts=mask.sum(1)
    return np.where(mask,values,0).sum(1)/np.maximum(1,counts)


def select(P,forecasts,s):
    """At t=s, use only observations whose sixth decision clock is strictly earlier."""
    stop=max(0,s-f.MATURITY)
    visible=P['eligible'][:stop]&P['valid'][:stop]
    dates=visible.any(1)
    count=int(dates.sum())
    latest=P['days'][np.flatnonzero(dates)[-1]+f.MATURITY] if count else None
    if latest and s<len(P['days']) and latest>=P['days'][s]:
        raise ValueError('Immature calibration')
    def mean(z):
        return float(past_average(z,visible)[dates].mean())
    result=dict(inner_dates=count,last_mature_date=latest,heads={})
    for j,head in enumerate(alg.HEADS):
        chosen=alg.CANDIDATES[0]
        slope=1.
        loss={}
        origin=.5 if head=='win' else 0.
        if count>=BURN:
            realized=(P['y'][:stop,:,j] if head!='win' else (P['y'][:stop,:,1]>0).astype(float))
            for name in alg.CANDIDATES:
                p=forecasts[name+'_'+head][:stop]
                if not np.isfinite(p[visible]).all():
                    raise ValueError('Missing prior fold prediction')
                loss[name]=mean((p-realized)**2)
            chosen=min(loss,key=loss.get)
            prior=forecasts['adaptive_'+head][:stop]-origin
            if not np.isfinite(prior[visible]).all():
                raise ValueError('Missing previous prequential prediction')
            denominator=mean(prior**2)
            slope=float(np.clip(mean(prior*(realized-origin))/denominator,0.,1.)) if denominator>1e-20 else 0.
        result['heads'][head]=dict(model=chosen,slope=slope,center=origin,inner_loss=loss)
    return result


def extend(result,plan):
    for head,state in plan['heads'].items():
        initial=result[state['model']+'_'+head]
        result['adaptive_'+head]=initial
        center=state['center']
        result['calibrated_'+head]=center+state['slope']*(initial-center)


def reload_unit(P,s,groups,identity,folder,lib,verify=False):
    """Publish complete fitted folds. Reuse existing immutable weights without fitting."""
    info=alg.summary(P,s,groups)
    hold={}
    def build(dest):
        linear,trees=alg.train(P,s,groups,lib,dest)
        live=alg.forecast(P,s,(linear,trees))
        hold.update(live)
        return dict(fold=info,models=sorted([*linear,*trees]))
    if verify and not folder.is_dir():
        raise ValueError('Missing saved fold')
    record,size=fit.publish(folder,identity,alg.MODEL_FILES,build)
    names=record['result']['models']
    if record['result']['fold']!=info:
        raise ValueError('Training support mismatch')
    restored=alg.restore(folder,names,lib)
    scored=alg.forecast(P,s,restored)
    if hold:
        if set(scored)!=set(hold):
            raise ValueError('Reload methods mismatch')
        for k,v in hold.items():
            np.testing.assert_allclose(v,scored[k],atol=2e-12,rtol=2e-12,equal_nan=True)
    stamp=dict(**info,methods=names,hash=storage.digest(record),new_bytes=size)
    return scored,stamp


def origins(P):
    return [s for s in P['starts'] if P['eligible'][s:s+f.plan.BLOCK].any()]+[len(P['days'])]


def run(P,run,model_root,lib,meter,*,verify=False,progress=False):
    steps=origins(P)
    outputs={name:np.full(P['eligible'].shape,np.nan) for name in alg.columns()}
    history=[]
    delta=Counter(training=0,fits=0)
    start=perf_counter()
    for i,s in enumerate(steps,1):
        folder=safe_child(model_root,f'b{s:05d}')
        groups=alg.batches(P,s)
        policy=select(P,outputs,s)
        identity=dict(run=run,origin=s)
        forecast,record=reload_unit(P,s,groups,identity,folder,lib,verify)
        new=record.pop('new_bytes')
        delta['training']+=new
        if new:
            delta['fits']+=len(record['methods'])
        if s<len(P['days']):
            extend(forecast,policy)
            for k,v in forecast.items():
                outputs[k][s:s+f.plan.BLOCK]=v
        if delta['training']>1024**3:
            raise RuntimeError('T2 V2 weight budget exceeded')
        history.append(dict(**record,selection=policy))
        if i%20==0 or i==1 or i==len(steps):
            stats=resource_check(meter)
            if progress:
                import sys
                print('T2-V2',i,'/',len(steps),'origin',s,'new model sets',delta['fits'],
                       'peak MiB',stats['job_peak_commit_bytes']//2**20,
                       'seconds',round(perf_counter()-start),file=sys.stderr,flush=True)
    return outputs,history,delta


def audit(P,forecasts):
    summary={}
    for method in alg.LINEAR+alg.DERIVED+alg.TREES+alg.RANKS:
        ref=alg.mask_key(method)
        eligible=P[ref]
        for head in alg.cases(method):
            arr=forecasts[method+'_'+head]
            valid=np.isfinite(arr)
            if (valid&~eligible).any() or (method not in alg.RANKS and not np.array_equal(eligible,valid)):
                raise ValueError('Support changed for '+method)
            if head=='win' and ((arr[valid]<0)|(arr[valid]>1)).any():
                raise ValueError('Bad probabilities')
            if method in alg.RANKS and (valid.any(1)&(eligible!=valid).any(1)).any():
                raise ValueError('Incomplete rank on a forecast date')
        summary[method]=dict(predictions=int(valid.sum()),dates=int(valid.any(1).sum()),
            potential=int(eligible.sum()),missing=int((eligible&~valid).sum()),
            by_symbol={s:int(valid[:,j].sum()) for j,s in enumerate(P['symbols'])})
    return summary


def write(dest,P,forecasts,history):
    """One physical forecast row per eligible ETF and session. No future outcomes."""
    t,j=np.nonzero(P['eligible'])
    stamps=fit.stamps(P['panel'],'T2V2','',P['starts'])
    cols={k:np.asarray(v,dtype=object)[t].tolist() for k,v in stamps.items()
          if k not in ('unit','sample_id','target_etf')}
    cols.update(sample_id=[P['symbols'][b]+'@'+P['days'][a] for a,b in zip(t,j,strict=True)],
                target_etf=np.asarray(P['symbols'])[j].tolist(),
                theme=np.asarray(P['theme_names'])[P['theme'][j]].tolist(),
                theme_anchor=P['anchor'][j],market_age=P['used'][t],
                unit=['USD_simple_return, win_probability, relative_rank_score']*len(t))
    for name,v in forecasts.items():
        cols[name]=pa.array(v[t,j],from_pandas=True)
    for name in alg.RANKS:
        v=forecasts[name+'_score']
        reason=np.where(np.isfinite(v[t,j]),'','insufficient_prior_rank_history').astype('U40')
        reason[~P[alg.mask_key(name)][t,j]]='fewer_than_three_eligible'
        if name=='rank_anchor':
            reason[~P['anchor'][j]]='not_a_theme_anchor'
        cols[name+'_reason']=reason.tolist()
    fit.table(dest/FILES[0],cols)
    summary=audit(P,forecasts)
    observed={str(i):int((P['used'][t]==i).sum()) for i in (-1,0,1)}
    report=dict(symbols=list(P['symbols']),themes=P['theme_names'],coverage=summary,
                folds=history,market_age_counts=observed,universe={
                s:dict(calendar=len(P['days']),feature_dates=int(P['ok'][:,k].sum()),
                       unavailable=int((~P['ok'][:,k]).sum()),warmup=int((P['ok'][:,k]&~P['eligible'][:,k]).sum()),
                       predictions=int(P['eligible'][:,k].sum())) for k,s in enumerate(P['symbols'])})
    storage.write(dest/FILES[1],report)
    return dict(rows=len(t),dates=int(P['eligible'].any(1).sum()),coverage_digest=storage.digest(summary),
                history_digest=storage.digest(history),
                predictions_digest=fit.checksum(*[v[t,j] for _,v in sorted(forecasts.items())]))
