"""Matched-support scoring of T2 technology V2 against immutable V1 out-of-fold forecasts."""
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import rankdata
from . import storage,t2_tech_vtwo as job,t2_tech_scoring as paired
from .layout import safe_child
from .t2_tech_vtwo import alg,fit,v1,src,forward

BASELINES=('v1_lag8','v1_base8','v1_34')
MAPPING=dict(v1_lag8='lag8_matched',v1_base8='base8',v1_34='enhanced34',v1_32='adapted32')
RETURN=(*BASELINES,'zero',*alg.LINEAR,*alg.DERIVED,*alg.TREES)
RANK=(*BASELINES,'rs20','local','pool','hier','rank_pool','rank_hier','rank_light')
PERIODS=('all','t3','recent','complete')
PRIMARY='calibrated'


def read(project,spec,reference,key):
    b=spec['inputs']
    origin=b['reference']
    prior,sha=v1.check(project,reference,origin)
    if sha!=b['reference_manifest']:
        raise ValueError('Changed V1 result')
    base=v1.scope(project,'results',origin)
    root=job.root(project,'results',key)
    hist=storage.read(safe_child(root,'history.json'))
    symbols=hist['symbols']
    routes=b['routes']
    if len(symbols)!=27 or {'fund_'+k for k in symbols}!={k for k in routes if k.startswith('fund_')}:
        raise ValueError('Incorrect V2 universe')
    anchor=np.array([s==routes['fund_'+s]['anchor'] for s in symbols])
    if int(anchor.sum())!=9:
        raise ValueError('Incorrect theme proxy universe')
    labels=pq.read_table(safe_child(base,'outcomes','labels.parquet'),use_threads=False)
    dates=labels['session'].to_pylist()
    days=np.asarray(dates)
    if dates!=sorted(set(dates)) or dates[-1]>=src.CUT:
        raise ValueError('Invalid development days')
    n,k=len(days),len(symbols)
    def vals(table,col):
        return np.asarray(table[col].to_numpy(),dtype=float)
    def mat():
        return np.full((n,k),np.nan)
    truth={h:np.column_stack([vals(labels,s+'_'+h) for s in symbols]) for h in fit.TARGETS}
    if any(np.isfinite(z[-job.f.MATURITY:]).any() for z in truth.values()):
        raise ValueError('Unmatured score requested')
    truth['win']=np.where(np.isfinite(truth['excess_xlk']),truth['excess_xlk']>0,np.nan)
    old={method+'_'+h:mat() for method in MAPPING for h in fit.TARGETS}
    old['rs20']=mat()
    clocks=['decision_at','execution_start','end_at','fold_start','mature_at']
    reference_clock={}
    for col,s in enumerate(symbols):
        v=pq.read_table(safe_child(base,'etf_'+s,fit.OOF),columns=['session','rs20',*clocks]+[
            method+'_'+h for method in MAPPING.values() for h in fit.TARGETS],use_threads=False)
        if v['session'].to_pylist()!=dates:
            raise ValueError('Reference date mismatch')
        for field in clocks:
            if col==0:
                reference_clock[field]=v[field].to_pylist()
            elif reference_clock[field]!=v[field].to_pylist():
                raise ValueError('V1 clocks differ')
        for name,method in MAPPING.items():
            for h in fit.TARGETS:
                old[name+'_'+h][:,col]=vals(v,method+'_'+h)
        old['rs20'][:,col]=vals(v,'rs20')
    saved=pq.read_table(safe_child(root,forward.FILES[0]),use_threads=False)
    sym={s:i for i,s in enumerate(symbols)}
    t=np.searchsorted(days,saved['session'].to_pylist())
    j=np.array([sym[s] for s in saved['target_etf'].to_pylist()])
    if (not np.array_equal(days[t],saved['session'].to_pylist()) or
        (np.diff(t*k+j)<=0).any() or not np.array_equal(saved['theme_anchor'].to_numpy(),anchor[j])):
        raise ValueError('Non-unique or misaligned ETF forecasts')
    for field in clocks:
        if saved[field].to_pylist()!=[reference_clock[field][i] for i in t]:
            raise ValueError('V2 and V1 forecast horizon mismatch: '+field)
    present=np.zeros((n,k),bool)
    present[t,j]=True
    for name in BASELINES:
        if not np.array_equal(np.isfinite(old[name+'_excess_xlk']),present):
            raise ValueError('Coverage differs from V1 '+name)
    forecasts={}
    for col in alg.columns():
        x=mat()
        x[t,j]=vals(saved,col)
        if col.endswith('_score'):
            reason=np.array(saved[col[:-6]+'_reason'].to_pylist())
            if not np.array_equal(np.isfinite(x[t,j]),reason==''):
                raise ValueError('Missing rank reason')
        elif not np.array_equal(np.isfinite(x),present):
            raise ValueError('Unequal eligible return supports')
        forecasts[col]=x
    record=storage.read(safe_child(root,'manifest.json'))['result']
    if (fit.checksum(*[v[t,j] for _,v in sorted(forecasts.items())])!=record['predictions_digest']
            or record['history_digest']!=storage.digest(hist['folds'])):
        raise ValueError('V2 predictions or history changed')
    forecasts.update(old)
    for h in fit.TARGETS:
        forecasts['zero_'+h]=np.where(present,0.,np.nan)
    return dict(days=days,symbols=symbols,routes=routes,anchor=anchor,present=present,
            y=truth,p=forecasts,hist=hist,shared=prior['shared_calendar'],result_root=str(root))


def periods(P,valid):
    days=P['days']
    return dict(all=valid.any(1),t3=(days>=P['shared'][0])&(days<=P['shared'][1]),
                recent=days>=job.f.plan.OUTER,complete=valid.all(1))


def mean(values,dates):
    return float(values[dates].mean()) if dates.any() else None


def summary(days,valid):
    return paired.limits(days,valid.sum(1))


def score_return(P,ids,head):
    days=P['days']
    y=P['y'][head][:,ids]
    valid=P['present'][:,ids]&np.isfinite(y)
    methods=[m for m in RETURN if m not in alg.TREES or head=='excess_xlk']
    predictions={m:P['p'][m+'_'+head][:,ids] for m in methods}
    dates=valid.any(1)
    years=np.asarray([d[:4] for d in days])
    selections=periods(P,valid)
    selections.update({v:(years==v) for v in sorted(set(years[dates]))})
    periods_out={k:dict(**summary(days,valid&test[:,None]),methods={}) for k,test in selections.items()}
    for m,pred in predictions.items():
        diff=(pred-y)*1e4
        mse=paired.avg_date(diff**2,valid)
        mae=paired.avg_date(abs(diff),valid)
        size=paired.avg_date((pred*1e4)**2,valid)
        for k,test in selections.items():
            when=test&dates
            if when.any():
                periods_out[k]['methods'][m]=dict(mae=mean(mae,when),mse=mean(mse,when),
                    rmse=mean(mse,when)**.5,rms_forecast=mean(size,when)**.5)
    pairs={}
    for ref,challenger in [*( (a,PRIMARY) for a in [*BASELINES,'zero','v1_32']),
                           ('local','hier'),('pool','hier'),('hier','adaptive'),('adaptive',PRIMARY)]:
        p=P['p'][ref+'_'+head][:,ids]
        pairs[ref+'_vs_'+challenger]=paired.compare(days,y,p,predictions[challenger],detail=True)
    return dict(periods=periods_out,pairs=pairs)


def win(P,ids):
    y=P['y']['win'][:,ids]
    ok=np.isfinite(y)&P['present'][:,ids]
    dates=ok.any(1)
    out={}
    for name in ('half','local','pool','hier','adaptive',PRIMARY):
        pred=np.full_like(y,.5) if name=='half' else P['p'][name+'_win'][:,ids]
        if np.any((pred[ok]<0)|(pred[ok]>1)):
            raise ValueError('Invalid win probabilities')
        out[name]=dict(brier=mean(paired.avg_date((pred-y)**2,ok),dates),
                       predicted=mean(paired.avg_date(pred,ok),dates),actual=mean(paired.avg_date(y,ok),dates))
    return out


def daily_rank(y,pred,common):
    """Tie-adjusted per-session Spearman and top minus bottom return, with equal shares of ties."""
    n=common.sum(1)
    def center(a):
        r=rankdata(np.where(common,a,np.nan),axis=1,nan_policy='omit',method='average')
        c=np.where(common,r-(n[:,None]+1)/2.,0.)
        return c,np.linalg.norm(c,axis=1)
    actual,an=center(y)
    scored,sn=center(pred)
    valid=(n>=3)&(an>0)&(sn>0)
    ic=np.full(len(n),np.nan)
    ic[valid]=(actual[valid]*scored[valid]).sum(1)/(an[valid]*sn[valid])
    top=common&(pred==np.max(np.where(common,pred,-np.inf),axis=1)[:,None])
    low=common&(pred==np.min(np.where(common,pred,np.inf),axis=1)[:,None])
    high=paired.avg_date(y,top)*1e4
    bottom=paired.avg_date(y,low)*1e4
    return dict(ic=ic,spread=high-bottom,high=high,low=bottom)


def score_rank(P,ids,anchors):
    methods=(*RANK,'rank_anchor') if anchors else RANK
    target='rank_anchor' if anchors else 'rank_hier'
    days=P['days']
    y=P['y']['excess_xlk'][:,ids]
    def pred(m):
        key=m if m=='rs20' else m+('_score' if m in alg.RANKS else '_excess_xlk')
        return P['p'][key][:,ids]
    base=np.isfinite(y)&P['present'][:,ids]
    common=base&np.logical_and.reduce([np.isfinite(pred(k)) for k in methods])
    vectors={k:daily_rank(y,pred(k),common) for k in methods}
    valid=np.logical_and.reduce([np.isfinite(u['ic']) for u in vectors.values()])
    if not valid.any():
        raise ValueError('No rank comparison dates')
    years=np.asarray([d[:4] for d in days])
    selections=periods(P,common)
    selections.update({s:years==s for s in sorted(set(years[valid]))})
    results={}
    for label,subset in selections.items():
        dates=valid&subset
        out=summary(days,common&dates[:,None])
        out['methods']={m:{k:mean(v,dates) for k,v in values.items()} for m,values in vectors.items()}
        results[label]=out
    def compare(a,b):
        delta={key:vectors[b][key]-vectors[a][key] for key in ('ic','spread')}
        return dict(a=a,b=b,dates=int(valid.sum()),
              **{k:dict(gain=mean(x,valid),ci=paired.interval(x,valid)) for k,x in delta.items()})
    pairs=[(k,target) for k in (*BASELINES,'rs20','rank_pool','hier','rank_light')]
    if anchors:
        pairs.append(('rank_hier',target))
    return dict(target=target,periods=results,all_eligible_dates=int((base.sum(1)>=3).sum()),
                paired_days=int(valid.sum()),excluded_from_pair=int((base.sum(1)>=3).sum()-valid.sum()),
                pairs={a+'_vs_'+b:compare(a,b) for a,b in pairs})


def individual(P):
    result=[]
    for j,s in enumerate(P['symbols']):
        valid=P['present'][:,j]&np.isfinite(P['y']['excess_xlk'][:,j])
        dates=P['days'][valid]
        if not len(dates):
            raise ValueError('Fund with no score: '+s)
        mapping=P['routes']['fund_'+s]
        row=dict(symbol=s,theme=mapping['theme'],anchor=mapping['anchor'],n=len(dates),
                 first=str(dates[0]),last=str(dates[-1]),**P['hist']['universe'][s])
        y=P['y']['excess_xlk'][valid,j]
        for m in RETURN:
            delta=(P['p'][m+'_excess_xlk'][valid,j]-y)*1e4
            row[m+'_mae']=float(np.abs(delta).mean())
            row[m+'_rmse']=float(np.sqrt(np.mean(delta**2)))
        for m in ('v1_lag8','v1_34','zero'):
            row['gain_vs_'+m]=row[m+'_mae']-row[PRIMARY+'_mae']
        for m in alg.RANKS:
            row['rank_scored_'+m]=int((valid&np.isfinite(P['p'][m+'_score'][:,j])).sum())
        result.append(row)
    return result


def calculate(P):
    from collections import Counter
    obs={}
    for label,ids in [('funds',np.ones(len(P['symbols']),bool)),('themes',P['anchor'])]:
        obs[label]=dict(excess=score_return(P,ids,'excess_xlk'),total=score_return(P,ids,'total'),
                        win=win(P,ids),ranking=score_rank(P,ids,label=='themes'))
    history=P['hist']['folds']
    choices={}
    for head in alg.HEADS:
        vals=[z['selection']['heads'][head] for z in history[:-1]]
        choices[head]=dict(branches=dict(Counter(v['model'] for v in vals)),folds=len(vals),
                           fully_shrunk=sum(v['slope']==0. for v in vals),
                           median_slope=float(np.median([v['slope'] for v in vals])),
                           terminal=history[-1]['selection']['heads'][head])
    obs.update(choices=choices,funds_individual=individual(P),clock=P['shared'],
               eligible=P['hist']['coverage'],age=P['hist']['market_age_counts'],
               terminal=history[-1]['training'],fold_count=len(history)-1,root=P['result_root'])
    return obs
