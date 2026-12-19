"""Earlier stock volatility and compact T2 inputs for the two legacy replay rounds."""
from collections import Counter
import hashlib
import gc

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import (storage,study,t3_deep as deep,t3_early_market as early,t3_long_inputs as li,
               t3_long_context as context,t3_tech_refit as tech,t3_sector_plan as plan,
               t3_downside_inputs as previous,t3_peer_groups as policy,t2_etf_models as relations,t2_dcc as dcc)
from .layout import safe_child
from .resources import JobMeter

NAME='prior-scales'
RAW=('relative_strength_10','relative_strength_20','signal_direction','signal_age_sessions','signal_realized_change',
     'signal_realized_relative_change','prior_peer_excess_mean','prior_peer_excess_positive_share')
TECH=tuple(k for s in tech.ETFS for k in tech.ETF_COLUMNS[s][:2])
COMPACT=(*plan.BASE,*plan.paths._columns(RAW[:5]+RAW[6:]),*plan.paths._columns(TECH))
CORRELATED=(*plan.BASE,*plan.paths._columns(RAW[1:4]+RAW[6:7]),*plan.paths._columns(TECH),*tech.CORR_NAMES)
RULE=dict(target='T3',design=NAME,cutoff_exclusive=li.END,reference=tech.PLAN,scale=previous.VOL_NAMES,
        volatility='observed contiguous total-return sessions only, SD20 and EWMA20, fallback SD20 for SD60',
        state='T2 source-only reconstruction on the T3 clock, all ten historical ETFs, lagged one session. Old T2 forecast manifest unavailable',
        covariance=dict(lookback=60,stage=2,dcc=dcc.TECH_DESIGN,fit='current rolling history ends t-1. Only the as-of sink is consumed'),
        correlation='only when the original rolling, Ledoit-Wolf and DCC trio share a clock',
        r1=tech.R1_NAMES,r2=COMPACT,correlation_comparison=CORRELATED,
        budget='The 60/66-column legacy expansions are reduced to 34 before fitting. No ex-post search for alternates.')
SCHEMA=pa.schema([('sample_id',pa.string()),('decision_at',pa.string()),
        ('vol',pa.list_(pa.float64())),('soxx',pa.list_(pa.float64())),('extra',pa.list_(pa.float64())),
        ('corr',pa.list_(pa.float64())),('norm',pa.float64())])


def design(layout,b,ek):
    spec,dirs,meta=context.design(layout,b,ek)
    e=context.market.etf
    inputs=e._source_plan(layout.data,li.END,('SPY','XLK'),returns_only=True)
    sessions={p.relative_to(layout.data).as_posix():e._stat(p) for p in e.t1_history._cal_files(layout.data,li.END)}
    src=e._tech_plan(layout.data,li.END,inputs,sessions)['files']
    if not len(COMPACT)==len(CORRELATED)==34 or len(src)!=dcc.TECH_BASKET_SIZE or not set(tech.ETFS)<=set(src):
        raise ValueError('Unregistered feature budget or T2 lineage')
    return dict(protocol=RULE,source=spec,state=src,code=[storage.file_hash(v) for v in
                    (__file__,context.__file__,tech.__file__,previous.__file__,policy.__file__,relations.__file__,dcc.__file__)]),dirs,meta


def directory(layout,spec):
    return li.path(layout,'training',NAME,storage.digest(spec))


def verified(layout,spec):
    f=directory(layout,spec)
    m=storage.read(safe_child(f,'manifest.json'))
    p=safe_child(f,'scales.parquet')
    if (m['id']!=storage.digest(spec) or m['sha256']!=storage.file_hash(p)
        or pq.ParquetFile(p).metadata.num_rows!=m['rows']):
        raise ValueError('Prior scales version mismatch')
    return p,m


def signals(calendar,values,names):
    for i,d in enumerate(sorted(calendar)):
        relation,_=relations._relationship(values[:i],i,names,0,60,20,2,None)
        yield dict(session=d,decision_at=calendar[d],relationship=relation)


def reconstruct(layout,calendar,spec):
    names=('XLK',*sorted(spec['state']))
    days=sorted(calendar)
    r=np.full((len(days),len(names)),np.nan)
    path,digest=spec['source']['residual']['sector_quotes']['XLK']
    h=hashlib.sha256()
    close={}
    for batch in early.history._parquet(safe_child(layout.data,path),'session',['session','adj_open','adj_close'],li.END):
        h.update(batch.serialize())
        for item in batch.to_pylist():
            close[str(item['session'])[:10]]=item['adj_close']
    if h.hexdigest()!=digest:
        raise ValueError('Unverified historical XLK benchmark')
    r[:,0]=context.market.etf.close_returns(np.asarray([close.get(d,np.nan) for d in days],float))
    for j,name in enumerate(names[1:],1):
        data=dict(context.market.etf._tech_rows(layout.data,spec['state'][name],{}))
        for i in range(1,len(days)):
            x=policy.fund_gain(data,days,i-1,i)
            if x is not None:
                r[i,j]=x
    states={}
    for i,day in enumerate(days):
        record={}
        for s in tech.ETFS:
            fields=[]
            for n in (10,20):
                a=r[i-n:i,[0,names.index(s)]] if i>=n else None
                if a is not None and np.isfinite(a).all():
                    bench,fund=np.prod(1.+a,axis=0)
                    fields.append(float(fund-bench))
                else:
                    fields.append(None)
            record[s]=fields
        states[day]=record
    frozen={}
    def take(row):
        if not set(tech.ETFS)<=set(row['symbols']):
            return
        d=row['session']
        if d in frozen or row['decision_at']!=calendar[d] or d>=li.END:
            raise ValueError('Invalid T2 historical linkage')
        v=[tech._average_correlation(row['symbols'],row['packed_correlation'][method]) for method in dcc.TECH_METHODS]
        frozen[d]=(tech._utc(calendar[d]),dict(zip(tech.CORRELATION,v,strict=True)))
    # The common T2 implementation isolates lagged forecasts from its retrospective evaluation sink.
    # Only its at-origin output enters T3. No future-window scores are stored or used.
    panel=dict(sessions=days,symbols=names,returns=r,reference='XLK',decision_at=[calendar[d] for d in days])
    dcc.evaluate(panel,signals(calendar,r,names),cutoff=li.END,forecast_sink=take,tech_comparison=True)
    return states,frozen


def extra(row,states,corr):
    day=row['decision_at'][:10]
    clock=tech._utc(row['decision_at'])
    state=states.get(day,{})
    strength=row['enhanced'][plan.ENHANCED.index('relative_strength_20')] if (
             row['enhanced'][plan.ENHANCED.index('relative_strength_20_present')]) else None
    vs=[v for s in tech.ETFS for v in state.get(s,(None,None))]
    values=tech._supplement(vs[:2],strength)
    t,points=corr.get(day,(clock,{}))
    vector=None
    if t<=clock and set(points)==set(tech.CORRELATION):
        vector=[points[s] for s in tech.CORRELATION]
    return plan.paths._additions(values),plan.paths._additions(vs),vector


def build(tmp,layout,b,ek,spec,dirs,meta):
    parent=spec['source']
    c=meta['calendar']
    if max(c)>=li.END:
        raise ValueError('Invalid calibration calendar')
    states,correlations=reconstruct(layout,c,spec)
    p=tmp/'scales.parquet'
    count=Counter()
    with pq.ParquetWriter(p,SCHEMA,compression='zstd') as output:
        for j,folder in enumerate(dirs):
            loaded,_=early.load(layout,b,early.bind(layout,b,ek)) if not j else li.market(layout,b)
            prices=context.FeaturePrices(loaded[-1],layout,parent)
            tech_context=tech.Context(prices,{},{},{})
            for part in pq.ParquetFile(folder/'panel.parquet').iter_batches(
                       columns=['sample_id','decision_at','asset','benchmark','enhanced','feature_at'],batch_size=2048):
                result=[]
                for r in part.to_pylist():
                    if r['enhanced'] is None or r['benchmark'] not in plan.PRIMARY:
                        continue
                    clock=r['decision_at']
                    day=clock[:10]
                    if not r['feature_at']<=clock<li.END or prices.sessions[day][2]!=clock:
                        raise ValueError('Invalid observation clock')
                    try:
                        vol,fallback=previous.estimate_volatility(prices,r['asset'],prices.days,prices.index[day],clock)
                    except LookupError:
                        count['incomplete']+=1
                        vol=None
                    else:
                        if min(vol)<0 or not np.all(np.isfinite(vol)):
                            raise ValueError('Invalid adjacent volatility')
                        count['sd60_fallback']+=int(fallback)
                        count['valid']+=1
                    a,x,rel,norm=None,None,None,None
                    if r['benchmark']=='XLK':
                        a,x,rel=extra(r,states,correlations)
                        vals=dict(zip(plan.ENHANCED,r['enhanced'],strict=True))
                        if vals['signal_age_sessions_present'] and vals['signal_realized_change_present']:
                            age=vals['signal_age_sessions']
                            i=prices.index[day]
                            if float(age).is_integer() and 0<=age<=i:
                                r.update(signal_at=prices.sessions[prices.days[i-int(age)]][2],
                                        signal_age_sessions=age,signal_realized_change=vals['signal_realized_change'])
                                norm=tech._normalize_signal(r,tech_context)
                                count['normalized']+=int(norm is not None)
                        count['technology']+=1
                        count['soxx']+=int(any(a[4:6]))
                        count['correlation']+=int(rel is not None)
                    result.append(dict(sample_id=r['sample_id'],decision_at=clock,vol=vol,soxx=a,extra=x,corr=rel,norm=norm))
                if result:
                    output.write_table(pa.Table.from_pylist(result,schema=SCHEMA))
                count['rows']+=len(result)
            del loaded,prices,tech_context
            gc.collect()
            print('scales',j,dict(count),flush=True)
    storage.write(tmp/'manifest.json',dict(id=storage.digest(spec),sha256=storage.file_hash(p),
                                            rows=count['rows'],counts=count))


def run(layout,b,ek,*,verify=False):
    spec,dirs,meta=design(layout,b,ek)
    dest=directory(layout,spec)
    meter=JobMeter()
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        new=not verify and storage.publish(dest,lambda f:build(f,layout,b,ek,spec,dirs,meta))
        _,m=verified(layout,spec)
        trial.result=dict(id=m['id'],sha256=m['sha256'],new_fits=0,
             counts=m['counts'],new_bytes=storage.tree_bytes(dest) if new else 0,resources=meter.snapshot())
        print('scales recorded',m['counts'],trial.result['new_bytes'],flush=True)
        return trial.result
