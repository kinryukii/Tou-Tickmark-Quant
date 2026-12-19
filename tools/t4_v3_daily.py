"""Publish dated pre-decision A2 and total-return views. Development sources and rows only."""
from collections import Counter
from pathlib import Path
from argparse import ArgumentParser
import gc
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tickmark import (t4_v3 as v,t4_v3_data as data,t4_wide as w,t4_wide_daily as previous,storage,study,
                     t3_sector_a2 as a2,t3_sector_inputs as indicators,t4_tech_etf_history as etf)
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tickmark.t4_sector import single_writer

PRODUCT='daily-state-open30-v3'
EXTRA=[i for i in range(32) if i not in (0,2,4,6,17)]
FUND=1150
LEVEL=[27,28,31]
CODE=['t3_sector_inputs','t3_sector_a2','t4_wide_daily','t3_long_inputs','t3_early_market','t4_tech_etf_history',
      't2_tech_inputs','t3_history','t4_v3_data']

def design(m):
    key,src=etf.link(FUND)
    if src['cutoff']!=w.END or set(src['routing'][k]['symbol'] for k in src['routing'])!=set(m.spans):
        raise ValueError('Unregistered ETF source')
    spec=v.register('DATA producer for V3 A2 public prior features',CODE,producer=storage.file_hash(__file__),
        product=PRODUCT,source=[w.EARLY,w.RECENT,key],features=a2.ORIGINAL,adapted=a2.NAMES,extra=EXTRA,
        allow='Eligible security-days of the release only. No outcomes. Last bar strictly preceding trading session.',
        warmup='up to 121 preceding trading sessions, only one continuous identity and pricing segment',
        basis='source close, total return and signed-drawdown adapted ratios. Mask unverified absolute levels. No backward bridging across a missing bar or segment.',
        strategy='ETF strategy and volume-source boundaries strictly applied. Venue-specific split actions effective by feature date.',
        delivery='shared development data only; no predictions, targets, account or formal-test access')
    return spec,src

def root(key):
    return safe_child(v.ROOT,PRODUCT,key)

def state(prices,volume,amount):
    """Original 32 formulas in original order. Input ends strictly before the decision."""
    p=prices
    now=p[:,-1]
    def avg(x,n):
        return x[:,-n:].mean(axis=1)
    with np.errstate(invalid='ignore',divide='ignore'):
        ret=p[:,1:]/p[:,:-1]-1
        out=[now/p[:,-n-1]-1 for n in (1,3,5,10,20,40,60,120)]
        ma={n:avg(p,n) for n in (10,20,50,120)}
        out.extend(now/x-1 for x in ma.values())
        out.extend(ma[a]/ma[b]-1 for a,b in [(10,20),(20,50),(50,120)])
        out.extend(ret[:,-n:].std(ddof=0,axis=1) for n in (5,10,20,60))
        out.extend(np.sqrt(avg(z**2,20)) for z in (np.minimum(ret,0.),np.maximum(ret,0.)))
        out.extend(now/p[:,-n:].max(axis=1)-1 for n in (20,60))
        out.extend(now/p[:,-n:].min(axis=1)-1 for n in (20,60))
        for n in (20,60):
            x=p[:,-n:]
            out.append((x/np.maximum.accumulate(x,axis=1)-1).min(axis=1))
        v5,v20,v60=[avg(volume,n) for n in (5,20,60)]
        out.extend((v20,v60,v5/v20,v20/v60,avg(amount,20)))
        values=np.column_stack(out)
        change=np.column_stack([avg(arr,n)/arr[:,-2*n:-n].mean(axis=1)-1 for arr,n in
                                ((volume,20),(volume,60),(amount,20))])
    values[~np.isfinite(values)]=np.nan
    change[~np.isfinite(change)]=np.nan
    return values,change

def derive(panel,days,allow,dates,*,fund=False):
    # [raw_close,TRI,volume,split,segment,basis]. Never extract the current bar.
    i=np.searchsorted(days,dates)
    matched=(i>0)&(i<len(days))&(days[np.minimum(i,len(days)-1)]==dates)
    j=i[:,None]-np.arange(121,0,-1)
    x=panel[np.maximum(j,0)]
    ready=(j>=0)&matched[:,None]&(x[:,:,4]==x[:,-1:,4])&np.isfinite(x[:,:,4])
    if fund:
        ready&=allow[np.maximum(j,0)]==allow[np.minimum(i,len(days)-1),None]
    x[~ready]=np.nan
    raw,tri,vol,splits,segment,basis=x.transpose(2,0,1)
    level=(basis[:,-1]==2) if not fund else (basis[:,-1]>0)
    # Scale earlier share volumes only by actions known by the end of this row's history.
    factor=np.ones_like(splits)
    factor[:,:-1]=np.cumprod(splits[:,1:][:,::-1],axis=1)[:,::-1]
    dollar=raw*vol
    a,_=state(raw,vol,dollar)
    b,c=state(tri,vol*factor,dollar)
    test=np.flatnonzero(np.isfinite(b).all(axis=1)&np.isfinite(c).all(axis=1))
    if len(test):
        k=test[-1]
        terms=indicators.indicators(tri[k],vol[k]*factor[k],dollar[k])
        if all(name in terms for name in a2.plan.ADAPTED):
            z=a2.aligned(np.array([[terms[name] for name in a2.plan.ADAPTED]]))[0]
            check=b[k].copy()
            check[LEVEL]=c[k]
            if not np.allclose(z,check,rtol=1e-8,atol=1e-10,equal_nan=True):
                raise ValueError('T3 adjusted A2 mismatch '+str(np.flatnonzero(~np.isclose(z,check))[:4]))
    for arr in (a,b):
        arr[np.ix_(~level,LEVEL)]=np.nan
    return a,b,c,basis[:,-1]

def fund_panel(m,src):
    x,(primary,_,info)=etf.feeds.preflight(w.LAYOUT,w.pipeline.CONFIG,src['snapshot'],src['t3']['members']['id'],w.EARLY)
    if storage.digest(x)!=storage.digest(src):
        raise ValueError('ETF binding drift')
    panel=etf.feeds._panel(w.LAYOUT,primary,x)
    etf.feeds._clocks(w.LAYOUT,primary,panel,info)
    days=np.array(panel['sessions'])
    check_clock(m,days,panel['decision_at'])
    for j,a in enumerate(panel['symbols']):
        if a not in m.spans:
            continue
        allow=np.full(len(days),-1)
        for k,(lo,hi) in enumerate(m.spans[a]):
            allow[(days>=lo)&(days<=hi)]=k
        basis=panel['volume_source'][:,j].astype('d')
        first=np.r_[True,basis[1:]!=basis[:-1]]|~np.isfinite(panel['returns'][:,j])
        seg=first.cumsum().astype('d')
        seg[(allow<0)|~np.isfinite(panel['adjusted_close'][:,j])]=np.nan
        yield a,days,np.column_stack([panel['raw_close'][:,j],panel['adjusted_close'][:,j],
                  panel['volume'][:,j],np.ones(len(days)),seg,basis]),allow

def check_clock(m,days,times):
    if days[-1]>=w.END or np.any(days[1:]<=days[:-1]) or len(days)!=len(times):
        raise ValueError('Invalid time order')
    for i,d in enumerate(days):
        if times[i][:10]!=d or times[i]>=w.END or (i and times[i-1]>=d):
            raise ValueError('Bad release time')
        if d in m.time and m.time[d] and i and days[i-1]!=m.days[m.time[d]-1]:
            raise ValueError('Calendar gap')

def stocks(m,old,b,e):
    if old:
        loaded,receipt=previous.early.load(w.LAYOUT,b,e)
    else:
        loaded,receipt=previous.li.market(w.LAYOUT,b)
    _,cutoff,sessions,_,prices=loaded
    if cutoff!=w.END:
        raise ValueError('Changed stock embargo')
    days=np.array(sorted(sessions))
    check_clock(m,days,[sessions[d][2] for d in days])
    if hasattr(prices,'legacy'):
        prices=prices.legacy
    if list(prices.days)!=list(days):
        raise ValueError('Daily rows changed')
    for a,q in prices.assets.items():
        if a in w.SECTORS or a in ('SPY','QQQ'):
            continue
        panel=q[:,[1,7,2,4,8,5]].copy()
        panel[:,3]=np.where(panel[:,5]==2,panel[:,3],1.)
        yield a,days,panel,None

def collect(m):
    pieces=[]
    for month in m.months:
        r=m.roster(month)
        pieces.append(np.rec.fromarrays([r['sample_id'],r['day'],r['asset'].astype('U16'),r['fund']],names='sample,day,asset,fund'))
    return np.concatenate(pieces).view(np.recarray)

def publish(tmp,m,key,spec,src,meter):
    _,b,e=w.historical()
    items=collect(m)
    dates=np.array(m.days)[items.day]
    cases=np.argsort(items.asset,kind='stable')
    positions={items.asset[x[0]]:x for x in np.split(cases,np.flatnonzero(items.asset[cases][1:]!=items.asset[cases][:-1])+1)}
    n=len(items)
    raw=np.full((n,32),np.nan)
    tri=raw.copy()
    changes=np.full((n,3),np.nan)
    basis=np.zeros(n)
    assigned=np.zeros(n,bool)
    for label,source,mask in [('fund',fund_panel(m,src),items.fund),
                      ('early',stocks(m,True,b,e),~items.fund&(dates<e['before'])),
                      ('recent',stocks(m,False,b,e),~items.fund&(dates>=e['before']))]:
        for a,days,panel,allow in source:
            if a not in positions:
                continue
            ix=positions[a]
            ix=ix[mask[ix]]
            if not len(ix):
                continue
            if assigned[ix].any():
                raise ValueError('Repeated daily state')
            raw[ix],tri[ix],changes[ix],basis[ix]=derive(panel,days,allow,dates[ix],fund=label=='fund')
            assigned[ix]=True
        gc.collect()
        w.emit('state_input',source=label,rows=int(mask.sum()),assigned=int(assigned[mask].sum()),resources=w.guard(meter))
    adapted=tri.copy()
    adapted[:,LEVEL]=changes
    month_code=np.array([d[:7] for d in m.days])[items.day]
    for month in m.months:
        ix=np.flatnonzero(month_code==month)
        def lists(z):
            return pa.FixedSizeListArray.from_arrays(pa.array(z[ix].ravel()),z.shape[1])
        columns=dict(sample_id=items.sample[ix],day=items.day[ix],basis=basis[ix],source=assigned[ix],
                     close32=lists(raw),total32=lists(tri),changes=lists(changes))
        pq.write_table(pa.table(columns),tmp/(month+'.parquet'),compression='zstd',compression_level=3)
    info={name:int(np.isfinite(x).all(axis=1).sum()) for name,x in
            [('raw',raw),('total',tri),('adapted',adapted),('new27',tri[:,EXTRA]),('adapted27',adapted[:,EXTRA])]}
    storage.write(tmp/'identity.json',spec)
    w.seal(tmp,key,scope='development',release=v.RELEASE,labels=False,forecast=False,assigned=int(assigned.sum()),
           missing_security=int((~assigned).sum()),missing_prior=int((~np.isfinite(basis)|(basis==0)).sum()),
           rows=n,columns=a2.ORIGINAL,adapted=a2.NAMES,extra=EXTRA,coverage=info)

def run():
    m=data.Market()
    spec,src=design(m)
    key=storage.digest(spec)
    target=w.LAYOUT.delivery_path(root(key))
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as t,single_writer(v.path('training','locks','state')):
        w.emit('daily_start',attempt=t.attempt,key=key,resources=w.guard(meter))
        made=storage.publish(target,lambda tmp:publish(tmp,m,key,spec,src,meter))
        proof=w.verify(target,key)
        t.result=dict(attempt=t.attempt,key=key,new_fits=0,bytes=storage.tree_bytes(target) if made else 0,
                      rows=proof['rows'],coverage=proof['coverage'],missing=proof['missing_security'],resources=w.guard(meter))
        pointer=v.path('training','state.json')
        link=dict(key=key,hash=storage.file_hash(target/'manifest.json'))
        if pointer.exists() and storage.read(pointer)!=link:
            raise ValueError('Do not replace a bound feature view')
        if not pointer.exists():
            storage.atomic_write(pointer,link)
        w.emit('daily_complete',**t.result)

if __name__=='__main__':
    run()
