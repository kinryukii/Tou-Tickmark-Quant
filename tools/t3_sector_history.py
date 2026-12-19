"""Bounded raw ETF supplements for the seven active T3 industry studies. No formal reader."""
from datetime import date, datetime, timezone
import math

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import (storage, study, t3_history as h, t3_long_inputs as li,
                      t3_sector_plan as plan, t3_sector_supply as prior)
from tickmark.layout import safe_child
from tools import t3_fund_december as vendor, t8_tiingo_quota as quota

NAME='historical-daily-continuity-v1'
START='2013-01-02'
LAST='2025-12-31'
RAW='date open close volume divCash splitFactor'.split()
FIELDS='session open close volume div_cash split_factor'.split()
IDENTITY_PINS = {
    'XLK': '0740a0e582791f9691e0bf757d2776761e7aabe2eb906dd65f8f1d66023a2c9d',
    'XLV': 'bbd9d0ed4f1474f6da32a0815c6ed305152b4256d7fa75393febd057093c2ec4',
}
EXISTING={'XLV':('xlv-2020-12-03-to-2025-12-31-v1',),
          'XLK':('year=2020/xlk-2020-12-03-to-2020-12-31-v1',*prior.PACKAGES)}
POLICY=dict(target='T3',design=li.NAME+'-'+NAME,cutoff_exclusive=li.END,domains=plan.ACTIVE,
    purpose='restore continuous historical sector inputs and labels, no formal or account admission',
    calendar='exact frozen sessions, cash and split reconciliation before use, no forward filling',
    price='as traded, one source, same-session open/close ratio vs frozen within 2bp, completed bars only',
    scope='same frozen sector ETF symbols as the active industry proxies, no additional stocks or funds',
    quota=quota.SHARED_POLICY)


def request(root,s):
    if s not in plan.ACTIVE or li.END!='2026-01-01':
        raise ValueError('Unsupported sector or development window')
    v,m=h._manifest(root,li.END)
    if m['cutoff']!=li.END:
        raise ValueError('Earlier frozen cutoff')
    first='2018-06-19' if s=='XLC' else START
    last='2020-12-02' if s in EXISTING else LAST
    return dict(ticker=s,provider='Tiingo historical EOD',scope='development_only_source_archive',
        endpoint='https://api.tiingo.com/tiingo/daily/'+s+'/prices',frozen=v,reference=m['etf'][s],
        params=dict(startDate=first,endDate=last,resampleFreq='daily',columns=','.join(RAW),format='json'))


def folder(root,spec):
    return safe_child(root,'T3','sector-etf-daily',NAME,storage.digest(spec))


def normalize(spec,rows):
    p=spec['params']
    if not START<=p['startDate']<=p['endDate']<=LAST<li.END or not rows:
        raise ValueError('Empty or unbounded raw delivery')
    result=[]
    prev=''
    for row in rows:
        if set(RAW)-set(row):
            raise ValueError('Incomplete raw ETF payload')
        day=row['date'][:10]
        if (date.fromisoformat(day).isoformat()!=day or not p['startDate']<=day<=p['endDate']
                or day<=prev):
            raise ValueError('Out of bounds or unordered historical session')
        if any(isinstance(row[k],bool) or not isinstance(row[k],(float,int)) for k in RAW[1:]):
            raise ValueError('Non-numeric ETF input')
        values=[float(row[k]) for k in RAW[1:]]
        op,cl,vol,cash,ratio=values
        if (not all(map(math.isfinite,values)) or min(op,cl,ratio,vol)<=0 or cash<0):
            raise ValueError('Invalid daily market values')
        result.append(dict(zip(FIELDS,[day,*values],strict=True)))
        prev=day
    return result


def capture(tmp,layout,spec):
    if spec!=request(layout.data,spec['ticker']):
        raise ValueError('Bad ETF acquisition request')
    digest,rows=vendor.fetch(layout,spec)
    t=pa.Table.from_pylist(normalize(spec,rows))
    file=tmp/'daily.parquet'
    pq.write_table(t,file,compression='zstd',write_statistics=True)
    storage.write(tmp/'manifest.json',dict(source=spec,response=digest,sha256=storage.file_hash(file),
        received_utc=datetime.now(timezone.utc).isoformat(),rows=len(t),first=t['session'][0].as_py(),
        last=t['session'][-1].as_py(),strict_admission=False,formal_test=False,
        code=[storage.file_hash(f) for f in (__file__,vendor.__file__,quota.__file__)]))


def historical(root,spec,*,only=False):
    s=spec['ticker']
    prices={}
    sources=[]
    def add(path,first,last,rows,digest,identity=None):
        if not START<=first<=last<=LAST<li.END:
            raise ValueError('Unapproved source range')
        cols=FIELDS+(['symbol','cusip'] if identity else [])
        dates=[]
        for batch in h._parquet(path,'session',cols,li.END,first):
            for r in batch.to_pylist():
                d=str(r['session'])[:10]
                if (not first<=d<=last or d in prices or
                        identity and (r['symbol'],r['cusip'])!=(s,identity)):
                    raise ValueError('Wrong ETF or overlapping source dates')
                prices[d]=tuple(r[k] for k in FIELDS[1:])
                dates.append(d)
        if (len(dates)!=rows or dates!=sorted(dates) or min(dates)!=first or max(dates)!=last
                or storage.file_hash(path)!=digest):
            raise ValueError('Invalid sector delivery or hash')
    for part in EXISTING.get(s,()):
        dest=safe_child(root,'T3','sector-etf-daily','tiingo-eod-as-traded',*part.split('/'))
        source=safe_child(dest,s+'.source.json')
        path=safe_child(dest,s+'.parquet')
        r=storage.read(source)
        proof=r['action_comparison']
        if (r['origin_frozen_delivery']!=spec['frozen'] or r['provider']!='Tiingo historical EOD archive'
            or r['scope']!=spec['scope'] or r['kind']!='t3-historical-sector-raw-eod-source'
            or r['path']!=path.relative_to(root).as_posix() or r['symbol']!=s
            or storage.digest([s, r['cusip']]) != IDENTITY_PINS[s]
            or not r['complete_exchange_calendar'] or not proof['exact_on_frozen_actions_within_tolerance']
            or [proof['path'],proof['projection_sha256']]!=list(spec['reference'][1])):
            raise ValueError('Unbound local daily history')
        add(path,r['first_session'],r['last_session'],r['rows'],r['sha256'],r['cusip'])
        sources.append([source.relative_to(root).as_posix(),storage.file_hash(source),r['sha256']])
    if not only:
        dest=folder(root,spec)
        source=safe_child(dest,'manifest.json')
        r=storage.read(source)
        if (storage.digest(r['source'])!=storage.digest(spec) or r['strict_admission'] is not False
            or r['formal_test'] is not False or not spec['params']['startDate']<=r['first']<=r['last']<=spec['params']['endDate']):
            raise ValueError('Wrong daily supplement')
        add(safe_child(dest,'daily.parquet'),r['first'],r['last'],r['rows'],r['sha256'])
        sources.append([source.relative_to(root).as_posix(),storage.file_hash(source),r['sha256']])
    if not prices:
        raise ValueError('No daily EOD prices')
    return prices,sources


def reference(root,spec,first):
    daily,corp=spec['reference']
    quotes,actions={},{}
    for (path,expected),clock,cols,out in (
        (corp,'ex_date',['ex_date','cash_per_share_usd','split_factor'],actions),
        (daily,'session',['session','adj_open','adj_close'],quotes)):
        file=safe_child(root,path)
        if h._projection_hash(file,clock,cols,li.END)!=expected:
            raise ValueError('Changed frozen projection')
        for batch in h._parquet(file,clock,cols,li.END):
            for r in batch.to_pylist():
                d=str(r[clock])[:10]
                if d<first:
                    continue
                if d in out:
                    raise ValueError('Duplicated frozen ETF date')
                a,b=r[cols[1]],r[cols[2]]
                if clock=='ex_date':
                    a,b=0. if a is None else float(a),1. if b is None else float(b)
                    if not a and b==1:
                        continue
                out[d]=(a,b)
    return quotes,actions


def reconcile(prices,quotes,actions):
    if not prices or set(prices)!=set(quotes) or not actions.keys()<=prices.keys():
        raise ValueError('Unmatched calendar: '+str(len(set(prices)^set(quotes))))
    worst=0.
    for day,(op,cl,vol,cash,ratio) in prices.items():
        div,split=actions.get(day,(0.,1.))
        a,b=quotes[day]
        if (not all(map(math.isfinite,(op,cl,vol,cash,ratio,a,b))) or min(a,b,op,cl,vol,ratio)<=0
            or cash<0 or not math.isclose(cash,div,abs_tol=1e-6)
            or not math.isclose(ratio,split,abs_tol=1e-9)):
            raise ValueError('Unreconciled ETF or action on '+day)
        deviation=abs((cl/op)/(b/a)-1)
        if deviation>2e-4:
            raise ValueError('ETF same-day price discrepancy on '+day+' bps '+str(round(1e4*deviation,4)))
        worst=max(worst,deviation)
    return dict(first=min(prices),last=max(prices),sessions=len(prices),actions=len(actions),
                max_intraday_price_difference_bps=worst*1e4)


def read(root,s,*,only=False):
    spec=request(root,s)
    prices,sources=historical(root,spec,only=only)
    first='2020-12-03' if only else spec['params']['startDate']
    quotes,actions=reference(root,spec,first)
    return prices,dict(reconcile(prices,quotes,actions),sources=sources,frozen=spec['frozen'],local_only=only)


def run(layout,symbols,*,only=False,verify=False):
    if len(set(symbols))!=len(symbols) or not symbols or only and not set(symbols)<=EXISTING.keys():
        raise ValueError('Invalid ETF supplement selection')
    spec=dict(protocol=POLICY,requests=[request(layout.data,s) for s in symbols],local_only=only,
              code=[storage.file_hash(f) for f in (__file__,h.__file__,vendor.__file__,quota.__file__)])
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        for_job={}
        added=0
        for job in spec['requests']:
            s=job['ticker']
            dest=folder(layout.data,job)
            if not (verify or only or dest.exists()):
                with quota.session_lock(layout.data) as granted:
                    if not granted:
                        raise RuntimeError('Daily access already in use')
                    if storage.publish(dest,lambda tmp:capture(tmp,layout,job)):
                        added+=storage.tree_bytes(dest)
            _,r=read(layout.data,s,only=only)
            for_job[s]=r
            print(s,r['first'],r['last'],r['sessions'],r['actions'],
                  round(r['max_intraday_price_difference_bps'],5),flush=True)
        trial.result=dict(new_fits=0,new_bytes=added,history=for_job)
        print('daily supplemental bytes',added,flush=True)
        return trial.result
