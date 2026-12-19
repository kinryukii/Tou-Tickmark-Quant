"""Targeted reads from already-referenced public month archives. No provider credentials."""
import json
from collections import Counter,defaultdict
from datetime import date
import re
from time import perf_counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from tickmark import storage,study,t3_long_inputs as li,t3_sector_plan as plan,t3_peer_groups as peers
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tools import t3_fund_minutes as funds

NAME='month'
RULE=dict(funds.RULES,stage='calendar-bounded public sector and technology supplements',
           projection='ticker column first, UTC open-close-volume only on intersecting metadata-bounded groups',
           tie='no source splice within stock-day; syncster preferred at complete duplicate session',
           review_origin='RTH open and execution minute from the same feed; completed path only')


def location(layout,early):
    if early:
        f=safe_child(layout.data,'历史扩展','2013Q2','美股分钟线','回执.json')
        url=storage.read(f)['source_month_receipts']['2013-08']['source_url']
    else:
        root=safe_child(layout.data,'T3','sector-etf-minutes','美股分钟线','finnhub_archive','year=2025')
        f=next(iter(sorted(root.rglob('*.source.json'))))
        url=storage.read(f)['source_url']
    source=funds.checked_url(url)
    if not re.search(r'/ohlcv_20\d{2}-\d{2}\.parquet$',source):
        raise ValueError('Expected date partition')
    return source.rsplit('_',1)[0]+'_'


def month_end(month):
    y,m=map(int,month.split('-'))
    return date(y+(m==12),1 if m==12 else m+1,1).isoformat()


def spec(layout,month,symbols):
    if (not re.fullmatch(r'20\d\d-(0[1-9]|1[0-2])',month) or
            not funds.EARLY[:7]<=month<li.END[:7] or not symbols or
            not set(symbols)<=set(funds.FUNDS) or len(set(symbols))!=len(symbols)):
        raise ValueError('Unapproved ETF or historical month')
    url=funds.checked_url(location(layout,month<'2021-01')+month+'.parquet')
    return dict(protocol=RULE,url=url,month=month,symbols=sorted(symbols),
          implementation=[storage.file_hash(p) for p in (__file__,funds.__file__)])


def destination(layout,spec):
    return funds.folder(layout,NAME,storage.digest(spec))


def get_group(remote,i,symbols):
    ticker=remote.scan(i,[remote.ticker])[remote.ticker]
    ids=pc.indices_nonzero(pc.is_in(ticker,value_set=pa.array(symbols,type=pa.string())))
    if not len(ids):
        return None
    one=remote.scan(i,[remote.time,'open']).take(ids)
    two=remote.scan(i,['close','volume']).take(ids)
    return pa.table({'ticker':pc.take(ticker,ids),'timestamp':one[remote.time],
                      'open':one['open'],'close':two['close'],'volume':two['volume']})


def download(tmp,spec):
    m=spec['month']
    remote=funds.Remote(spec['url'])
    if not remote.admit or remote.excluded:
        raise ValueError('Mixed or missing historical partition')
    pieces=[]
    try:
        for i,(lo,hi) in sorted(remote.admit.items()):
            if not m+'-01'<=lo<=hi<month_end(m):
                raise ValueError('Group date differs from named month')
            t=get_group(remote,i,spec['symbols'])
            if t is not None:
                pieces.append(funds.normalize(t,'timestamp','ticker','finnhub_archive',
                                       max(m+'-01',funds.EARLY),month_end(m)))
    finally:
        remote.session.close()
    counts={}
    if pieces:
        combined=pa.concat_tables(pieces)
        for symbol in spec['symbols']:
            t=combined.filter(pc.equal(combined['asset'],symbol))
            if not len(t):
                continue
            f=tmp/(symbol+'.parquet')
            pq.write_table(t,f,compression='zstd')
            counts[symbol]=dict(sha256=storage.file_hash(f),rows=len(t),
                 first=pc.min(t['session']).as_py(),last=pc.max(t['session']).as_py())
    storage.write(tmp/'manifest.json',dict(key=storage.digest(spec),spec=spec,observed=counts,
                  source=remote.proof(),strict_admission=False))


def verified(dest,spec):
    m=storage.read(safe_child(dest,'manifest.json'))
    if (m['key']!=storage.digest(spec) or storage.digest(m['spec'])!=m['key'] or
        m['source']['url']!=spec['url'] or not set(m['observed'])<=set(spec['symbols'])):
        raise ValueError('Different public contract')
    for symbol,v in m['observed'].items():
        if (v['last']>=li.END or not spec['month']+'-01'<=v['first']<=v['last']<month_end(spec['month'])
            or v['sha256']!=storage.file_hash(safe_child(dest,symbol+'.parquet'))):
            raise ValueError('Unverified monthly output')
    return m


def months(first,last):
    while first<=last:
        yield first
        first=month_end(first)[:7]


def early_plan():
    return {m:sorted(set(plan.ACTIVE)-{'XLC'}) for m in months('2013-08','2015-12')}


def gap_plan(layout):
    f=funds.folder(layout,'syncster',storage.digest(funds.origin_spec(layout)))
    spans={s:funds.verify(safe_child(f,s)) for s in funds.FUNDS if safe_child(f,s).exists()}
    jobs=defaultdict(list)
    for s in funds.FUNDS:
        if s in plan.ACTIVE:
            first,last='2016-01','2018-12'
            if s=='XLC':
                first='2018-06'
        else:
            first,last='2019-11','2025-12'
        for month in months(first,last):
            r=spans.get(s)
            if not r or month<r['first'][:7] or month>=r['last'][:7] and (
                    month>r['last'][:7] or int(r['last'][8:10])<28):
                jobs[month].append(s)
    return dict(sorted(jobs.items()))


def run(layout,jobs):
    meter=JobMeter()
    all_specs={k:spec(layout,k,v) for k,v in jobs.items()}
    design=dict(protocol=RULE,deliveries={k:storage.digest(v) for k,v in all_specs.items()})
    added=0
    transfers=0
    counts=Counter()
    errors={}
    with study.track(li.scope(layout),'fit',design) as trial:
        li.record(trial)
        for month,task in sorted(all_specs.items()):
            dest=destination(layout,task)
            began=perf_counter()
            try:
                new=storage.publish(dest,lambda tmp:download(tmp,task))
                m=verified(dest,task)
                if new:
                    added+=storage.tree_bytes(dest)
                    transfers+=m['source']['received']
                counts.update({s:v['rows'] for s,v in m['observed'].items()})
                if new:
                    print(month,len(m['observed']),sum(v['rows'] for v in m['observed'].values()),
                          'bytes',m['source']['received'],'time',round(perf_counter()-began),flush=True)
            except (OSError,ValueError,pa.ArrowInvalid) as exc:
                errors[month]=type(exc).__name__+' '+str(exc).split('?')[0][:100]
                print(month,errors[month],flush=True)
                if len(errors)>=3 and len(errors)==list(sorted(all_specs)).index(month)+1:
                    raise RuntimeError('Repeated bounded-source failure')
        trial.result=dict(id=trial.key,new_fits=0,new_bytes=added,received=transfers,months=len(jobs),
                           errors=errors,counts=counts,resources=meter.snapshot())
        print('delivered',len(jobs),len(errors),sum(counts.values()),added,transfers,flush=True)
    return trial.result
