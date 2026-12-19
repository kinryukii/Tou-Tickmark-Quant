"""Immutable T4 data delivery for ETF instruments. Only physically bounded public pre-cutoff groups."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import date
import gc,re
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tickmark import storage,study,t4_wide as w,t4_tech_clock as clock,t4_tech_inputs as groups
from tickmark.layout import safe_child,market_data_directory
from tickmark.t4_sector import single_writer
from tickmark.resources import JobMeter
from tools import t3_fund_minutes as remote,t3_fund_blocks as blocks

ID='etf-ohlcv-open30-v1'
BARS=('open','high','low','close','volume')
RULE=dict(target='T4',stage='public technology fund OHLCV supply before training',design=ID,
          cutoff_exclusive=w.END,from_day=remote.EARLY,fields=BARS,
          scope='all original T2 historical ETF tickers and their documented strategy segments. No issue substitution.',
          price='UTC minute start. Only same-source intraday OHLCV, historical proxy, no live publication assertion.',
          admission='pre-cutoff physical row groups, no mixed or undated groups. Reject symbol and segment mismatches.',
          sources='same pinned symbol and month archives as T3. Full OHLCV needed for T4 ranges and TCN. No extrapolation.',
          economics=clock.POLICY,training='none. New T4 inputs only, pre-registered before admission. No costs or outcomes read.')


def contract():
    root=market_data_directory(w.LAYOUT.data,'tech_etf_daily')
    file=safe_child(root,'source.json')
    daily=storage.read(file)
    groupset=groups.inputs.funds.identity(w.LAYOUT)['cohorts']
    names=sorted({s for k in groupset.values() for s in k})
    if (daily['development_end_exclusive']!=w.END or daily['scope']!='development_source_archive'
        or daily['training_admission'] is not False or set(groupset)!=set(groups.THEMES)
        or sorted(x['symbol'] for x in daily['files'])!=names or any(not re.fullmatch('[A-Z]{2,5}',s) for s in names)):
        raise ValueError('Wrong T2 fund delivery')
    dates={}
    for x in daily['files']:
        spans=[(s['start'],s['end']) for s in x['segments']]
        if (not spans or spans[0][0]!=x['start'] or spans[-1][1]!=x['end'] or
            any(not a<=b<w.END or (i and a<=spans[i-1][1]) for i,(a,b) in enumerate(spans))):
            raise ValueError('Unbounded strategy dates')
        dates[x['symbol']]=spans
    upstream=dict(daily=storage.file_hash(file),cohorts=groupset,spans=dates,original=remote.original(w.LAYOUT),
            early=blocks.location(w.LAYOUT,True),late=blocks.location(w.LAYOUT,False))
    spec=dict(protocol=RULE,input=upstream,code={f:storage.file_hash(x) for f,x in
              [('source',__file__),('remote',remote.__file__),('months',blocks.__file__)]})
    return spec,storage.digest(spec)


def destination(key,*parts):
    if not re.fullmatch('[0-9a-f]{64}',key):
        raise ValueError('Unrecognized market delivery')
    return safe_child(w.LAYOUT.data,'T4',ID,key,*parts)


def live_symbols(spec,month):
    start=max(remote.EARLY,month+'-01')
    stop=blocks.month_end(month)
    return sorted(s for s,span in spec['input']['spans'].items() if any(a<stop and b>=start for a,b in span))


def bounded(r,i,names,spans,start,stop):
    if not start<stop<=w.END or i not in r.admit or r.admit[i][1]>=w.END:
        raise ValueError('Invalid UTC bounds')
    tick=pc.cast(r.scan(i,[r.ticker])[r.ticker],pa.string())
    ids=pc.indices_nonzero(pc.is_in(tick,value_set=pa.array(names)))
    if not len(ids):
        return None
    assets=pc.take(tick,ids)
    del tick
    x=r.scan(i,[r.time,*BARS]).take(ids)
    ts=pc.cast(x[r.time],pa.timestamp('us',tz='UTC'))
    session=pc.strftime(ts,format='%Y-%m-%d')
    table=pa.table(dict(asset=assets,session=session,ts=ts,**{k:pc.cast(x[k],pa.float64()) for k in BARS}))
    all_days=pc.and_(pc.greater_equal(session,start),pc.less(session,stop))
    frames=[]
    for s in sorted(pc.unique(assets).to_pylist()):
        if s not in names:
            raise ValueError('Unregistered fund')
        for a,b in spans[s]:
            mask=pc.and_(all_days,pc.and_(pc.equal(assets,s),pc.and_(pc.greater_equal(session,a),pc.less_equal(session,b))))
            take=table.filter(mask)
            if len(take):
                frames.append(take)
    if frames:
        return pa.concat_tables(frames)


def url_for(spec,kind,name):
    if kind=='symbols':
        if name not in spec['input']['spans']:
            raise ValueError('Unknown fund')
        return remote.checked_url(spec['input']['original'].replace('/X/XLK.parquet','/'+name[0]+'/'+name+'.parquet'))
    if not re.fullmatch('20[12][0-9]-(0[1-9]|1[0-2])',name) or not remote.EARLY[:7]<=name<w.END[:7]:
        raise ValueError('Unbounded fund request')
    return remote.checked_url(spec['input']['early' if name<'2021-01' else 'late']+name+'.parquet')


def fetch(folder,spec,key,kind,name,names):
    url=url_for(spec,kind,name)
    lo=remote.EARLY if kind=='symbols' else max(remote.EARLY,name+'-01')
    hi=w.END if kind=='symbols' else blocks.month_end(name)
    if not lo<hi<=w.END:
        raise ValueError('Ineligible range')
    summaries={}
    proof={}
    frames=[]
    try:
        r=remote.Remote(url)
    except FileNotFoundError as e:
        if kind!='symbols':
            raise
        proof=dict(url=url,absent=str(e))
    else:
        try:
            if not set(BARS)<=set(r.fields):
                raise ValueError('ETF archive lacks required high/low')
            if kind=='months' and (r.excluded or not r.admit):
                raise ValueError('Inadmissible month')
            for i,(a,b) in sorted(r.admit.items()):
                if b>=w.END or kind=='months' and not name+'-01'<=a<=b<hi:
                    raise ValueError('Unbounded calendar input')
                if b<lo or a>=hi:
                    continue
                g=r.meta.row_group(i)
                k=g.column(r.fields.index(r.ticker)).statistics
                if k and k.has_min_max and not any(k.min<=s<=k.max for s in names):
                    continue
                v=bounded(r,i,names,spec['input']['spans'],lo,hi)
                if v is not None:
                    frames.append(v)
            proof=r.proof()
        finally:
            r.session.close()
    if frames:
        t=pa.concat_tables(frames)
        for s in names:
            x=t.filter(pc.equal(t['asset'],s))
            if not len(x):
                continue
            if not lo<=pc.min(x['session']).as_py()<=pc.max(x['session']).as_py()<hi:
                raise ValueError('Output outside declared range')
            f=safe_child(folder,s+'.parquet')
            x=x.sort_by([('ts','ascending')])
            pq.write_table(x,f,compression='zstd',row_group_size=16384)
            summaries[s]=dict(rows=len(x),first=pc.min(x['session']).as_py(),last=pc.max(x['session']).as_py(),
                     dates=sorted(pc.unique(x['session']).to_pylist()),sha=storage.file_hash(f))
    storage.write(folder/'manifest.json',dict(id=key,part=name,kind=kind,source=proof,
                    names=names,observed=summaries,cutoff=w.END,low=lo,high=hi))


def verify(spec,key,kind,name,names,full=False):
    base=destination(key,kind,name)
    m=storage.read(base/'manifest.json')
    if (m['id']!=key or m['kind']!=kind or m['part']!=name or m['cutoff']!=w.END or m['names']!=names
        or m['source']['url']!=url_for(spec,kind,name) or not m['low']<m['high']<=w.END or not set(m['observed'])<=set(names)):
        raise ValueError('Mismatched public input')
    for s,v in m['observed'].items():
        p=safe_child(base,s+'.parquet')
        if (not m['low']<=v['first']<=v['last']<m['high'] or v['dates'][0]!=v['first'] or v['dates'][-1]!=v['last']
            or v['dates']!=sorted(set(v['dates'])) or (full and storage.file_hash(p)!=v['sha'])):
            raise ValueError('Unexpected ETF slice')
    return m


def gaps(spec,key,calendar):
    coverage={}
    for s in sorted(spec['input']['spans']):
        info=verify(spec,key,'symbols',s,[s])
        coverage[s]=set(info['observed'].get(s,{}).get('dates',[]))
    tasks={}
    for month in sorted({d[:7] for d in calendar}):
        need=set()
        for s in live_symbols(spec,month):
            for d in calendar:
                if d.startswith(month) and d not in coverage[s] and any(a<=d<=b for a,b in spec['input']['spans'][s]):
                    need.add(s)
                    break
        if need:
            tasks[month]=sorted(need)
    return tasks


def jobs(spec,key,kind,ref):
    if kind=='symbols':
        return {s:[s] for s in sorted(spec['input']['spans'])}
    from tickmark import t4_tech_open_bank as early
    _,m=groups.verify(ref)
    if m['protocol'].get('opening')!=clock.POLICY:
        raise ValueError('Expected earlier-clock reference')
    _,daily=early.earlier.source(m['input']['reference_binding'])
    if max(daily['calendar'])>=w.END:
        raise ValueError('Calendar outside research scope')
    return gaps(spec,key,daily['calendar'])


def execute(kind,ref,workers,only=None):
    spec,key=contract()
    meter=JobMeter()
    plan=dict(spec,part=kind,calendar=ref,subset=only,workers=workers)
    with study.track(w.scope(),'fit',plan) as trial:
        w.emit('delivery_start',attempt=trial.attempt,market=key,kind=kind)
        queue=jobs(spec,key,kind,ref)
        if only:
            queue={k:queue[k] for k in only}
        def one(k):
            names=queue[k]
            target=destination(key,kind,k)
            with single_writer(w.path('training','locks',key,kind,k)):
                if not target.exists():
                    w.guard(meter)
                created=storage.publish(target,lambda tmp:fetch(tmp,spec,key,kind,k,names))
                m=verify(spec,key,kind,k,names,True)
                return dict(added=storage.tree_bytes(target) if created else 0,
                       symbols=len(m['observed']),downloaded=m['source'].get('received',0) if created else 0,
                       rows=sum(v['rows'] for v in m['observed'].values()),receipt=storage.file_hash(target/'manifest.json'))
        done={}
        failed={}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outstanding={pool.submit(one,k):k for k in queue}
            for job in as_completed(outstanding):
                k=outstanding[job]
                try:
                    done[k]=job.result()
                except Exception as e:
                    failed[k]=[type(e).__name__,str(e)[:130]]
                    w.emit('part_error',part=k,why=failed[k])
                if len(done)<3 or len(done)%10==0:
                    w.emit('progress',part=k,count=len(done),total=len(queue),resources=meter.snapshot())
        counts=Counter()
        for v in done.values():
            counts.update({k:v[k] for k in ('added','rows','downloaded','symbols')})
        trial.result=dict(market=key,new_fits=0,new_bytes=counts['added'],completed=done,failed=failed,
                          counts=counts,resources=meter.snapshot())
        w.emit('delivery_end',attempt=trial.attempt,count=len(done),failures=sorted(failed),**counts,resources=meter.snapshot())
        if failed:
            raise RuntimeError('Missing public partitions. Retry failed parts from committed peers.')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('kind',choices=('symbols','months'))
    p.add_argument('reference')
    p.add_argument('--workers',type=int,choices=range(1,5),default=2)
    p.add_argument('--only',nargs='+')
    a=p.parse_args()
    execute(a.kind,a.reference,a.workers,a.only)
