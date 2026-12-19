"""Prior-close context, published holdings and disjoint out-of-fit coverage on the T3 grid."""
from collections import Counter,defaultdict
import json

import pyarrow as pa
import pyarrow.parquet as pq

from . import (data,storage,study,t3_challenger as ch,t3_core_expansion as expansion,
               t3_peer_groups as policy,t3_peer_inputs as funds,t3_long_inputs as li)
from .layout import safe_child
from .resources import JobMeter

PANEL_FIELDS=['sample_id','asset','benchmark','decision_at','available_at','end_at',
              'rank','trade_eligible','own_return','own_label_available_at']
SCHEMA=pa.schema([('group',pa.string()),('sample_id',pa.string()),('peers',pa.int16()),
                  ('reason',pa.string()),('x',pa.list_(pa.float64())),('shadow',pa.bool_())])
AUX=pa.schema([(n,pa.string()) for n in PANEL_FIELDS if n not in ('rank','trade_eligible','own_return')]
               +[('rank',pa.int16()),('trade_eligible',pa.bool_()),('own_return',pa.float64()),('ticker',pa.string())])


def identity(b):
    return dict(input=storage.digest(b),implementation=storage.file_hash(__file__),
                clocks=storage.file_hash(expansion.__file__),protocol=policy.PLAN)


def folder(layout,b):
    return li.path(layout,'training','members',storage.digest(identity(b)))


def supplementary(loaded,valid):
    m,cutoff,sessions,members,prices=loaded
    names=sorted({a for _,a in valid})
    projected=(dict(m,allow_empty_dates=True),cutoff,sessions,members,prices)
    def selected(day):
        return ((a,members[a]) for a in names if (day,a) in valid)
    extra=defaultdict(dict)
    for r in data._iter_loaded(projected,32,member_items=selected,independent_own=True):
        day,a=r['decision_at'][:10],r['asset']
        e=valid[day,a]
        if r['benchmark'] or r['rank']!=e['rank'] or a in extra[day]:
            raise ValueError('Changed supplementary roster')
        if r['own_return'] is not None and not r['end_at']<=r['own_label_available_at']<cutoff:
            raise ValueError('Immature external outcome')
        extra[day][a]=dict({k:r[k] for k in PANEL_FIELDS},ticker=e['ticker'])
    if sum(map(len,extra.values()))!=len(valid):
        raise ValueError('Incomplete supplementary history')
    return extra


def parent_rows(path):
    by_day=defaultdict(dict)
    for batch in pq.ParquetFile(path).iter_batches(columns=PANEL_FIELDS,batch_size=4096):
        for r in batch.to_pylist():
            if r['benchmark']!=policy.PARENT:
                continue
            day,a=r['decision_at'][:10],r['asset']
            if a in by_day[day]:
                raise ValueError('Duplicate original membership')
            by_day[day][a]=dict(r,score=r['trade_eligible'] and r['rank']<=policy.PLAN['trade_rank'])
    return by_day


def groups(book,snapshot):
    for theme,family in book.groups.items():
        group=snapshot[theme]
        yield theme,theme,group
        split=defaultdict(dict)
        for a,etfs in group['members'].items():
            for ticker in etfs:
                split[ticker][a]=etfs
        for fund in family:
            yield 'fund_'+fund,theme,dict(members=split[fund])


def matches(theme,sub,stocks,others,features,past):
    # Only original members enter peer means and dispersion. Supplementary stocks see that same market.
    main=dict(stocks)
    main.update({a:dict(r,score=False) for a,r in others.items()})
    for row in funds.build_rows(theme,sub,main,features,past):
        yield dict(sample_id=row['sample_id'],peers=row['peers'],reason=row['reason'],x=row['x'],
                   shadow=row['asset'] in others),row['asset']


def project(tmp,layout,b,meter):
    anchor,meta=li.verified(layout,b)
    calendar=meta['calendar']
    valid=li.evidence_rows(layout,b,calendar)
    loaded,_=li.market(layout,b)
    _,_,sessions,_,prices=loaded
    days=sorted(sessions)
    book,summary,review=funds.fund_book(layout,b['source']['membership'])
    states,series=expansion.clocks(layout,b,calendar,prices)
    select=ch._member_items(loaded)
    parent=parent_rows(anchor/'panel.parquet')
    extras=supplementary(loaded,valid)
    pq.write_table(pa.Table.from_pylist([v for d in extras.values() for v in d.values()],schema=AUX),
                   tmp/'additional.parquet',compression='zstd')
    print('verified',len(valid),'supplementary name-days',len(book.groups),'themes',flush=True)
    pool=defaultdict(Counter)
    coverage=defaultdict(Counter)
    tickers=defaultdict(Counter)
    mapping={}
    origins,versions,outcomes={},{},defaultdict(dict)
    buffer=[]
    with pq.ParquetWriter(tmp/'members.parquet',SCHEMA,compression='zstd') as writer:
        for index,day in enumerate(sorted(calendar)):
            clock=calendar[day]
            i=prices.index[day]
            if sessions[day][2]!=clock or days[i]!=day or i+5>=len(days):
                raise ValueError('Calendar mismatch')
            roster=funds.roster_at(select,day,clock)
            stocks,others=parent[day],extras[day]
            if {a:r['rank'] for a,r in roster.items() if r['benchmark']==policy.PARENT}!={
                    a:r['rank'] for a,r in stocks.items()}:
                raise ValueError('Changed parent industry')
            for a,r in others.items():
                if (a in stocks or roster[a]['membership_id']!=valid[day,a]['membership']
                        or roster[a]['benchmark']):
                    raise ValueError('Changed supplementary evidence')
            snapshot=book.at(day,clock)
            for name,counts in policy.pools(snapshot,roster).items():
                pool[name].update(counts)
            refs={k:{n:t[n] for n in ('sources','unavailable')} for k,t in snapshot.items()}
            digest=storage.digest(refs)
            origins[day]=digest
            versions.setdefault(digest,refs)
            past={}
            for theme in book.groups:
                past[theme],outcomes[theme][day]=funds.anchor_state(theme,states[day],series[theme],days,sessions,i)
            features={}
            for name,theme,sub in groups(book,snapshot):
                mapping[name]=theme
                selected=sub['members'].keys()
                audit=coverage[name]
                audit.update(dict(days=1,members=len(selected),overlap=len(selected & roster.keys()),
                             parent=len(selected & stocks.keys()),shadow=len(selected & others.keys())))
                for a in (stocks.keys() | others.keys()) & selected:
                    if a not in features:
                        r=stocks.get(a) or others[a]
                        if (r['available_at']!=sessions[days[i+1]][0] or r['end_at']!=sessions[days[i+5]][1]
                                or r['decision_at']!=clock):
                            raise ValueError('Endpoint mismatch')
                        features[a]=policy.stats(prices,a,days,i,clock)
                live=0
                for row,a in matches(theme,sub,stocks,others,features,past[theme]):
                    buffer.append(dict(row,group=name))
                    key=row['reason'] or 'valid'
                    if row['shadow']:
                        r=others[a]
                        if r['rank']<=policy.PLAN['trade_rank'] and theme==name=='semiconductors':
                            tickers[r['ticker']][key]+=1
                        audit['additional_'+key]+=1
                    else:
                        audit[key]+=1
                        live+=int(stocks[a]['score'] and row['x'] is not None)
                if live==1:
                    raise ValueError('Singleton escaped peer eligibility')
                audit['comparable']+=int(live>=2)
            if len(buffer)>=4096:
                writer.write_table(pa.Table.from_pylist(buffer,schema=SCHEMA))
                buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer,schema=SCHEMA))
    storage.write(tmp/'sources.json',dict(dates=origins,versions=versions,review=review,summary=summary))
    storage.write(tmp/'funds.json',outcomes)
    if len(mapping)!=len(book.groups)+sum(map(len,book.groups.values())):
        raise ValueError('Duplicated fund name')
    storage.write(tmp/'manifest.json',dict(id=storage.digest(identity(b)),panel=meta['sha256'],mapping=mapping,
        counts=coverage,cohorts=book.groups,pool=pool,additional=tickers,
        hashes={p.name:storage.file_hash(p) for p in tmp.iterdir()}))


def verified(layout,b):
    f=folder(layout,b)
    meta=storage.read(safe_child(f,'manifest.json'))
    if (meta['id']!=storage.digest(identity(b)) or set(meta['hashes'])!={
            'members.parquet','additional.parquet','funds.json','sources.json'} or
            any(storage.file_hash(safe_child(f,n))!=v for n,v in meta['hashes'].items())):
        raise ValueError('Changed holdings panel')
    return f,meta


def prepare(layout,b):
    spec=dict(protocol=dict(li.PLAN,stage='holdings projection only, zero estimators'),source=identity(b))
    meter=JobMeter()
    f=folder(layout,b)
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        created=storage.publish(f,lambda tmp:project(tmp,layout,b,meter))
        _,meta=verified(layout,b)
        trial.result=dict(fit=trial.key,input=meta['id'],manifest=storage.digest(meta),groups=len(meta['counts']),
            comparable={k:r['comparable'] for k,r in meta['counts'].items()},new_fits=0,
            new_bytes=storage.tree_bytes(f) if created else 0,resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
