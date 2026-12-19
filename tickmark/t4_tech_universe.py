"""Audited T4 base roster and historical ETF member overlays. Earlier clock for all US sectors."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import gc
import numpy as np
import pyarrow.parquet as pq
from . import (storage,study,t4_wide as w,t4_wide_bars as bars,t4_wide_daily as daily,
               t4_tech_inputs as groups,t4_tech_sources as source,t4_tech_clock as clock,
               t4_tech_prior as prior,t4_tech_project as project,t4_wide_book as book)
from .resources import JobMeter
from .t4_research_ten_hooks import temporary
from .t4_sector import single_writer

NAME='industry-funds-open30-v2'
P=groups.PARENT
FAMILIES=(*book.GROUPS,'forest','sequence','pairedseq')
PLAN=dict(target='T4',design=NAME,version=2,cutoff_exclusive=w.END,opening=clock.POLICY,
    industries=w.SECTORS,classification='development, previous exploration exposed, no 2026, no deployment',
    stock='13F rank 1..200 at first decision, 1..150 for scoring, per stock-day x quantity x direction.',
    membership='ETF leaf membership by active N-PORT series verified against EDGAR; no 13F replacement. Include all eligible matched securities outside XLK in independent fund pools. No sector made up for unmatched industry.',
    contexts='Separate broad industries, nine parent themes, independent fund member pools, separate fund instruments and individual stock fits; preserve overlap and deduplicate the same order in pooled summaries.',
    controls='immediate, wait ten, capacity, deadline, original binary at original decision and current matched industry',
    economics='net cost and fills on same day, side and quantity. Paired equal dates; existing joint gates; exploratory block intervals.',
    training='all previously run families including sampled pilots, dense versions and terminal 108; no transfer of weights between groups or clocks.',
    methods=FAMILIES,features=w.DAILY,weights='0.5 original fusions, no selection on new scores. Rolling choice uses only previously mature out-of-fold data.',
    individual='one chronological buy/sell model per original eligible security to test incremental value versus its industry on identical plans; no survivor screen',
    supply='use historical proxies only. Pre-first 28 published bars decide feed by completeness then fixed priority. No later replacement.',
    measure='reserve original fees, stress, sizes, 20-day folds, 252-day backward re-estimation and terminal fits, retain missingness, no change based on outcome')


def specs(binding):
    m,old=groups.verify(binding)
    if old['protocol'].get('opening')!=clock.POLICY:
        raise ValueError('Requires new T4 clock')
    refkey=old['input']['reference_binding']
    base,tape,f,meta,inventory,orig=source.source_spec(refkey)
    if (m['tape']!=base['input']['tape'] or old['input']['daily']!=f.name
        or set(meta['counts'])-set(w.SECTORS)-{'unknown'} or max(meta['calendar'])>=w.END):
        raise ValueError('Changed upstream')
    funds=old['input']['funds']
    universe=sorted({s for f0 in funds.values() for s in f0})
    spec=dict(protocol=dict(PLAN,stage='as-of roster and routing'),input=dict(binding=binding,
        daily=f.name,base=base['input'],funds=funds,filings=old['input']['membership'],fund_order=universe),
        code=w.pipeline._implementation('t4_tech_universe','t4_tech_inputs','t3_peer_inputs','t3_peer_groups',
                                        't4_tech_prior','t4_tech_clock','t4_tech_sources','t4_wide_bars'))
    return spec,storage.digest(spec),f,meta,tape,inventory


def root(key,*parts):
    return w.path('training',NAME,key,*parts)


def build(folder,key,spec,prior_path,meta,meter):
    plan=spec['input']
    portal,_,review=groups.inputs.fund_book(w.LAYOUT,plan['filings'])
    universe=plan['fund_order']
    if len(universe)>63 or set(universe)!={s for names in portal.groups.values() for s in names}:
        raise ValueError('ETF catalog changed')
    masks={name:1<<j for j,name in enumerate(universe)}
    cols=['day','asset','quarter','sector','rank','published','prior_at']
    calendar=meta['calendar']
    times={d:clock.clocks(*a[:2])['decision_from'] for d,a in calendar.items()}
    labels=None
    previous=None
    route=[]
    stats=defaultdict(Counter)
    counts=Counter()
    offset=0
    for batch in pq.ParquetFile(prior_path/'prior.parquet').iter_batches(columns=cols,batch_size=16384,use_threads=False):
        w.guard(meter)
        for j,(d,a,q,s,rank,pub,lag) in enumerate(zip(*(batch[k].to_pylist() for k in cols),strict=True)):
            if d>=w.END or d not in calendar or pub>times[d] or not 1<=rank<=200 or (lag and lag>=d):
                raise ValueError('Ineligible 13F input')
            if d!=previous:
                if previous and previous>=d:
                    raise ValueError('Day ordering')
                labels=portal.at(d,times[d])
                previous=d
            theme,fund=groups.identify(labels,a,masks)
            if s=='unknown' and not fund:
                counts['no_public_sector_or_leaf']+=1
                continue
            if s!='unknown' and s not in w.SECTORS:
                raise ValueError('Changed sector')
            route.append((offset+j,theme,fund))
            counts[s]+=1
            if fund:
                counts['matched']+=1
                counts['outside_parent']+=int(s!=P)
                for i,name in enumerate(universe):
                    if fund&(1<<i):
                        stats[name].update(roster=1,tradable=int(rank<=150),parent=int(s==P),
                                           other_sector=int(s!=P and s!='unknown'),no_parent=int(s=='unknown'))
        offset+=len(batch)
    a=np.array(route,dtype=[('row','<i4'),('groups','<u2'),('funds','<u8')])
    if counts[P]!=meta['counts'][P]['plans'] or np.any(np.diff(a['row'])<=0):
        raise ValueError('Lost parent')
    with np.load(groups.root(plan['binding'])/'membership.npz',allow_pickle=False) as f:
        z=np.searchsorted(a['row'],f['row'])
        if not all(np.array_equal(a[k][z],f[k]) for k in ['row','groups','funds']):
            raise ValueError('Rebuilt ETF membership differs on existing rows')
    np.save(folder/'routing.npy',a,allow_pickle=False)
    storage.write(folder/'spec.json',spec)
    w.seal(folder,key,universe=universe,stock_days=counts,columns=stats,source_rows=offset,
           eligible=len(a),blocked=len(review['blocked']),calendar=storage.digest(meta['calendar']))


def roster(binding):
    spec,key,f,meta,_,_=specs(binding)
    meter=JobMeter()
    dest=root(key,'membership')
    with study.track(w.scope(),'fit',spec) as trial,single_writer(root(key,'roster-lock')):
        w.emit('roster_start',attempt=trial.attempt,roster=key)
        made=storage.publish(dest,lambda tmp:build(tmp,key,spec,f,meta,meter))
        m=w.verify(dest,key)
        trial.result=dict(new_fits=0,new_bytes=storage.tree_bytes(dest) if made else 0,roster=key,
            bound=storage.file_hash(dest/'manifest.json'),resources=w.guard(meter))
        w.emit('roster_end',attempt=trial.attempt,eligible=m['eligible'],counts=m['stock_days'],
               funds={k:[v['roster'],v['parent']] for k,v in m['columns'].items()},**trial.result)


def setup(binding):
    spec,key,f,meta,tape,inventory=specs(binding)
    dest=root(key,'membership')
    m=w.verify(dest,key)
    if storage.digest(storage.read(dest/'spec.json'))!=key or m['calendar']!=storage.digest(meta['calendar']):
        raise ValueError('Changed roster')
    source_spec=dict(protocol=dict(PLAN,stage='non-XLK source audit, same feed selection as XLK'),
       input=dict(roster=key,parent=binding,tape=spec['input']['base']['tape'],daily=f.name,
                  commitment=storage.file_hash(dest/'manifest.json')),code=spec['code'])
    return source_spec,storage.digest(source_spec),f,meta,tape,inventory


def lookup(key,f):
    coverage=np.load(root(key,'membership','routing.npy'),mmap_mode='r',allow_pickle=False)
    rows=coverage['row']
    out=defaultdict(dict)
    offset=0
    for b in pq.ParquetFile(f/'prior.parquet').iter_batches(columns=['day','asset','quarter','sector'],batch_size=16384,use_threads=False):
        start,stop=np.searchsorted(rows,(offset,offset+len(b)))
        ids=rows[start:stop]
        if len(ids):
            v=b.take(ids-offset)
            for idx,d,a,q,s in zip(ids,*(v[k].to_pylist() for k in v.schema.names),strict=True):
                if s==P:
                    continue
                if d>=w.END or (d,a) in out[d[:7]]:
                    raise ValueError('Bad PIT date')
                out[d[:7]][d,a]=(int(idx),q,s)
        offset+=len(b)
    return out


def select(binding,only=None):
    spec,key,f,meta,tape,inventory=setup(binding)
    meter=JobMeter()
    monthly=sorted(tape['months'])
    parts=monthly if not only else only
    if not set(parts)<=set(monthly):
        raise ValueError('Unbounded request')
    with study.track(w.scope(),'fit',spec) as trial:
        w.emit('select_start',attempt=trial.attempt,source=key,months=len(parts))
        path=source.location(key,'ready')
        added=0
        if not path.exists():
            roster=lookup(spec['input']['roster'],f)
            previous=bars.daily_index(daily.source()[0])
            entries=storage.read(inventory/'files.json')
            if any(x[2]>=w.END for x in entries):
                raise ValueError('Unbounded minute inventory')
            for j,month in enumerate(parts):
                w.guard(meter)
                dest=source.location(key,month)
                ident=storage.digest([key,month])
                before={k:(i,q,P) for k,(i,q,s) in previous.pop(month,{}).items() if s!=P}
                batch=roster.pop(month,{})
                with single_writer(root(key,'locks',month)):
                    if storage.publish(dest,lambda tmp:source.select_month(tmp,ident,month,entries,batch,meta['calendar'],tape,before)):
                        added+=storage.tree_bytes(dest)
                    check=w.verify(dest,ident)
                    if check['coverage']['roster']!=len(batch):
                        raise ValueError('Stock-day loss')
                if j%16==0:
                    w.emit('source_progress',month=month,done=j+1,total=len(parts),resources=w.guard(meter))
            del roster,previous,entries
            gc.collect()
        coverage=Counter()
        if all(source.location(key,m).exists() for m in monthly):
            commits={}
            for month in monthly:
                target=source.location(key,month)
                proof=w.verify(target,storage.digest([key,month]))
                commits[month]=storage.file_hash(target/'manifest.json')
                coverage.update(proof['coverage'])
            m=w.verify(root(spec['input']['roster'],'membership'),spec['input']['roster'])
            if coverage['roster']!=m['eligible']-m['stock_days'][P]:
                raise ValueError('Incomplete source coverage')
            if storage.publish(path,lambda tmp:w.seal(tmp,key,source=spec,months=commits,coverage=coverage)):
                added+=storage.tree_bytes(path)
            if w.verify(path,key)['months']!=commits:
                raise ValueError('Changed source')
        trial.result=dict(new_fits=0,new_bytes=added,source=key,complete=path.is_dir(),coverage=coverage,
                          resources=w.guard(meter))
        w.emit('sources_done',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('binding')
    p.add_argument('mode',choices=('roster','sources'))
    p.add_argument('--months',nargs='+')
    args=p.parse_args()
    if args.mode=='roster':
        roster(args.binding)
    else:
        select(args.binding,args.months)
