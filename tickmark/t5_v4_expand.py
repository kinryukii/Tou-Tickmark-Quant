"""T5 V4 coverage extension: same nominations and economics, versioned sources, no fit."""
import argparse
import contextlib
import gzip
import time
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from . import (account, pipeline, storage, t5_v4_prepare as base, t5_v4_horizons as hz,
               t5_v4_anchors as anchors, t5_v4_inputs as inputs, t5_v4_refresh as refresh,
               t5_v4_price_source as extra)
from .layout import safe_child
from .resources import JobMeter

BASE = '748a7f13bc3fd957537b0732340d9da002630ff02ed88f09c487f49360488c9d'
NEW = '23f0fc4513c39f0a96b00fc289a5318501c9d4d369f1e39b4380e25987d680c2'
AUDIT = '393ccee7ce202aa804ed34cc3ca6397407924c74293bd68bc73316ca4084333e'
STOP = base.STOP
TAGS = ('native','t3_raw','t8_raw','t5_raw')
NAMES = ('holdings','reviews','labels','horizons')


def register(project):
    def read(k):
        p = storage.read(project.path('training','development','t5','protocols',k,'protocol.json'))
        if storage.digest(p)!=k or p['cutoff']!=STOP or p['scope']!='development' or p['fit'] or p['formal_test']:
            raise ValueError('Invalid development identity')
        return p
    parent = read(BASE)
    if (read(AUDIT)['parent']!=BASE or pipeline.CONFIG['development_end_exclusive']!=STOP or
            storage.file_hash(base.__file__)!=parent['implementation']):
        raise ValueError('Parent changed')
    modules = [inputs, base.value, account, base.t5_reconstruct, base.t5_execution_supply,
               base.t5_history_minutes, base.t5_history_daily, base.t5_replay, base.t5_data,
               base.t5_history_build, base.t3_backtest_rules, base.t5_sector_oof, base.t3_backtest_delivery]
    if parent['sources']!={m.__name__:storage.file_hash(m.__file__) for m in modules}:
        raise ValueError('Wrong source version')
    src = safe_child(project.data,'T5','reconstruction',BASE,'v4')
    baseline = base.verify(src,BASE)
    path = safe_child(project.data,'T5','price-source',NEW,'manifest.json')
    spec = dict(stage='T5-V4-expanded-historical-positions',scope='development',parent=BASE,
                audit=AUDIT,cutoff=STOP,fit=False,formal_test=False,execution_admission=False,
                raw=NEW,raw_digest=storage.file_hash(path),archives=anchors.archives(project.data),
                code=storage.file_hash(__file__),sources={m.__name__:storage.file_hash(m.__file__)
                for m in (anchors,hz,extra,refresh)},t3=refresh.binding(project,parent['t3_plan']),
                cohort='Unchanged candidate, one sleeve per positive nomination, same capacity and taxes',
                clock='Historical execution proxy only. Archived minute start + 2 min. Prior completed closes only.',
                tiers='Native raw, Tiingo USD archives, unadjusted Finnhub matching day open, separately flagged prior unity proxy (2 witnessed opens and closes in 63 days, continuous neutral share class and valid membership). Never transform volume or infer execution from adjusted ratios.',
                gates='USD day open within 0.5 percent of first traded minute. Separate entry, prior, decision and terminal provenance. No retrospective full-session selection.',
                renewal='T3 entry score to day 5, latest unexpired same-stock same-sector OOF thereafter. Retain negative forecasts, all gaps, no extension carry-forward.',
                comparisons='Primary five-tier H2, hold and scheduled exit, H1/H3 cash contrasts, direct versus proxy support. Coverage only.')
    key=storage.digest(spec)
    folder=project.path('training','development','t5','protocols',key)
    storage.publish(folder,lambda temp:storage.write(temp/'protocol.json',spec))
    if storage.digest(storage.read(folder/'protocol.json'))!=key:
        raise ValueError('Protocol changed')
    return parent,spec,key,baseline


def renew(row, current):
    at = row['at']
    if current and not (current['asset']==row['asset'] and current['sector']==row['sector'] and
                        current['decision_at']<current['available_at']<=at<current['end_at']<STOP):
        raise ValueError('Unusable T3 score')
    row['t3_current'] = current
    if row['age']<=5:
        row['stock_oof'] = row['t3_at_entry']
        row['stock_source'] = 'origin'
        return
    row['stock_oof'] = None
    row['stock_source'] = 'missing'
    if current and current['decision_at']>row['t3_origin']:
        row['stock_oof'] = current['prediction']
        row['stock_source'] = 'renewal'
        row['feature_gaps'].remove('T3_seed_expired')


def _prepare(project,parent,spec):
    ref = parent['calendar']
    sessions,succ = base.t5_data._calendar(base.t5_data.shared_calendar_parts(
        project.data,ref['shared_calendar'],STOP),ref['source_identity'])
    counts = Counter()
    found = inputs.nominations(project,parent,succ,counts)
    if sum(map(len,found.values())) + counts['outside_t5_calendar']!=counts['positive_nominations']:
        raise ValueError('Wrong nomination count')
    t2=base.t5_sector_oof.load(project,parent['t12_plan'],expected_run=parent['sector_run'])
    t3=refresh.load(project,parent['t3_plan'],found,expected=spec['t3'])
    raw=anchors.raw_panel(project,spec['archives'],found,extra.records(project,NEW))
    if spec['raw_digest']!=storage.file_hash(safe_child(project.data,'T5','price-source',NEW,'manifest.json')):
        raise ValueError('Changed daily supplement')
    prices=anchors.panel(project.data,parent,found)
    sources=inputs.minute_sources(project.data,parent,found)
    args=[]
    for a,v in sorted(found.items(),key=lambda x:(-len(x[1]),x[0])):
        rows = [x for (asset,sector),ls in t3.index.items() if a==asset for x in ls]
        args.append((a,v,prices[a],raw[a],sources[a],rows))
    return (parent,sessions,succ,t2),args,counts


def _init(env):
    global ENV
    ENV=env


def _publish_asset(temp, key, task, pilot=False):
    t0=time.monotonic()
    parent,sessions,succ,t2=ENV
    a,noms,prices,raw,sources,scores=task
    t3=refresh.Panel(scores)
    dates=sorted(sessions)
    ix={d:i for i,d in enumerate(dates)}
    clocks=defaultdict(list)
    nxt={}
    for d,at,end,gap in base.clock_pairs(sessions,succ):
        clocks[d].append((at,end,gap))
        nxt[at]=None if gap else end
    following=dict(zip(nxt,list(nxt)[1:]))
    settlement=base.settlement_clocks(sessions)
    counts,gaps,used=Counter(),Counter(),{}
    env=(parent,dates,ix,sessions,clocks,settlement,t2,counts)
    chron=(dates,ix,sessions,settlement)
    needed=set()
    for ori,d,_,_ in noms:
        needed.update(dates[ix[d]:ix[d]+8])
        needed.add(ori[:10])
    px,route,tape,daily=anchors.project_asset(pipeline.LAYOUT.data,sessions,prices,raw,sources,a,needed,used,counts)
    idx={d:v[0] for d,v in route.items()}
    def origin(d):
        return idx.get(d,'no_confirmed_membership_or_day')
    active,book,holding=None,None,None
    writers={}
    days,holders,grouped=set(),set(),Counter()
    def put(name,record):
        if writers:
            writers[name].write(storage.encode(record)+b'\n')
    def emit(name,row):
        nonlocal active,book,holding
        if name=='holdings':
            holding=row
            row['entry_source']=origin(row['entry_session'])
            row['prior_source']=origin(row['nomination_at'][:10])
            counts['candidate.'+row['entry_source']]+=1
            if not row['reason']:
                counts['filled.'+row['entry_source']]+=1
                book=account.Account(parent['starting_cash'])
                for e in row['events']:
                    book.apply(e)
                if book.positions[a]!=Decimal(row['shares']) or book.basis[a]!=Decimal(row['basis']):
                    raise ValueError('Opening mismatch')
        elif name=='reviews':
            active=row
            at=datetime.fromisoformat(row['at'])
            current=t3.lookup(at,a,row['sector'])
            renew(row,current)
            row['review_source']=origin(row['at'][:10])
            gaps.update(row['feature_gaps'])
            if row['age']>5:
                counts['extension.'+row['stock_source']]+=1
                if row['stock_oof'] is not None and row['stock_oof']<=0:
                    counts['extension_nonpositive']+=1
        elif name=='labels':
            if active['sample']!=row['sample'] or active['holding']!=row['holding']:
                raise ValueError('Misaligned review')
            at=datetime.fromisoformat(row['at'])
            end=nxt[at]
            if row.get('pair_usd') is not None:
                if not row['at']<row['terminal']<=row['available_at']<STOP:
                    raise ValueError('Not mature')
                row['terminal_source']=origin(str(end.date()))
                seq=(holding['prior_source'],holding['entry_source'],active['review_source'],row['terminal_source'])
                row['endpoint_tier']=('prior_unit' if 'prior_unit_proxy' in seq else
                    'finnhub' if 'finnhub_proxy' in seq else 'direct' if all(v in TAGS for v in seq) else 'unknown')
                if row['endpoint_tier']=='unknown':
                    raise ValueError('Missing endpoint source')
                if row['five_ready']:
                    if active['feature_gaps'] or active['stock_oof'] is None:
                        raise ValueError('Incorrect eligibility')
                    days.add(active['at'][:10])
                    holders.add(active['holding'])
                    grouped[active['sector']]+=1
                    counts['ready.'+active['phase']]+=1
                    counts['ready_fixed']+=int(row['fixed_comparable'])
                    counts['ready_source.'+row['endpoint_tier']]+=1
                    counts['ready_entry.'+holding['entry_source']]+=1
            contrast=hz.supplementary(active,row,book,chron,tape,px,following.get(at),end)
            for h in ('H1','H2','H3'):
                val=contrast.get(h,{})
                if 'paired_reference' in val or 'contrast_usd' in val:
                    counts[h+'_paired']+=1
                    if not active['feature_gaps']:
                        counts[h+'_paired_inputs']+=1
                        if val.get('path'):
                            counts[h+'_paired_path_inputs']+=1
            put('horizons',contrast)
        put(name,row)
    with contextlib.ExitStack() as stack:
        if temp:
            for name in NAMES:
                writers[name]=stack.enter_context(gzip.GzipFile(filename=str(temp/(name+'.jsonl.gz')),
                                            mode='wb',compresslevel=2,mtime=0))
        for nom in noms:
            base._cohort(env,a,nom,px,tape,daily,key,emit)
            if pilot and counts['filled_holdings']>=3:
                break
    if counts['paired']!=counts['H2_paired'] or counts['five_ready']!=counts['H2_paired_inputs']:
        raise ValueError('Unsupported labels')
    result=dict(protocol=key,asset=a,counts=dict(counts),gaps=dict(gaps),ready_days=sorted(days),
                ready_holdings=len(holders),by_sector=dict(grouped),seconds=round(time.monotonic()-t0,2))
    if temp:
        storage.write(temp/'evidence.json',dict(archives=used,anchors={d:route[d] for d in needed if d in route},
            minute_proof={d:z[2] for d,z in tape.items() if d in needed}))
        result['files']={f.name:storage.file_hash(f) for f in temp.iterdir() if f.is_file()}
        storage.write(temp/'receipt.json',result)
    return result


def _shard(key,task):
    a=task[0]
    dest=safe_child(pipeline.LAYOUT.data,'T5','reconstruction',key,'v4','assets',a)
    storage.publish(dest,lambda tmp:_publish_asset(tmp,key,task))
    r=storage.read(dest/'receipt.json')
    if (r['asset']!=a or r['protocol']!=key or set(r['files'])!={n+'.jsonl.gz' for n in NAMES}|{'evidence.json'}
            or any(storage.file_hash(safe_child(dest,n))!=s for n,s in r['files'].items())):
        raise ValueError('Unverified asset')
    return r


def run(project,workers,pilot):
    meter=JobMeter()
    parent,spec,key,prior=register(project)
    print('protocol',key,flush=True)
    folder=safe_child(project.data,'T5','reconstruction',key,'v4')
    env,args,counts=_prepare(project,parent,spec)
    if counts['positive_nominations']!=prior['counts']['positive_nominations']:
        raise ValueError('Cohort drift')
    _init(env)
    if pilot:
        for task in args:
            r=_publish_asset(None,key,task,True)
            if r['counts'].get('filled_holdings'):
                print('pilot',task[0],r['counts'],meter.snapshot(),flush=True)
                return
        raise ValueError('No working pilot')
    by_sector,gaps=Counter(),Counter()
    days,assets=set(),{}
    support=Counter()
    with contextlib.ExitStack() as ctx:
        if workers==1:
            results=(_shard(key,x) for x in args)
        else:
            pool=ctx.enter_context(ProcessPoolExecutor(max_workers=workers,initializer=_init,initargs=(env,)))
            jobs=[pool.submit(_shard,key,x) for x in args]
            results=(x.result() for x in jobs)
        for item in results:
            a=item['asset']
            assets[a]=storage.digest(item)
            c=item['counts']
            counts.update(c)
            by_sector.update(item['by_sector'])
            gaps.update(item['gaps'])
            days.update(item['ready_days'])
            support['ready_holdings']+=item['ready_holdings']
            for part in ('filled_holdings','five_ready','ready.extension_probe','ready_source.direct'):
                support[part+'_assets']+=int(c.get(part,0)>0)
            if len(assets)%8==0 or len(assets)==1:
                print('checked',len(assets),counts['filled_holdings'],counts['five_ready'],flush=True)
    c=counts
    if (c['positive_nominations']!=c['outside_t5_calendar']+c['filled_holdings']+
            sum(v for k,v in c.items() if k.startswith('entry_gap.')) or
            c['reviews']!=c['paired']+sum(v for k,v in c.items() if k.startswith('label_gap.')) or
            c['reviews']!=c['t2_linked']+c['t2_missing'] or len(assets)!=len(args) or
            c['five_ready']!=sum(by_sector.values())):
        raise ValueError('Incomplete delivery')
    result=dict(protocol=key,parent=BASE,counts=dict(c),features_missing=dict(gaps),support=dict(support),
                by_sector=dict(by_sector),assets=assets,ready_dates=len(days),first=min(days),last=max(days),
                training_started=False,formal_test=False,historical_proxy=True)
    release=folder/'manifest.json'
    if not release.exists():
        storage.atomic_write(release,result)
    if storage.read(release)!=result:
        raise ValueError('Release mismatch')
    dest=project.path('results','development','t5','preparation',key)
    storage.publish(dest,lambda tmp:storage.write(tmp/'coverage.json',dict(result,resources=meter.snapshot())))
    check=storage.read(dest/'coverage.json')
    resources=check.pop('resources')
    if check!=result:
        raise ValueError('Resource receipt mismatch')
    print('complete',dict(support),dict(c),dict(by_sector),resources)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=(1,2,3),default=1)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    run(pipeline.LAYOUT,args.workers,args.pilot)
