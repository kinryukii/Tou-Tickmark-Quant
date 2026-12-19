"""Extend T3 to the earliest verified roster. No change to the inherited 2019+ delivery."""
from collections import Counter,defaultdict
from datetime import date,datetime,timedelta
import csv
import hashlib
import json
import math

from . import (data,storage,study,t3_expanded_input as ext,t3_history as history,t3_sector_plan as plan,
               t3_sector_inputs as inputs,t3_long_inputs as li)
from .layout import safe_child
from .resources import JobMeter
from tools import t3_early_identity as identity, t3_sector_membership as source

NAME='early-verified-daily-v1'
LOWER='2013-01-01'
RULES=dict(li.PLAN,design=NAME,stage='historical extension only; no estimates',
           earliest='2013Q2 first verified 13F, no inference from prior holdings-only archives',
           coverage='all disclosed names sampled by rank; last verified ETF portfolio up to publication of replacement, 183 day expiry',
           first_two='2013Q2 and 2013Q3 adjusted within-segment ratios only; Dolt split archive not yet covering those quarters',
           source='Yahoo verified equal CUSIP executing and holding, full session, no unresolved cash or split crossings',
           cutoff_exclusive=li.END,clock='regular New York hours proven by quarter calendar and SPY, decision close plus five minutes')
FILES=('美股日线/日线.parquet','公司行动/来源覆盖.csv','公司行动/完整候选.csv','公司行动/行情日期标注.csv',
       '美股分钟线/分钟覆盖_交易日.csv')


def bind(layout,b,key):
    li.digest_key(key)
    evidence=identity.verify(layout,key)
    if storage.digest(identity.identity(layout))!=key:
        raise ValueError('Changed evidence sources')
    _,m=history._manifest(layout.data,li.END)
    _,current=li.verified(layout,b)
    parts={}
    for year in range(2013,2020):
        for number in range(1,5):
            q=f'{year}Q{number}'
            if not '2013Q2'<=q<='2019Q2':
                continue
            p=safe_child(layout.data,'历史扩展',q)
            files=[safe_child(p,*s.split('/')) for s in FILES]
            lo,hi=ext._bounds(files[0],'date')
            if not LOWER<=lo<=hi<'2020-01-01':
                raise ValueError('Bad daily quarter')
            parts[q]=dict(first=lo,last=hi,files=[ext._stamp(layout.data,path) for path in files],
                          roster=storage.file_hash(safe_child(layout.data,'13F名单','历史申报依据',q,'名册核验回执.json')))
    return dict(protocol=RULES,source=storage.digest(b),evidence=key,evidence_hash=storage.digest(evidence),
                before=min(current['calendar']),native=m['etf'],quarters=parts,comparison_AB='same_fold_en8_tree8',
                code=[storage.file_hash(f) for f in (__file__,history.__file__,source.__file__,
                                                    ext.__file__,inputs.__file__)])


def calendar(layout,binding):
    times={}
    for q,v in binding['quarters'].items():
        path=safe_child(layout.data,v['files'][4]['path'])
        with path.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                d,n=row['date'],int(row['scheduled_minutes'])
                if (row['quarter']!=q or not LOWER<=d<binding['before'] or n not in (210,390) or
                        times.setdefault(d,n)!=n):
                    raise ValueError('Inconsistent trading minutes '+q)
    # Cross-check all early trading days against independent, physically bounded SPY sessions.
    spy=safe_child(layout.data,'美股日线','ETF','tiingo-adj-open-close','SPY.parquet')
    lo,hi=ext._bounds(spy,'session')
    if hi>=li.END:
        raise ValueError('Unbounded index calendar')
    checks={str(r['session'])[:10] for r in ext._batches(spy,'session',['session'],min(times),max(times))}
    if checks!=set(times):
        raise ValueError('Quarter and independent trading calendar disagree '+str(sorted(checks^set(times))[:3]))
    result={}
    for d,n in sorted(times.items()):
        op=datetime.fromisoformat(source.local_time(d,9,30))
        cl=op+timedelta(minutes=n)
        result[d]=tuple(data._stamp(v.isoformat()) for v in (op,cl,cl+timedelta(minutes=5)))
    # A short overlap on the frozen calendar is needed only to compute the last five-session labels.
    _,manifest=history._manifest(layout.data,li.END)
    for name,digest in manifest['calendar']:
        if not name.split('/')[-1].startswith('2019-'):
            continue
        f=safe_child(layout.data,name)
        if storage.file_hash(f)!=digest:
            raise ValueError('Calendar mismatch')
        for r in identity.readcsv(f):
            d=r['session']
            if not '2019-01-01'<=d<'2020-01-01':
                raise ValueError('Unexpected historical date')
            clock=tuple(data._stamp(r[k]) for k in ('open_at','close_at','decision_at'))
            if result.setdefault(d,clock)!=clock:
                raise ValueError('Early and current calendars conflict '+d)
    if not min(times)<binding['before']<max(result):
        raise ValueError('Missing transition calendar')
    return result


def at(schedules,day,clock):
    # A newer disclosed schedule clears the previous one even when a particular ID cannot be resolved.
    public=[v for v in schedules if v['reported_at']<=clock]
    if not public:
        return None
    last=max(public,key=lambda v:v['date'])
    if (last['known']>clock or (date.fromisoformat(day)-date.fromisoformat(last['date'])).days>
            identity.MAX_REPORT_AGE):
        return None
    return last


def roster(layout,binding,sessions):
    path=identity.folder(layout,binding['evidence'])
    schedules=storage.read(safe_child(path,'schedules.json'))
    rosters,_=source.load_rosters(layout.data,li.END)
    records=defaultdict(list)
    inventory={}
    active=Counter()
    for q,start,end,publication,assets,digest in rosters:
        if q not in binding['quarters']:
            continue
        days=[d for d in sorted(sessions) if d<binding['before'] and start<=sessions[d][0]<end]
        if not days or sorted(n for n in assets.values() if n<=200)!=list(range(1,201)):
            raise ValueError('Missing earlier roster '+q)
        inventory[q]=[len(days),digest]
        for d in days:
            clock=sessions[d][2]
            report=at(schedules,d,clock)
            visible=report['members'] if report else {}
            for a,rank in assets.items():
                if rank>plan.direction.TRAIN_RANK:
                    continue
                r=visible.get(a)
                sector=r['sector'] if r and r['known']<=clock and r['sector'] in plan.ACTIVE else None
                stamp=max(data._stamp(publication),data._stamp(start),r['known'] if sector else '')
                if stamp>clock:
                    raise ValueError('Historical roster not yet active')
                tag='|'.join([q,report['accession'] if report else '-',sector or '-'])
                old=records[a][-1] if records[a] else None
                if old and old['membership_id']==tag:
                    old['valid_to']=d
                else:
                    records[a].append(dict(valid_from=d,valid_to=d,published_at=stamp,membership_id=tag,
                                           rank=rank,trade_eligible=True,sector=sector,benchmark=sector))
                active[sector or 'outside_or_unconfirmed']+=1
    if set(inventory)!=set(binding['quarters']):
        raise ValueError('Missing early period')
    return records,dict(rosters=inventory,candidate_days=active)


def action_windows(q,coverage,candidates,marked,h):
    """Before the original reader's lower bound, reconcile quarter identity and all reported events.
    Exception for the two pre-archive split periods applies only to the same-source ratio projection.
    """
    if q=='2019Q2':
        return ext._actions(q,coverage,candidates,marked,'2020-01-01',h)
    cases=Counter()
    events=defaultdict(set)
    invalid=set()
    def receipts(path):
        for r in identity.readcsv(path):
            key=tuple(r[n] for n in ext.ACTION_KEY)
            if r['quarter']!=q or not LOWER<=key[2]<=key[3]<'2020-01-01':
                raise ValueError('Inconsistent historical corporate actions '+q)
            yield key,r
    for key,r in receipts(candidates):
        cases[key]+=1
        date_key=r['ex_or_effective_date']
        if not key[2]<=date_key<=key[3]:
            invalid.add(key)
        else:
            events[key].add(data._day(date_key))
    for key,r in receipts(marked):
        for d in (r['date'],r.get('correct_split_trading_date','')):
            if key[2]<=d<=key[3]:
                events[key].add(data._day(d))
    resolved=defaultdict(list)
    seen=set()
    for key,r in receipts(coverage):
        if key in seen:
            raise ValueError('Duplicate historical action window')
        seen.add(key)
        split=r['split_Dolt']
        verified=(split=='checked' or q in ('2013Q2','2013Q3') and split=='before_native_archive')
        if (verified and key not in invalid and r['Yahoo_actions']==r['dividend_Dolt']=='checked'
                and cases[key]==int(r['observed_candidates'])):
            resolved[key[:2]].append((key[2],key[3],events[key]))
            h.update(storage.encode([q,key,split,sorted(events[key])])+b'\n')
    if not set(cases)<=seen:
        raise ValueError('Unbound action candidates')
    return resolved


def quotes(layout,binding,sessions,records):
    price=history.PricePanel(sessions)
    audit=Counter()
    h=hashlib.sha256()
    for q,v in binding['quarters'].items():
        path,coverage,candidates,marked,_=[safe_child(layout.data,e['path']) for e in v['files']]
        checked=action_windows(q,coverage,candidates,marked,h)
        for row in ext._batches(path,'date',list(ext.PRICE_FIELDS),v['first'],v['last']):
            day=str(row['date'])[:10]
            asset=row['holding_cusip']
            if row['quarter']!=q or day not in sessions:
                raise ValueError('Wrong early date')
            if (asset not in records or row['traded_cusip']!=asset or
                    row['whole_day_membership_proven'] is not True):
                audit['identity_or_whole_day']+=1
                continue
            if (row['source'],row['price_basis'])!=('Yahoo Finance','vendor_split_adjusted'):
                audit['undocumented_basis']+=1
                continue
            evidence=[events for a,b,events in checked.get((asset,asset),()) if a<=day<=b]
            if len(evidence)!=1 or any(row[k] is None or not math.isfinite(row[k])
                                      for k in ('divCash','splitFactor')):
                audit['action_gap']+=1
                continue
            split=day in evidence[0] or row['divCash']!=0 or row['splitFactor']!=1
            audit['event_breaks']+=int(split)
            audit['early_ratio_days']+=int(q in ('2013Q2','2013Q3'))
            audit['admitted']+=1
            item=(asset,day,row['open'],row['close'],row['volume'],0,1,1,split)
            price.put(*item)
            h.update(storage.encode(item)+b'\n')
    for etf in plan.ACTIVE:
        daily,actions=binding['native'][etf]
        breaks=set()
        for source_spec,field,cols in ((actions,'ex_date',['ex_date','cash_per_share_usd','split_factor']),
                                       (daily,'session',['session','adj_open','adj_close'])):
            rel,digest=source_spec
            content=hashlib.sha256()
            for batch in history._parquet(safe_child(layout.data,rel),field,cols,li.END):
                content.update(batch.serialize())
                for r in batch.to_pylist():
                    d=str(r[field])[:10]
                    if d not in sessions:
                        continue
                    if field=='ex_date':
                        if r['cash_per_share_usd'] or r['split_factor'] not in (None,1):
                            breaks.add(d)
                    else:
                        price.put(etf,d,r['adj_open'],r['adj_close'],0,0,1,3,d in breaks)
            if content.hexdigest()!=digest:
                raise ValueError('Changed ETF history '+etf)
    price.finish()
    return price,dict(projection=h.hexdigest(),price_counts=price.counts,checks=audit)


def load(layout,b,binding):
    sessions=calendar(layout,binding)
    records,rosters=roster(layout,binding,sessions)
    prices,receipt=quotes(layout,binding,sessions,records)
    if storage.digest(bind(layout,b,binding['evidence']))!=storage.digest(binding):
        raise ValueError('Changed historical input')
    version=storage.digest([binding,rosters,receipt,sessions])
    meta=dict(schema=1,kind=NAME,version=version,first_decision=min(sessions),allow_empty_dates=True,
              last_decision=max(d for d in sessions if d<binding['before']))
    return (meta,li.END,sessions,records,prices),dict(cutoff=li.END,strict_admission=False,
                             version=version,**receipt,**rosters)


def folder(layout,binding):
    return li.path(layout,'training','historical-input',storage.digest(binding))


def run(layout,b,key):
    binding=bind(layout,b,key)
    dest=folder(layout,binding)
    meter=JobMeter()
    with study.track(li.scope(layout),'fit',binding) as trial:
        li.record(trial)
        def build(tmp):
            loaded,receipt=load(layout,b,binding)
            print('market',loaded[0]['first_decision'],loaded[0]['last_decision'],
                  receipt['candidate_days'],receipt['checks'],flush=True)
            inputs.assemble(binding,tmp,loaded,receipt)
        created=storage.publish(dest,build)
        m=inputs.verified(dest,binding)
        trial.result=dict(id=storage.digest(binding),dates=len(m['calendar']),new_fits=0,
             samples={s:[m['counts'].get(s,{}).get(k,0) for k in ('candidate','custom_mature','base34_mature','adapted32_mature')] for s in plan.ACTIVE},
             new_bytes=storage.tree_bytes(dest) if created else 0,resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
