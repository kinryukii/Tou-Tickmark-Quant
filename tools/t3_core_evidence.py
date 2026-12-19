"""Audit a historical sector-evidence overlay on the unchanged T3 13F/ETF sample. No estimation."""
import argparse
from collections import Counter,defaultdict
from datetime import date,timedelta
import json
import re

from tickmark import (data,pipeline,storage,study,t3_cash_study as base,t3_challenger,
                      t3_core_coverage as coverage,t3_peer_groups as policy,t3_peer_inputs as funds,
                      t3_sector_supply as supply)
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tools import (t3_core_issuers as issuer,t3_core_sources as src,t3_sector_schedule as schedules,
                   t3_action_links as cash)

NAME='core-industry-intervals-v1'
LIMIT=data.HARD_STOP
RULE=dict(target='T3',design=NAME,phase='evidence_only',cutoff=LIMIT,no_training=True,strict_admission=False,
          change_original=False,theme=policy.PLAN['primary'],parent=policy.PARENT,age=policy.MAX_REPORT_AGE,
          trade_rank=policy.PLAN['trade_rank'],train_rank=policy.PLAN['train_rank'],
          route='Only original unclassified rows with positive nonconflicting paired sector ETF holdings '
                'or independent published security-level schedule classification. Always preserve actual ETF. '
                'SIC, secondary technology and country ETFs do not confer sector membership. '
                'Candidate industry is informational only. Never set or rewrite frozen parent.',
          clock='New York following-day clock or later evidence. Replace entire filing on supersession. '
                'Unresolved latest entries do not inherit stale holdings. No look-through to future revisions.',
          observation='Only real pre-cutoff decisions. Prior 21 completed stock sessions, no labels. '
                      'Inclusive session intervals, map by disclosed membership and source revision.')
FAMILY={s.casefold():t for s,t in zip(schedules.SECTORS,
        ('XLC','XLY','XLP','XLE','XLF','XLV','XLI','XLK','XLB','XLRE','XLU'),strict=True)}


def supplement(layout):
    """Verify every additional original filing using both its signed projection and independent master index."""
    original=src.index.status(layout)
    index=src.index.lookup(layout,original)
    acc={}
    for y in src.ranges.YEARS:
        p=src.master_folder(layout,y)
        m=src.ranges.verified(p,src.index_key(),y)
        if m['archive']!=src.ranges.INDEX:
            raise ValueError('Unexpected master source')
        acc[y]=m['sha256']
        for r in storage.read(p/'rows.json'):
            if (r['accession'] in index or not r['filed'].startswith(y+'-') or r['filed']>=LIMIT
                    or r['cik'] not in src.EXTRA_CIKS or r['form'] not in src.index.FORMS):
                raise ValueError('Ambiguous or late filing')
            index[r['accession']]=r
    partitions={}
    docs=[]
    for q in src.archive.QUARTERS:
        p=src.archive.folder(layout,src.NAME,src.key(),q)
        m=src.ranges.verified(p,src.key(),q)
        lo,hi=src.ranges.bounds(q)
        rows=storage.read(p/'rows.json')
        if (m['archive']!=src.ranges.BASE or m['rows']!=len(rows)
                or any(not lo<=r['filed']<hi for r in rows)):
            raise ValueError('Invalid fund source or clock')
        docs.extend(rows)
        partitions[q]=m['sha256']
    policy.validate(docs,src.SERIES,LIMIT)
    review=funds.verify_clocks(docs,index)
    groups={'parents':sorted(src.VANGUARD),'technology':sorted(src.TECH),'country':sorted(src.COUNTRY)}
    names={x for fs in groups.values() for x in fs}
    starts={t:[min(r['report_date'] for r in docs if r['ticker']==t)] for t in names}
    return (policy.Book(docs,groups,starts),
            dict(parts=partitions,key=src.key(),master=src.index_key(),master_parts=acc,
                 preexisting_index=original,total=len(docs),blocked=review['blocked']))


def cohorts(layout):
    files,qs=src.broad.portfolio(layout.data,LIMIT)
    if set(src.archive.QUARTERS)-qs:
        raise ValueError('Unverified original coverage periods')
    events=[dict(ticker=r['ticker'],report_date=r['report_date'],published_at=r['published_at'],
                 accession=r['accession'],holdings=sorted(r['members']),unknown=r['unresolved_equity_count'])
            for r in files]
    starts={ticker:[min(r['report_date'] for r in events if r['ticker']==ticker)] for ticker in src.broad.PAIRS}
    return policy.Book(events,{'old':sorted(starts)},starts),dict(total=len(events),hash=storage.digest(events))


def disclosed(layout,choice):
    assets,proof,_,ident=schedules.setup(layout)
    alt,backup,_=schedules.alternate(layout,ident,choice,assets,proof)
    timeline=[]
    counts=Counter()
    rejected=[]
    for y in schedules.YEARS:
        for q,pair in schedules.year_entries(layout,y).items():
            r=schedules.read(layout,ident,q,pair)
            if q in alt and alt[q]['report_date']!=r['report_date']:
                raise ValueError('Supplemental period conflict')
            counts['periods']+=1
            merged={}
            for t,v in r['targets'].items():
                chosen=r
                if not v['line']:
                    rejected.append(dict(ticker=t,period=q,original=r['filing']['accession'],
                                         status=v['status'],replaced=False))
                    if q not in alt or not alt[q]['targets'].get(t,{}).get('line'):
                        continue
                    counts['alternate']+=1
                    chosen=alt[q]
                    v=chosen['targets'][t]
                    rejected[-1]['replaced']=True
                else:
                    counts['primary']+=1
                sec=v['security']
                if (v['asset']!=assets[t] or v['status']!='verified' or
                        schedules.match(t,assets[t],sec,proof)!=v['method'] or
                        schedules.reconcile(t,sec,[v['line']])!=v['line']):
                    raise ValueError('Mismatched issuer, shares, value or evidence')
                sector=FAMILY[v['line']['heading'].casefold()]
                late=max(data._stamp(v['known']),data._stamp(r['published_at']),data._stamp(chosen['published_at']))
                if late>=LIMIT or (v['method']=='filing_pair' and late<data._stamp(proof['published_at'])):
                    raise ValueError('Late or backdated foreign mapping')
                merged[t]=dict(known=late,asset=assets[t],period=q,sector=sector,method=v['method'],
                    industry=v['line']['industry'],holding=chosen['filing']['accession'],
                    schedule=(chosen['supplement'] or chosen['filing'])['accession'],
                    series=chosen['series'],report_date=chosen['report_date'])
            timeline.append(dict(period=q,report=r['report_date'],visible=data._stamp(r['published_at']),targets=merged))
    timeline.sort(key=lambda r:r['visible'])
    if len({r['report'] for r in timeline})!=len(timeline) or any(
            x['report']>=y['report'] for x,y in zip(timeline,timeline[1:])):
        raise ValueError('Unresolved series replacement')
    return assets,timeline,dict(primary=ident,alt=backup,selection=choice,crosswalk=proof['id'],
                    digest=storage.digest(timeline),counts=dict(counts),rejected=rejected)


def issuer_refs(layout,assets):
    original=issuer.issuer_rows(layout,sorted(assets))
    index={}
    receipt={}
    for t,rs in original.items():
        fold=issuer.folder(layout,rs)
        docs=issuer.verify(fold,rs)
        if not docs or any(r['asset']!=assets[t] for r in docs):
            raise ValueError('Different issuer or security in SIC evidence')
        index[t]=sorted(docs,key=lambda r:(r['known'],r['accession']))
        receipt[t]=dict(key=fold.name,sha256=storage.file_hash(fold/'rows.json'),rows=len(docs),
                        first=docs[0]['filed'],last=docs[-1]['filed'],codes=sorted({x['sic'] for x in docs}))
    return index,receipt


def schedule_at(timeline,t,day,clock):
    active=next((r for r in reversed(timeline) if r['visible']<=clock),None)
    if not active or (date.fromisoformat(day)-date.fromisoformat(active['report'])).days>policy.MAX_REPORT_AGE:
        return None
    row=active['targets'].get(t)
    if not row or row['known']>clock:
        return None
    return row


def resolve(a,base_hits,added_hits,schedule):
    """Only explicit classifications count. Keep exact benchmark tickers separate from sector family."""
    hit=set(base_hits)|set(added_hits)
    state,etf,_=src.broad.classify(a,{a:hit})
    families={src.broad.SECTOR[t] for t in hit}
    if schedule:
        families.add(schedule['sector'])
    if state in ('invalid_13f_cusip','cross_sector_conflict') or len(families)>1:
        return 'conflict',None,None
    if not families:
        return 'unresolved',None,None
    grade='paired_and_schedule' if etf and schedule else 'paired' if etf else 'schedule'
    return grade,next(iter(families)),etf or None


def evidence_asof(asset,name,day,clock,old,added,profiles,timeline):
    broad=old['old']
    prior=broad['members'].get(asset,())
    extra=added['parents']['members'].get(asset,())
    schedule=schedule_at(timeline,name,day,clock)
    grade,family,actual=resolve(asset,prior,extra,schedule)
    sic=next((x for x in reversed(profiles[name]) if x['known']<=clock),None)
    witness={t:table['sources'][t] for table in (broad,added['parents']) for t in table['members'].get(asset,())}
    corroborating={t:added['technology']['sources'][t] for t in added['technology']['members'].get(asset,())}
    return dict(ticker=name,asset=asset,grade=grade,sector_family=family,actual_sector_etf=actual,
                filings=witness,schedule=schedule,corroborating=corroborating,
                issuer={k:sic[k] for k in ('cik','accession','sic','known','filed')} if sic else None)


def append_interval(index,session,day,clock,entry):
    """Close an interval whenever the identity, roster, publication or source version changes."""
    if index and index[-1]['last_session']==session-1 and index[-1]['evidence']==entry:
        index[-1].update(last=day,through=clock,last_session=session)
    else:
        index.append(dict(first=day,last=day,asof=clock,through=clock,
                          first_session=session,last_session=session,evidence=entry))


def replay(layout,spec,loaded,original,added,assets,profiles,timeline,reference):
    meta,limit,sessions,_,prices=loaded
    if limit!=LIMIT:
        raise ValueError('New boundary')
    _,gaps,_=supply.disclosed_universe(layout.data,loaded,RULE['train_rank'],RULE['trade_rank'])
    unresolved={(r['asset'],r['membership_id']):r['status'] for r in gaps}
    daybook,_,_=funds.fund_book(layout,spec['membership'])
    select=t3_challenger._member_items(loaded)
    days=sorted(d for d in sessions if meta['first_decision']<=d<=meta['last_decision'])
    intervals=defaultdict(list)
    counters=defaultdict(Counter)
    annual=defaultdict(Counter)
    raw=[]
    by_asset={v:k for k,v in assets.items()}
    for i,d in enumerate(days):
        clk=sessions[d][2]
        if not d<=clk<LIMIT:
            raise ValueError('Inadmissible session')
        roster=funds.roster_at(select,d,clk)
        peers=daybook.at(d,clk)[RULE['theme']]['members']
        before=original.at(d,clk)
        new=added.at(d,clk)
        shared=roster.keys()&peers.keys()
        cohort={a for a in shared if roster[a]['benchmark']==policy.PARENT and roster[a]['rank']<=RULE['trade_rank']}
        j=prices.index[d]
        def missing(a):
            return policy.stats(prices,a,prices.days,j,clk)[1]
        usable=sum(missing(a) is None for a in cohort)
        adjust=Counter()
        for a,t in sorted(by_asset.items()):
            row=roster.get(a)
            e=evidence_asof(a,t,d,clk,before,new,profiles,timeline)
            state=None
            if row:
                state='single_sector' if row['benchmark'] else unresolved[a,row['membership_id']]
            e.update(original_status=state,original_parent=(row['benchmark'] or None) if row else None,
                     membership=row['membership_id'] if row else None,rank=row['rank'] if row else None,
                     peer_filings=list(peers.get(a,())))
            append_interval(intervals[t],i,d,clk,e)
            if a not in shared:
                continue
            ok=row['rank']<=RULE['trade_rank']
            gap=missing(a)
            support=e['sector_family']==policy.PARENT and e['grade'] in ('paired','paired_and_schedule','schedule')
            pending=state=='unclassified' and ok
            verified=pending and support
            potential=verified and gap is None
            c=counters[t]
            c.update(dict(shared=1,unclassified=int(state=='unclassified'),in_rank=int(pending),
                          evidence=int(verified),with_history=int(potential)))
            if pending and not support:
                c['unconfirmed']+=1
            if verified:
                c[e['grade']]+=1
                adjust['confirmed']+=1
            if potential:
                adjust['usable']+=1
            if pending or d==days[-1]:
                raw.append(dict(ticker=t,day=d,source_interval=intervals[t][-1]['first'],rank=row['rank'],
                                original=state,eligible_evidence=verified,history_gap=gap,would_add=potential))
        daycount=dict(sessions=1,original=len(cohort),usable=usable,original_two=int(usable>=2),
                      extra=adjust['confirmed'],extra_usable=adjust['usable'],review_two=int(usable+adjust['usable']>=2))
        annual[d[:4]].update(daycount)
        annual['all'].update(daycount)
        if i==len(days)-1:
            final=dict(day=d,**daycount,details=[r for r in raw if r['day']==d])
    prior=reference['coverage']
    for y,stats in annual.items():
        compare=prior['themes'][RULE['theme']] if y=='all' else prior['primary_by_year'][y]
        if any(stats[k]!=compare[f] for k,f in (('sessions','sessions'),('original','eligible'),
                                                 ('usable','after'),('original_two','two_after'))):
            raise ValueError('Original semiconductor coverage changed '+y)
    if (not final or len(assets)!=len(intervals) or not annual['all']['extra_usable']
            or sum(x['with_history'] for x in counters.values())!=annual['all']['extra_usable']):
        raise ValueError('Missing industry coverage or overlap')
    return dict(intervals),dict(summary=dict(counters),annual=dict(annual),last=final),raw


def verify_intervals(rows,sessions):
    for t,values in rows.items():
        prev=-1
        for x in values:
            e=x['evidence']
            if (e['ticker']!=t or x['first_session']!=prev+1 or x['last_session']<x['first_session']
                    or not x['first']<=x['asof']<=x['through']<LIMIT or x['last']!=x['through'][:10]
                    or e['schedule'] and e['schedule']['known']>x['asof']
                    or e['issuer'] and e['issuer']['known']>x['asof']):
                raise ValueError('Invalid interval or future information')
            prev=x['last_session']
        if prev+1!=sessions:
            raise ValueError('Missing historical decision coverage')


def save(layout,source,intervals,summary,details):
    binding=dict(source=source,rule=RULE,intervals=storage.digest(intervals))
    key=storage.digest(binding)
    dest=safe_child(layout.data,'T3',NAME,key)
    def publish(work):
        storage.write(work/'intervals.json',intervals)
        storage.write(work/'manifest.json',dict(id=key,binding=binding,strict_admission=False,
                      sha256=storage.file_hash(work/'intervals.json'),implementation=storage.file_hash(__file__)))
    created=storage.publish(dest,publish)
    m=storage.read(dest/'manifest.json')
    rows=storage.read(dest/'intervals.json')
    if (storage.digest(m['binding'])!=key or m['id']!=key or m['strict_admission'] is not False
            or m['sha256']!=storage.file_hash(dest/'intervals.json') or rows!=intervals):
        raise ValueError('Invalid evidence publication')
    verify_intervals(rows,summary['annual']['all']['sessions'])
    output=layout.path('results','development','t3',NAME,key)
    report=dict(id=key,source=source,rule=RULE,**summary,rows=storage.digest(details))
    def result(work):
        storage.write(work/'coverage.json',report)
        storage.write(work/'review_rows.json',details)
    first=storage.publish(output,result)
    if (storage.digest(storage.read(output/'coverage.json'))!=storage.digest(report)
            or storage.read(output/'review_rows.json')!=details):
        raise ValueError('Inconsistent same-sample evidence')
    return key,(storage.tree_bytes(dest) if created else 0)+(storage.tree_bytes(output) if first else 0)


def run(layout,cash_key,alt_id):
    meter=JobMeter()
    if any(not re.fullmatch('[a-f0-9]{64}',s) for s in (cash_key,alt_id)) or LIMIT!=pipeline.CUTOFF:
        raise ValueError('Unexpected source identity or research clock')
    entry=safe_child(layout.data,'T3',cash.NAME,cash_key,'manifest.json')
    binding=storage.read(entry)['binding']
    if storage.digest(binding)!=cash_key:
        raise ValueError('Cash receipt changed')
    alt_src=safe_child(layout.data,'T3',schedules.ALT_NAME,alt_id)
    parts=sorted(p.name for p in alt_src.iterdir() if re.fullmatch('20[12][0-9]Q[1-4]',p.name) and p.name<'2026Q1')
    choice=storage.read(safe_child(alt_src,parts[0],'manifest.json'))['selection']
    if sorted(choice)!=parts:
        raise ValueError('Unresolved supplemental period')
    code=[storage.file_hash(p) for p in (__file__,schedules.__file__,cash.__file__,issuer.__file__,src.__file__)]
    spec=base.source(layout,binding['original'])
    cfg=dict(protocol=RULE,cash=cash_key,history=spec,alt=alt_id,code=code)
    with study.track(layout.scope('training','development'),'fit',cfg) as trial:
        print('registered',trial.attempt,trial.key,flush=True)
        assets,timeline,checked=disclosed(layout,choice)
        if checked['alt']!=alt_id:
            raise ValueError('Unbound supplemental schedule')
        profiles,receipts=issuer_refs(layout,assets)
        old,oldproof=cohorts(layout)
        added,checks=supplement(layout)
        print('base',oldproof['total'],'additional',checks['total'],'blocked',len(checks['blocked']),
              'schedules',checked['counts'],flush=True)
        original,_,_=coverage.market(layout,spec)
        loaded,actual,_,_,_=cash.deliver(layout,binding['locator'],binding['manual'],spec,original,binding['reference'])
        reference=storage.read(layout.path('results','development','t3',cash.NAME,actual)/'coverage.json')
        if actual!=cash_key or reference['cash']!=cash_key or reference['supplement']!=loaded[0]['version']:
            raise ValueError('Incompatible cash overlay')
        source=dict(original=oldproof,filings=checks,independent=checked,issuer=receipts,
                    reference=cash_key,universe=spec['membership'],version=loaded[0]['version'])
        rows,summary,details=replay(layout,spec,loaded,old,added,assets,profiles,timeline,reference)
        verify_intervals(rows,summary['annual']['all']['sessions'])
        key,new=save(layout,source,rows,summary,details)
        trial.result=dict(new_fits=0,new_bytes=new,evidence=key,counts=summary['annual']['all'],
                          last=summary['last']['day'],resources=meter.snapshot())
        print('result',key,new,summary['annual']['all'],flush=True)
        print('last',summary['last']['day'],summary['last']['extra_usable'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cash')
    p.add_argument('alternate')
    cli=p.parse_args()
    run(pipeline.LAYOUT,cli.cash,cli.alternate)
