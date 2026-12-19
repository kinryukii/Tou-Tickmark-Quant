"""A read-only supplemental T3 historical cash overlay, separate from every fitted research freeze."""
import argparse
from collections import Counter
from copy import copy
from datetime import date
from decimal import Decimal,InvalidOperation
import json
import math
import re
from urllib.parse import urljoin

import pyarrow.parquet as pq

from tickmark import (pipeline, storage, study, t3_cash_supply as cs, t3_cash_study as base,
                      t3_core_coverage as coverage)
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tools import t3_action_evidence as w, t3_foreign_cash as fx

NAME='core-cash-supplement-v1'
RULE=dict(target='T3',design=NAME,phase='supplemental_action_continuity',cutoff=cs.LIMIT,no_training=True,
          strict_admission=False,replace_original=False,
          issuer='Independent dated common-stock quarterly USD release and archived record date match. '
                 'Exact cash per traded share in the release, archived event and split-adjusted native Yahoo. '
                 'Preserve original status, never infer a pre-ex signal, no foreign settlement proxy.',
          availability='Only at the observed ex-session close. Earlier release must precede the ex-session. '
                       'Contiguous identical share basis and positive confirmed native prices. No split or existing link.',
          application='Historical development coverage only. No selection, optimization, test or account.')


def eligibility(r,e,x,clock):
    """The supplemental proof does not overwrite or simulate any native announcement flags."""
    p=x['witness']
    day=x['day']
    if (x['event']!=r['dividend_event_ids'] or x['event']!=e['event_id'] or not cs.EVENT.fullmatch(x['event'])
            or not r['cusip']==r['traded_cusip']==e['holding_cusip']==e['traded_cusip']==x['asset']
            or not r['traded_ticker']==x['ticker']==e['symbol'] or not str(r['date'])[:10]==day==e['ex_date']):
        return 'identity_or_date'
    if x['ticker'] not in w.ISSUERS or p.get('bridge') is False:
        return p.get('reason','unverified_ordinary_unit')
    if (not x['record'] or x['record']!=p['record'] or not day<=x['record']<cs.LIMIT
            or p['kind']!='quarterly_USD_per_common_share' or p['unit']!='USD/common'
            or e['payment_basis']!='per US-listed equity unit as reported' or e['currency']!='USD'
            or e['distribution_type'] not in ('regular_cash','cash_unspecified')):
        return 'different_record_currency_or_share_unit'
    if (p['public_bound']!=w.conservative(p['published']) or not p['published']<day
            or not p['public_bound']<clock<cs.LIMIT or day!=clock[:10]):
        return 'notice_clock'
    if (r['source']!='Yahoo Finance' or r['price_basis']!='vendor_split_adjusted'
            or r['full_session_within_disclosure_window'] is not True):
        return 'basis_or_session'
    if (r['splitFactor']!=1 or r['split_event_id'] or r['official_new_per_old'] not in (None,1)
            or r['split_day_status']!='no_split_observed_in_checked_sources'):
        return 'unverified_split_unit'
    if e['sec_accession'] and e['sec_accession']!=p.get('accession'):
        return 'different_filing'
    if r['dividend_verification_statuses']!=e['verification_status']:
        return 'multiple_event_status'
    try:
        cash=Decimal(str(r['divCash']))
        yahoo=json.loads(e['source_amounts_json'],parse_float=Decimal)['yahoo']
        if (not isinstance(yahoo,list) or not cash.is_finite() or cash<=0 or e['amounts_disagree']!='0'
                or not Decimal(p['amount'])==cash==Decimal(e['cash_per_share'])
                or {Decimal(str(v)) for v in yahoo}!={cash}):
            return 'amount_conflict'
    except (InvalidOperation,ValueError,TypeError,KeyError):
        return 'insufficient_amount_witness'
    return None


def adjacent(panel,r):
    asset,day=r['cusip'],str(r['date'])[:10]
    i=panel.index[day]
    p=panel.assets.get(asset)
    return bool(p is not None and i>0 and p[i,5]==p[i-1,5]==1 and p[i,8]==i
                and p[i,0]==r['open'] and p[i,1]==r['close'] and min(p[i,0],p[i,1],p[i-1,1])>0
                and p[i,3]==0 and p[i,4]==1)


def evidence(layout,key,manual):
    loc=w.catalog(layout,key)
    names=sorted(loc['issuers'])
    data={}
    bindings={}
    for t in names:
        it=loc['issuers'][t]
        if t in w.ISSUERS:
            path=w.dst(layout,key,t)
            rows=w.read(layout,key,t,it)
        else:
            path=fx.folder(layout,key,manual,t)
            rows=fx.read(layout,key,manual,t,it)
        bindings[t]=dict(path=path.relative_to(layout.data).as_posix(),sha256=storage.file_hash(path/'rows.json'),
                         manifest=storage.file_hash(path/'manifest.json'))
        for r in rows:
            if r['event'] in data:
                raise ValueError('Duplicate action in supplemental sources')
            data[r['event']]=r
    return loc,data,bindings


def early_link(layout,reference,key,loc):
    path=safe_child(layout.data,'T3','core-action-identity-v1',reference,'identity.json')
    r=storage.read(path)
    acc=r['accession']
    it=loc['issuers'][r['ticker']]
    subject=w.issuer.urls(it['cik'],acc)[0]
    reporter='/Archives/edgar/data/'+str(int(acc[:10]))+'/'+acc.replace('-','')+'/filing.txt'
    if (storage.digest(r)!=reference or r['locator']!=key or r['cutoff']!=cs.LIMIT
            or r['role']!='subject' or r['form']!='SC 13G' or r['unit']!='common_stock'
            or (r['asset'],r['cik'])!=(it['asset'],it['cik']) or r['accepted_et'][:10]>r['filed']
            or r['known']!=w.conservative(r['filed']) or r['index']!=subject or r['url']!=urljoin(subject,reporter)
            or not all(re.fullmatch('[a-f0-9]{64}',r[z]) for z in ('sha256','index_sha256'))):
        raise ValueError('Invalid early subject/registrant cross-reference')
    return r


def derive(layout,loc,records,panel,prior):
    meta,old=cs.verified(layout,loc['source'],with_rows=True)
    events,source=w.select(layout,loc,sorted(loc['issuers']))
    if set(events)!=set(records) or {e['event'] for e in old} & set(events):
        raise ValueError('Non-exhaustive or overlapping cash sources')
    rows={}
    for rel,b in meta['source']['files'].items():
        filters=[('date','>=',date.fromisoformat(b['first'])),('date','<',date.fromisoformat(cs.LIMIT)),
                 ('dividend_event_ids','in',list(events))]
        tab=pq.read_table(safe_child(layout.data,rel),columns=list(cs.NATIVE),filters=filters,use_threads=False)
        for r in tab.to_pylist():
            event=r['dividend_event_ids']
            if event in rows or event not in events:
                raise ValueError('Duplicate or unexpected native event')
            rows[event]=r
    if set(rows)!=set(events):
        raise ValueError('Missing native same-day price')
    decisions=[]
    accepted=[]
    for eid,x in sorted(records.items(),key=lambda kv:(kv[1]['day'],kv[1]['ticker'])):
        e,r=events[eid],rows[eid]
        day=x['day']
        p=x['witness']
        t=x['ticker']
        clock=panel.sessions[day][2]
        why=eligibility(r,e,x,clock)
        dated=[q for q in source[t] if q['known']<clock and q['asset']==x['asset'] and q['cik']==x['cik']]
        if not dated and t==prior['ticker'] and (x['asset'],x['cik'])==(prior['asset'],prior['cik']) and prior['known']<clock:
            dated=[prior]
        if not why and not dated:
            why='unavailable_prior_security_link'
        if not why and not adjacent(panel,r):
            why='not_adjacent_cash_boundary'
        label=why or 'verified_completed_session'
        receipt=dict(event=eid,asset=x['asset'],ticker=t,day=day,status=label,
                     archive_status=e['verification_status'],archive_type=e['distribution_type'],
                     archive_amount=e['cash_per_share'],native_cash=str(r['divCash']),
                     observed_at=clock,record=x['record'],evidence=storage.digest(x),
                     anchor=dated[-1]['accession'] if dated else None,
                     native_digest=storage.digest({k:str(r[k]) for k in cs.NATIVE}))
        decisions.append(receipt)
        if why:
            continue
        accepted.append(dict(asset=x['asset'],day=day,event=eid,ticker=t,
                      announced_at=max(p['public_bound'],dated[-1]['known']),available_at=clock,
                      cash=float(r['divCash']),source=p['source'],sec_accession=p.get('accession'),
                      proof=storage.digest(receipt)))
    if not accepted:
        raise ValueError('No verified supplemental bridge')
    return decisions,accepted


def bound_overlay(loaded,accepted):
    meta,cutoff,sessions,members,before=loaded
    if cutoff!=cs.LIMIT or max(sessions)>=cutoff:
        raise ValueError('Invalid development boundary')
    market=copy(before.prices)
    market.legacy=cs.repair(before.legacy,accepted)
    market.legacy.counts['confirmed_cash_boundaries']+=before.legacy.counts['confirmed_cash_boundaries']
    market.counts=market.legacy.counts+market.extension.counts
    overlay=copy(before)
    overlay.legacy=market.legacy
    overlay.prices=market
    if not all(math.isclose(market.legacy.assets[r['asset']][market.index[r['day']],3],r['cash'],
                            abs_tol=0,rel_tol=0) for r in accepted):
        raise ValueError('Overlay did not feed the price reader')
    version=storage.digest(dict(base=meta['version'],supplement=storage.digest(accepted)))
    return dict(meta,version=version),cutoff,sessions,members,overlay


def verified(layout,identity,against):
    folder=safe_child(layout.data,'T3',NAME,identity)
    m=storage.read(safe_child(folder,'manifest.json'))
    if (storage.digest(m['binding'])!=identity or m['binding']!=against or m['binding']['rule']!=RULE
            or m['strict_admission'] is not False):
        raise ValueError('Cash supplemental binding mismatch')
    out=[]
    for name in ('decisions','accepted'):
        file=safe_child(folder,name+'.json')
        if storage.file_hash(file)!=m['sha256'][name]:
            raise ValueError('Changed historical dividend proof')
        rows=storage.read(file)
        if storage.digest(rows)!=against[name]:
            raise ValueError('Changed action contents')
        out.append(rows)
    return out


def deliver(layout,key,manual,spec,loaded,reference):
    loc,inputs,bindings=evidence(layout,key,manual)
    if loc['source']!=spec['cash']:
        raise ValueError('Different underlying cash versions')
    prior=early_link(layout,reference,key,loc)
    decisions,accepted=derive(layout,loc,inputs,loaded[4].legacy,prior)
    binding=dict(rule=RULE,locator=key,manual=manual,reference=reference,original=loc['source'],base=loaded[0]['version'],
                 source=bindings,decisions=storage.digest(decisions),accepted=storage.digest(accepted))
    identity=storage.digest(binding)
    folder=safe_child(layout.data,'T3',NAME,identity)
    def build(work):
        storage.write(work/'decisions.json',decisions)
        storage.write(work/'accepted.json',accepted)
        hashes={name:storage.file_hash(work/(name+'.json')) for name in ('decisions','accepted')}
        storage.write(work/'manifest.json',dict(binding=binding,sha256=hashes,strict_admission=False,
                      code=storage.file_hash(__file__),total=len(decisions),accepted=len(accepted)))
    candidate=bound_overlay(loaded,accepted)
    coverage.check_links(loaded[4].legacy,candidate[4].legacy,len(accepted))
    new=storage.publish(folder,build)
    if verified(layout,identity,binding)!=[decisions,accepted]:
        raise ValueError('Unverified stored decisions')
    return candidate,identity,decisions,accepted,storage.tree_bytes(folder) if new else 0


def run(layout,key,manual,reference):
    meter=JobMeter()
    loc=w.catalog(layout,key)
    spec=base.source(layout,loc['source'])
    cfg=dict(protocol=RULE,locator=key,manual=manual,reference=reference,base=spec,
             code=[storage.file_hash(p) for p in (__file__,w.__file__,fx.__file__)])
    with study.track(layout.scope('training','development'),'fit',cfg) as trial:
        print('registered',trial.attempt,trial.key,flush=True)
        loaded,receipt,_=coverage.market(layout,spec)
        candidate,ident,decisions,accepted,size=deliver(layout,key,manual,spec,loaded,reference)
        stats=Counter(r['status'] for r in decisions)
        names=Counter(r['ticker'] for r in accepted)
        print('actions',ident,dict(stats),dict(names),flush=True)
        report=coverage.audit(layout,dict(spec,accepted=len(accepted)),loaded,candidate)
        output=layout.path('results','development','t3',NAME,ident)
        proof=dict(cash=ident,underlying=receipt['delivery_id'],supplement=candidate[0]['version'],
                   policy=RULE,actions=dict(stats),added=dict(names),coverage=report)
        new=storage.publish(output,lambda work:storage.write(work/'coverage.json',proof))
        if storage.digest(storage.read(output/'coverage.json'))!=storage.digest(proof):
            raise ValueError('Inconsistent coverage replay')
        trial.result=dict(new_fits=0,source=ident,status=dict(stats),accepted=dict(names),
                          output=str(output),coverage=storage.file_hash(output/'coverage.json'),
                          new_bytes=size+(storage.tree_bytes(output) if new else 0),resources=meter.snapshot())
        print('semiconductors',report['themes']['semiconductors'],'bytes',trial.result['new_bytes'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('locator')
    parser.add_argument('manual')
    parser.add_argument('early_identity')
    args=parser.parse_args()
    run(pipeline.LAYOUT,args.locator,args.manual,args.early_identity)
