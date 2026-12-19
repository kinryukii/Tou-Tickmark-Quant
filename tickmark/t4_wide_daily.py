"""PIT industry and lagged T3 features for intraday timing. Never request a T3 label."""
from collections import Counter,defaultdict
from datetime import timedelta
import gc
import hashlib
import math

import pyarrow as pa
import pyarrow.parquet as pq

from . import (data,storage,labels,t3_long_inputs as li,t3_early_market as early,
               t3_history as history,t3_challenger,t3_direction_features as features,t4_wide as w)
from .layout import safe_child
from .resources import JobMeter

SCHEMA=pa.schema([(k,pa.string()) for k in ('day','asset','quarter','sector','published','prior_at','reason','basis')]
    +[('supplement',pa.bool_()),('rank',pa.int16()),('legacy',pa.list_(pa.float64())),('x34',pa.list_(pa.float64()))])
CODE=('t4_wide_daily','t3_long_inputs','t3_early_market','t3_history','t3_expanded_input','t3_core_coverage',
      't3_direction_features','t3_challenger','data','t3_sector_supply','t3_cash_supply')


def spec():
    prior,b,e=w.historical()
    return w.register('PIT roster and prior features only; no fits or T3 targets',
        dict(early=w.EARLY,recent=w.RECENT,prior=prior),CODE,
        first=e['protocol']['earliest'],sectors=w.SECTORS,
        history='retain raw volume for legacy only if as-traded; same-segment ratios; no labels',
        correction='normalize UTC membership interval endpoints, include calendar transition and separately flag verified prior-close technology supplements',
        early='all publicly resolved sectors from the same verified historical schedules, 183-day expiry',
        extra_readers=[storage.file_hash(v.__file__) for v in (li.cash,early.identity,early.source)])


def extra_funds(binding,sessions,prices):
    # Early T3 restricted its seven-sector contest. T4 needs the other ETF proxies as well.
    extra=history.PricePanel(sessions)
    for fund in sorted(set(w.SECTORS)-set(early.plan.ACTIVE)):
        quotes,actions=binding['native'][fund]
        breaks=set()
        for source,key,cols in ((actions,'ex_date',['ex_date','cash_per_share_usd','split_factor']),
                                 (quotes,'session',['session','adj_open','adj_close'])):
            part,expected=source
            digest=hashlib.sha256()
            for batch in history._parquet(safe_child(w.LAYOUT.data,part),key,cols,w.END):
                digest.update(batch.serialize())
                for r in batch.to_pylist():
                    day=str(r[key])[:10]
                    if day not in sessions:
                        continue
                    if key=='session':
                        extra.put(fund,day,r['adj_open'],r['adj_close'],0,0,1,3,day in breaks)
                    elif r['cash_per_share_usd'] or r['split_factor'] not in (None,1):
                        breaks.add(day)
            if digest.hexdigest()!=expected:
                raise ValueError('Changed early ETF '+fund)
    extra.finish()
    if set(extra.assets)&set(prices.assets):
        raise ValueError('Duplicate early ETF')
    prices.assets.update(extra.assets)


def applicable(prior,sector,day,first):
    if prior is None:
        return None,'no_prior_member'
    if prior['decision_at']>=first or prior['decision_at'][:10]>=day:
        raise ValueError('Unreleased daily input')
    if sector!=prior['benchmark']:
        return None,'industry_transition'
    if not sector:
        return None,'unclassified'
    x=prior['enhanced_features']
    if x is None:
        return None,prior['missing_reason'] or 'unavailable_daily'
    if len(x)!=34 or not all(map(math.isfinite,x)) or prior['enhanced_features_available_at']>=first:
        raise ValueError('Invalid lagged features')
    return x,''


def _project(loaded,first_day,stop,writer,calendar,counts,meter,schedules=None,extra=None):
    m,limit,sessions,members,prices=loaded
    if max(sessions)>=w.END or limit!=w.END:
        raise ValueError('Wrong daily clock')
    select=t3_challenger._member_items(loaded)
    days=sorted(sessions)
    buffer=[]
    prev={}
    prev_day=None
    def rows():
        nonlocal prev_day
        for i,day in enumerate(days):
            if day<first_day or day>=stop:
                continue
            op,close,clock=sessions[day]
            opened=labels.timestamp(op)
            duration=int((labels.timestamp(close)-opened).total_seconds()//60)
            if not op<close<clock<w.END or duration not in (210,390) or day in calendar:
                raise ValueError('Bad or duplicate trading day')
            first=(opened+timedelta(minutes=60)).isoformat()
            calendar[day]=[op,close,clock]
            if i%100==0:
                w.guard(meter)
            early_first=early.at(schedules,day,first) if schedules else None
            early_clock=early.at(schedules,day,clock) if schedules else None
            for a,records in select(day):
                intraday=data._membership(records,day,first)
                eod=data._membership(records,day,clock)
                if intraday and 1<=intraday['rank']<=200:
                    sector=intraday['benchmark']
                    stamp=intraday['published_at']
                    add=False
                    proof=extra.get((prev_day,a)) if extra else None
                    if not sector and proof and proof['membership']==intraday['membership_id'] and proof['rank']==intraday['rank']:
                        sector=li.peers.PARENT
                        stamp=max(stamp,sessions[prev_day][2])
                        add=True
                    if schedules:
                        known=early_first['members'].get(a) if early_first else None
                        sector=known['sector'] if known and known['known']<=first else None
                        if sector:
                            stamp=max(stamp,known['known'])
                    if stamp>first or (sector and sector not in w.SECTORS):
                        raise ValueError('Ineligible intraday assignment')
                    old=prev.get(a)
                    if old and old['decision_at'][:10]!=prev_day:
                        old=None
                    x,reason=applicable(old,sector,day,first)
                    daily=None
                    basis=None
                    if prev_day:
                        try:
                            raw=data._asof(prices,a,prev_day,sessions[prev_day][2])
                            if raw['published_at']>=first:
                                raise ValueError('Future daily price')
                            basis=raw['price_basis']
                            if basis=='as_traded':
                                daily=[raw['close']/raw['open']-1,math.log1p(raw['volume'])]
                        except LookupError:
                            pass
                    s=sector or 'unknown'
                    c=counts[s]
                    c['plans']+=1
                    c['trade']+=int(intraday['rank']<=150)
                    c['x34']+=int(x is not None)
                    c['trade34']+=int(intraday['rank']<=150 and x is not None)
                    c['legacy']+=int(daily is not None)
                    c['supplement']+=int(add)
                    if reason:
                        c['missing.'+reason.split(':')[0]]+=1
                    buffer.append(dict(day=day,asset=a,quarter=intraday['membership_id'].split('|')[0],
                        rank=intraday['rank'],sector=s,published=stamp,prior_at=sessions[prev_day][2] if prev_day else None,
                        reason=reason.split(':')[0],basis=basis,supplement=add,legacy=daily,x34=x))
                    if len(buffer)>=8192:
                        writer.write_table(pa.Table.from_pylist(buffer,schema=SCHEMA))
                        buffer.clear()
                if not eod or not 1<=eod['rank']<=200:
                    continue
                sec=eod['benchmark']
                if not sec and extra and (day,a) in extra and extra[day,a]['membership']==eod['membership_id']:
                    sec=li.peers.PARENT
                if schedules:
                    r=early_clock['members'].get(a) if early_clock else None
                    sec=r['sector'] if r and r['known']<=clock else None
                if not sec:
                    continue
                values=release=None
                fail=''
                try:
                    values,_,release=data._features(prices,a,sec,days,i,clock)
                except LookupError as err:
                    fail=str(err)
                yield dict(asset=a,decision_at=clock,benchmark=sec,features=values,features_available_at=release,
                           missing_reason=fail)
            prev_day=day
    for row in features._context_rows(rows(),prices,sessions,limit):
        prev[row['asset']]=row
    if buffer:
        writer.write_table(pa.Table.from_pylist(buffer,schema=SCHEMA))


def build(tmp,ident,meter):
    _,b,e=w.historical()
    counts=defaultdict(Counter)
    calendar={}
    with pq.ParquetWriter(tmp/'prior.parquet',SCHEMA,compression='zstd') as writer:
        loaded,rece=early.load(w.LAYOUT,b,e)
        t=storage.read(safe_child(early.identity.folder(w.LAYOUT,e['evidence']),'schedules.json'))
        # Equal instants expressed with and without .000000 sort differently as text.
        normalized={d:(labels.timestamp(c[0]).isoformat(timespec='microseconds'),*c[1:]) for d,c in loaded[2].items()}
        members,audit=early.roster(w.LAYOUT,e,normalized)
        loaded=(*loaded[:3],members,loaded[4])
        extra_funds(e,loaded[2],loaded[4])
        trans=max(r['valid_to'] for seq in members.values() for r in seq)
        _project(loaded,loaded[0]['first_decision'],trans+'T',writer,calendar,counts,meter,t)
        w.emit('early',sessions=len(calendar),resources=meter.snapshot())
        del loaded,t
        gc.collect()
        loaded,recn=li.market(w.LAYOUT,b)
        if loaded[0]['first_decision']!=e['before']:
            raise ValueError('Unexpected calendar transition')
        _,ref=li.verified(w.LAYOUT,b)
        evidence=li.evidence_rows(w.LAYOUT,b,ref['calendar'])
        start=min(d for d in loaded[2] if d>trans)
        if start>e['before']:
            raise ValueError('Gap in historical schedule')
        _project(loaded,start,w.END,writer,calendar,counts,meter,extra=evidence)
    totals=Counter()
    for v in counts.values():
        totals.update(v)
    w.seal(tmp,ident,calendar=calendar,counts=counts,deliveries=[rece['version'],recn['delivery_id']],
           coverage=dict(first=min(calendar),last=max(calendar),sessions=len(calendar),
                         classified=totals['plans']-counts['unknown']['plans'],
                         **{k:totals[k] for k in ('plans','trade','x34','trade34','legacy','supplement')}))


def source():
    key=storage.digest(spec())
    folder=w.path('training','daily',key)
    return folder,w.verify(folder,key)


def main():
    meter=JobMeter()
    reg=spec()
    return w.publish(reg,'daily',lambda tmp,key:build(tmp,key,meter),meter)


if __name__=='__main__':
    main()
