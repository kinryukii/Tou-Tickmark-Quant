"""Auditable stock contribution and breadth, from the published matched T3 technology experiment only."""
import argparse
from collections import Counter, defaultdict
from datetime import date
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from . import (storage,pipeline,t3_cash_supply as cash,t3_long_bank as bank,t3_long_inputs as li,
               t3_long_fund_attribution as funds,t3_signal_study as parent)
from .layout import safe_child

PART='holdings-themes'
ARMS=('J','AB8','control')
RULES=dict(universe='original common nine-scorer pool before observing outcomes',sample=funds.same.RULES,
      reference='AB34 relative to AB8 and strength. Identify named contributors only after all nine picks are realized',
      returns='own return where available on both legs, otherwise relative. Same picks contribute zero. Divide by all paired days',
      signs='positive and negative stock contributions to gross difference, separate switching cost',
      support='count eligible asset-days, shared slate, picks and realized picks, not current ETF holdings',
      label='display only. Require exact native CUSIP on last eligible date of stock in group, no bridging names or dates')


def design(ctx):
    job=parent.design(ctx,'daily-themes')
    files=cash.source_metadata(ctx.layout.data)
    protocol=dict(job.spec['protocol'],design=li.NAME+'-'+parent.NAME+'-'+PART,method=RULES)
    spec=dict(job.spec,protocol=protocol,protocol_id=storage.digest(protocol),labels=storage.digest(files),
         code=job.spec['code']+[storage.file_hash(x.__file__) for x in
                 (cash,funds,funds.same,funds.read,funds.mt.cm)]+[storage.file_hash(__file__)])
    uid=storage.digest(dict(stage='evaluation',spec=spec))
    return SimpleNamespace(**dict(vars(job),part=PART,task='holdings',spec=spec,uid=uid,labels=files,
              engine=sys.modules[__name__],root=li.path(ctx.layout,'results',parent.NAME,PART,uid)))


def names(job,d):
    """One as-traded identifier on the actual last eligible day, never used for prediction."""
    wanted=defaultdict(set)
    for n in job.mapping:
        g=d.group(n)
        mask=funds.mt.eligible(d,g)
        latest={}
        for a,t in zip(g.asset[mask],g.day[mask],strict=True):
            latest[a]=max(t,latest.get(a,-1))
        for a,t in latest.items():
            wanted[d.days[t]].add(a)
    match=defaultdict(set)
    for rel,b in job.labels['files'].items():
        source=safe_child(job.layout.data,rel)
        lo,hi=cash.extension._bounds(source,'date')
        if (lo!=b['first'] or hi!=b['last'] or hi>=li.END or source.stat().st_size!=b['bytes'] or
            source.stat().st_mtime_ns!=b['modified']):
            raise ValueError('Native identity file changed')
        days=[t for t in wanted if lo<=t<=hi]
        if not days:
            continue
        assets=set().union(*(wanted[t] for t in days))
        table=pq.read_table(source,columns=['date','cusip','traded_cusip','traded_ticker'],
             filters=[('date','in',[date.fromisoformat(t) for t in days]),('cusip','in',sorted(assets))],use_threads=False)
        for r in table.to_pylist():
            day,a=str(r['date']),r['cusip']
            if a==r['traded_cusip'] and r['traded_ticker'] and a in wanted.get(day,()):
                match[day,a].add(r['traded_ticker'])
    return {k:next(iter(v)) for k,v in match.items() if len(v)==1}


def attribute(rows,panels,calendar,prior):
    arms=tuple('J' if a=='AB34' else 'control' if a=='rs20' else a for a in funds.same.ARMS)
    summary,paths,picks,valid=funds.mt.cm.compare(calendar,panels,arms,[('J','AB8'),('J','control')])
    if any(summary[v]!=prior[v] for v in ('paired','days','names','missing','first','last')):
        raise ValueError('Unreconciled shared candidates')
    for t,z in sorted(panels.items()):
        for r in z:
            rows[r['asset']]['shared']+=1
        for arm in ARMS:
            item=rows[picks[arm][t].asset]
            item['picks'][arm]+=1
            item['realized'][arm]+=int(t in valid)
    n=len(valid)
    summary['effects']={}
    for base,label in [('AB8','AB8'),('control','rs20')]:
        name='J-'+base
        old=prior['delta']['AB34-'+label]
        new=summary['delta'][name]
        for k in ('different','gross','normal','high'):
            x,y=new[k],old[k]
            if x!=y and (x is None or y is None or abs(x-y)>1.e-8):
                raise ValueError('Wrong reference return '+label)
        book=Counter()
        for event in paths[name]:
            t=event['date']
            if t not in valid:
                continue
            a,b=picks[base][t],picks['J'][t]
            if a.asset==b.asset:
                continue
            own=a.own is not None and b.own is not None
            before,after=(a.own,b.own) if own else (a.relative,b.relative)
            book[a.asset]-=before*10000/n
            book[b.asset]+=after*10000/n
        if n and abs(sum(book.values())-new['gross'])>1.e-8:
            raise ValueError('Stock contribution did not add back to the gross difference')
        for a,z in rows.items():
            z['gross'][label]=float(book[a]) if n else None
        summary['effects'][label]=dict(gross=new['gross'],high=new['high'],different=new['different'],
            cost_difference=new['gross']-new['high'] if n else None,
            positive=sum(v for v in book.values() if v>0) if n else None,
            negative=sum(v for v in book.values() if v<0) if n else None)
    del summary['delta']
    return summary


def evaluate(d,g,inputs,prior,tickers):
    raw=defaultdict(list)
    for i in np.flatnonzero(funds.mt.eligible(d,g)):
        raw[str(g.asset[i])].append(d.days[g.day[i]])
    rows={a:dict(asset=a,ticker=tickers.get((max(days),a)),first=min(days),last=max(days),
                eligible=len(days),shared=0,picks=dict.fromkeys(ARMS,0),realized=dict.fromkeys(ARMS,0),gross={})
          for a,days in sorted(raw.items())}
    panels=funds.panel(d,g,inputs)
    result=attribute(rows,panels,d.days,prior)
    for arm in ARMS:
        if sum(r['picks'][arm] for r in rows.values())!=result['days'] or (
            sum(r['realized'][arm] for r in rows.values())!=result['paired']):
            raise ValueError('Selected stocks do not sum to the paired days')
    if sum(r['shared'] for r in rows.values())!=result['names']:
        raise ValueError('Candidates do not sum to the original slate')
    counts=Counter(len(z) for z in panels.values())
    return dict(anchor=g.target,stats=result,roster=list(rows.values()),breadth={str(k):v for k,v in counts.items()})


def run(job,cohorts):
    inputs,root,receipt=funds.previous(job.layout,job.b,job.early)
    if storage.digest(receipt)!=job.proof['protocol']['source']['same-themes']:
        raise ValueError('Wrong original theme comparison')
    for item in inputs.values():
        parent.bind(job,item)
    payload=storage.read(safe_child(root,'evaluation.json'))
    if storage.digest(payload)!=receipt['metrics'] or set(payload['groups'])!=set(job.mapping):
        raise ValueError('Original nine-way attribution changed')
    d=bank.Bank(job.layout,job.b)
    symbols=names(job,d)
    for n in cohorts:
        yield n,evaluate(d,d.group(n),inputs,payload['groups'][n],symbols)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('run','verify'))
    for name in ('cash-supplement','industry','early','continuous-report','history-report'):
        p.add_argument('--'+name,type=li.digest_key,required=True)
    opts=p.parse_args(argv)
    return parent.execute(design(parent.inputs(pipeline.LAYOUT,opts)),opts.action=='verify')


if __name__=='__main__':
    main()
