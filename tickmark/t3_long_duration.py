"""Reconcile eligible dates against terminal receipts without adding different forecasts together."""
import gc
import numpy as np
import pyarrow.parquet as pq

from . import (t3_long_bank as bank,t3_long_features as features,t3_long_inputs as li,t3_long_read as read,
               t3_deep as deep,t3_sector_estimators as models,t3_sector_plan as plan,
               t3_review_bars as bars,storage)
from .layout import safe_child


def reconcile(name,tag,record,days,assets,dates,release):
    if len(assets)!=len(dates) or len(assets)!=len(release) or 'first' in record:
        raise ValueError('Mismatched support audit')
    summary,eligible=models.support(dates)
    if (any(summary[k]!=record[k] for k in ('rows','dates','multi')) or eligible!=record['qualified']
         or (str(max(release)) if len(dates) else None)!=record['latest']):
        raise ValueError('Different terminal support '+str((name,tag)))
    if len(dates) and (dates.min()<0 or dates.max()>=len(days) or max(release)>=li.END or
                       days[int(dates.max())]>=li.END):
        raise ValueError('Dates outside development period')
    def endpoints(ix):
        if len(ix)==0:
            return None,None,0
        return days[int(dates[ix].min())],days[int(dates[ix].max())],int(len(np.unique(assets[ix])))
    record['first'],record['last'],record['assets']=endpoints(np.arange(len(dates)))
    year=np.array([s[:4] for s in days])[dates]
    for y in sorted(set(year)):
        ix=np.flatnonzero(year==y)
        counts=models.support(dates[ix])[0]
        yield [name,tag,str(y),*endpoints(ix),counts['rows'],counts['dates'],counts['multi'],str(max(release[ix])),
                record['qualified']]


def annual(layout,b,ek,records):
    rows=[]
    calendars={}
    for tag in ('long','short'):
        d=deep.Extended(layout,b,deep.panels(layout,b,ek)) if tag=='long' else bank.Bank(layout,b)
        p=d.p
        calendars['sector' if tag=='long' else 'themes']=list(d.days)
        usable=p.fit_mask(len(d.days))
        for name in plan.ACTIVE:
            base=usable&(p.sector==p.code[name])
            for view in ('main','long') if name!=plan.SHORT else ('main',):
                group=base&p.joint if view=='long' else base
                kind=tag+'-'+view
                rows.extend(reconcile(name,kind,records[name,kind],d.days,d.asset[group],p.day[group],p.maturity[group]))
        if tag=='short':
            for name in sorted(d.groups['mapping']):
                g=d.leaf(name)
                for view in ('peer','enhanced','long'):
                    ids=bank.training(g,len(d.days),d.origin(len(d.days)),features.inputs(g,view))
                    if g.shadow[ids].any():
                        raise ValueError('Supplementary member in primary fit')
                    rows.extend(reconcile(name,view,records[name,view],d.days,g.asset[ids],g.day[ids],g.mature[ids]))
                del g
        del p,d
        gc.collect()
    if (not all('first' in v for v in records.values()) or
          sum(r[6] for r in rows)!=sum(r['rows'] for r in records.values())):
        raise ValueError('Annual training counts disagree')
    return rows,calendars


def minutes(entries,*,sector_only=False):
    rows=[]
    seen=set()
    for key,entry in entries.items():
        for part,batch in entry['references']:
            if not part.startswith('intraday-') or batch=='native':
                continue
            roots=entry['roots']
            for site,stats in sorted(entry['summary']['groups'].items()):
                name,slot=site.rsplit('_',1)
                if site in seen or int(slot) not in bars.SLOTS:
                    raise ValueError('Invalid minute sample group')
                seen.add(site)
                for kind,suffix in [('baseline',''),('correction','_minute')]:
                    if kind not in stats:
                        if kind=='correction' and name==plan.SHORT:
                            continue
                        raise ValueError('Missing training stage')
                    anchor=stats[kind]
                    group=read.checked_group(roots,key,site+suffix,expected=anchor['manifest'])
                    path=safe_child(roots['training'],site+suffix,'terminal','receipt.json')
                    receipt=storage.read(path)
                    if (storage.file_hash(path)!=group['folds'][-1]['receipt'] or receipt['fit']!=key or
                        not receipt['terminal'] or receipt['origin'][:10]!=li.END or receipt['fits']!=anchor['final']):
                        raise ValueError('Changed terminal review fold')
                    clock=9*60+30+int(slot)
                    fits=0
                    for field,counts in sorted(receipt['stats'].items()):
                        latest=counts.get('last')
                        if bool(counts['rows'])!=bool(latest) or latest and latest>=li.END:
                            raise ValueError('Invalid minute training maturity')
                        ready=all(counts[k]>=v for k,v in plan.MINIMUM.items())
                        n=0 if not ready else (5 if field=='daily' and name!=plan.SHORT else 1)
                        fits+=n
                        rows.append([name,int(slot),f'{clock//60:02d}:{clock%60:02d}',kind,field,counts['rows'],
                                counts['dates'],counts['multi'],latest,ready,n])
                    if fits!=receipt['fits']:
                        raise ValueError('Minute estimator counts disagree')
    if sector_only and seen!={s+'_'+str(k).zfill(3) for s in plan.ACTIVE for k in bars.SLOTS}:
        raise ValueError('Mismatch in repaired minute coverage')
    if not sector_only and len(seen)!=(len(plan.ACTIVE)+36)*len(bars.SLOTS):
        raise ValueError('Incomplete minute sample coverage')
    return rows


def dated_counts(data,registered):
    result={s:dict(days=set(),slots=set(),entry=0) for s in registered}
    for v in data:
        s,d,k=v['asset'],v['day'],v['slot']
        if (s not in result or not '2025-12-01'<=d<='2025-12-24' or k not in bars.SLOTS
                or (d,k) in result[s]['slots']):
            raise ValueError('Ambiguous December projection')
        result[s]['days'].add(d)
        result[s]['slots'].add((d,k))
        result[s]['entry']+=int(v['entry'] is not None)
    return {s:dict(openings=len(v['days']),slots=len(v['slots']),entries=v['entry']) for s,v in result.items()}


def dated(layout,b,ek,supplements):
    from . import t3_theme_review as theme
    feed=bars.hm.SOURCES.index('tiingo_consolidated')
    counts={}
    for batch in theme.BATCHES:
        spec,_,_,_=theme.inventory(layout,b,ek,batch)
        root,_=bars.verified(layout,spec)
        tab=pq.read_table(safe_child(root,'reviews.parquet'),columns=['asset','day','slot','entry'],
             filters=[('day','>=','2025-12-01'),('day','<=','2025-12-24'),('feed','=',feed)],use_threads=False)
        counts.update(dated_counts(tab.to_pylist(),spec['final']))
    if counts.keys()!={s for s,m in supplements.items() if m}:
        raise ValueError('Unexpected dated supply')
    return {s:dict(m,**counts[s]) if m else None for s,m in supplements.items()}
