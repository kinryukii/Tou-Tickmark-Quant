"""Review eligibility and causal intraday features, shared by all T3 horizons."""
from collections import Counter
from datetime import timedelta
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import (data,labels,storage,study,t3_review_bars as bars,t3_long_inputs as li,
               t3_long_bank as bank,t3_early_market as early,t3_sector_plan as plan)
from .layout import safe_child
from .resources import JobMeter

NAME='review-clocks'
RULES=dict(bars.RULES,design=NAME,
     alignment='same code and same parent in force at previous close and at review, no backfill by date of filing',
     feed='current day observed cumulative shares divided by positive previous-session shares, same feed only',
     decision='daily features frozen at previous decision, intraday features through the previous completed bar',
     priority='intraday feature source chosen without observing the execution bar; label selected separately',
     review='half-hour at and after 10:00 in New York until strictly before actual close',
     trade='both ranks top 150 for OOF, original top 200 for fit; confirmed broad only')
SCHEMA=pa.schema([('asset',pa.string()),('day',pa.string()),('path',pa.float64()),('entry',pa.float64()),
           ('volume_path',pa.float64()),('relvol',pa.float64()),('last_path',pa.float64()),
           ('last_relvol',pa.float64()),('coverage',pa.float64()),('lag',pa.int16()),
           ('volume_feed',pa.int8()),('entry_feed',pa.int8())])


def design(layout,b,ek,part):
    spec,_,dirs,meta=bars.spec_for(layout,b,ek,part)
    source,m=bars.verified(layout,spec)
    params=dict(protocol=RULES,part=part,bars=m['id'],source=m['sha256'],input=meta['id'],
                implementations=[storage.file_hash(p) for p in (__file__,data.__file__,bars.__file__)])
    return params,source,m,dirs,meta


def folder(layout,spec):
    return li.path(layout,'training',NAME,spec['part'],storage.digest(spec))


def membership_intervals(history,day,bench,opened,n):
    # Each bit reflects only versions known by that review. Recompute when a newer filing becomes visible.
    fit=trade=0
    usable={}
    events=sorted({s for r in history for s in (r['published_at'],r.get('valid_until_at'))
                         if s and s.startswith(day)})
    for j,k in enumerate(range(30,n,30)):
        t=(opened+timedelta(minutes=k)).isoformat()
        i=sum(v<=t for v in events)
        if i not in usable:
            r=data._membership(history,day,t)
            if r and r['published_at']>t:
                raise ValueError('Future member')
            usable[i]=r
        rec=usable[i]
        if rec and rec['benchmark']==bench and 1<=rec['rank']<=plan.direction.TRAIN_RANK:
            fit|=1<<j
            if rec['trade_eligible'] and rec['rank']<=plan.direction.TRADE_RANK:
                trade|=1<<j
    return fit,trade


def membership(layout,b,ek,tmp,dirs,meta,hours):
    binding=early.bind(layout,b,ek)
    early_members,_=early.roster(layout,binding,early.calendar(layout,binding))
    loaded,_=li.market(layout,b)
    current=loaded[3]
    del loaded
    dest=tmp/'eligible.parquet'
    total=Counter()
    schema=pa.schema([('sample_id',pa.string()),('fit',pa.uint16()),('trade',pa.uint16())])
    with pq.ParquetWriter(dest,schema,compression='zstd') as writer:
        for f in dirs:
            for batch in pq.ParquetFile(f/'panel.parquet').iter_batches(columns=[
                      'sample_id','asset','available_at','decision_at','benchmark'],batch_size=8192,use_threads=False):
                out=[]
                for r in batch.to_pylist():
                    d,day=r['decision_at'][:10],r['available_at'][:10]
                    prior=early_members if d<meta['first_native'] else current
                    live=early_members if day<meta['first_native'] else current
                    a,sector=r['asset'],r['benchmark']
                    rec=data._membership(prior[a],d,r['decision_at'])
                    if not rec or rec['benchmark']!=sector or not 1<=rec['rank']<=plan.direction.TRAIN_RANK:
                        raise ValueError('Unconfirmed original sector')
                    op=labels.timestamp(r['available_at'])
                    n=hours[day]
                    fit,trade=membership_intervals(live.get(a,()),day,sector,op,n)
                    if not rec['trade_eligible'] or rec['rank']>plan.direction.TRADE_RANK:
                        trade=0
                    total['sample_days']+=1
                    total['fit_reviews']+=fit.bit_count()
                    total['trade_reviews']+=trade.bit_count()
                    out.append(dict(sample_id=r['sample_id'],fit=fit,trade=trade))
                writer.write_table(pa.Table.from_pylist(out,schema=schema))
    return total


def combine(rows,prev,extra=False):
    # Collate all feeds by historical name and session. Never use a future quote to choose a feature.
    streams={}
    items={}
    for row in rows:
        a,d,s,c,v,price,vol,cum,n,age,ratio=row
        p=(a,d)
        if p not in items:
            items[p]=[None]*10
        z=items[p]
        if z[0] is None:
            z[0]=price
        if z[1] is None and ratio is not None:
            z[1]=ratio
            z[9]=c
        if extra:
            continue
        streams.setdefault((a,d,c),(cum,n,vol))
        old=streams.get((a,prev.get(d),c))
        if not old:
            continue
        if z[2] is None and old[0]>0:
            z[2],z[3]=price,cum/old[0]-1
            z[6],z[7],z[8]=min(n,old[1])/s,age,c
        if z[4] is None and vol is not None and old[2] is not None and old[2]>0:
            z[4],z[5]=price,vol/old[2]-1
    return items


def process(source,slot,calendar,extra):
    r=pq.read_table(source/'reviews.parquet',filters=[('slot','=',slot)],use_threads=False)
    # Primary ordering is date. Primary public supplement on a tie is syncster.
    ix=np.lexsort((np.asarray(r['choice']),-np.asarray(r['feed']) if extra else np.asarray(r['feed']),
                   r['day'].to_numpy()))
    t=r.take(pa.array(ix))
    del ix,r
    prev=dict(zip(calendar[1:],calendar[:-1],strict=True))
    raw=(col.to_pylist() for col in t.columns)
    items=combine(zip(*raw,strict=True),prev,extra)
    tab=pa.Table.from_arrays([pa.array(x,type=field.type) for x,field in zip(
           zip(*((a,d,*v) for (a,d),v in items.items()),strict=True),SCHEMA,strict=True)],schema=SCHEMA) if items else pa.Table.from_pylist([],schema=SCHEMA)
    n=len(tab)
    return tab,dict(rows=n,entry=n-tab['entry'].null_count,volume=n-tab['relvol'].null_count,
                         previous_minute=n-tab['last_relvol'].null_count)


def verified(layout,spec):
    folder_=folder(layout,spec)
    m=storage.read(safe_child(folder_,'manifest.json'))
    expected={f'r{k}.parquet' for k in bars.SLOTS}
    if spec['part']=='shared':
        expected.add('eligible.parquet')
    if (storage.digest(spec)!=m['id'] or m['part']!=spec['part'] or set(m['files'])!=expected
            or any(storage.file_hash(safe_child(folder_,f))!=v for f,v in m['files'].items())):
        raise ValueError('Review link checksum')
    return folder_,m


def run(layout,b,ek,part,verify=False):
    meter=JobMeter()
    spec,source,m,dirs,meta=design(layout,b,ek,part)
    dest=folder(layout,spec)
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        def write(tmp):
            eligible=membership(layout,b,ek,tmp,dirs,meta,m['calendar']) if part=='shared' else {}
            stats={}
            for slot in bars.SLOTS:
                table,stats[slot]=process(source,slot,sorted(set(m['calendar'])|set(meta['calendar'])),part!='shared')
                pq.write_table(table,tmp/f'r{slot}.parquet',compression='zstd')
                if slot in (30,180,360):
                    print(slot,stats[slot],round(meter.snapshot()['elapsed_s']),flush=True)
                del table
            storage.write(tmp/'manifest.json',dict(id=storage.digest(spec),part=part,spec=spec,stats=stats,
               calendar=m['calendar'],eligible=eligible,files={p.name:storage.file_hash(p) for p in tmp.iterdir()}))
        added=not verify and storage.publish(dest,write)
        _,report=verified(layout,spec)
        trial.result=dict(key=trial.key,id=report['id'],part=part,summary=storage.digest(report),
               eligibility=report['eligible'],new_fits=0,new_bytes=storage.tree_bytes(dest) if added else 0,
               resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
