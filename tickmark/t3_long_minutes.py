"""Minute review sample links for the long T3 development study. Never substitute a leaf ETF."""
from collections import Counter,defaultdict
from contextlib import closing
import json
import sqlite3
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from . import (data,labels,storage,study,t3_long_inputs as li,t3_sector_plan as sectors,
               t3_intraday as intraday,t3_history_minutes as history)
from .layout import safe_child
from .resources import JobMeter

STRINGS=('sample_id','asset','benchmark','decision_at','available_at','end_at','label_available_at',
         'features_available_at','missing_reason','label_missing_reason','prior_id','prior_clock')
SCHEMA=pa.schema([(k,pa.string()) for k in STRINGS]+[('rank',pa.int16()),('prior_rank',pa.int16()),
            ('score',pa.bool_()),('y',pa.float64()),('features',pa.list_(pa.float64()))])
MINUTE=dict(li.PLAN,stage='minute alignment projection, zero fits',minute_rules=history.RULE,
            target_review='at each 30-minute regular review open to session five close, own minus same sector',
            daily='previous confirmed disclosed sector and rank 1..200; prior 8 and 34, XLP short only',
            correction='residual tree on matured paired prior daily OOF only, same sample and timestamps',
            slot_step=30, reader_batch=8192)


def inventory(layout,b):
    files=history.inventory(layout.data,li.END)
    if not files or any(p[3]>=li.END for p in files):
        raise ValueError('Missing or out-of-range minutes')
    if any('moomoo' in str(p[0]).lower() for p in files):
        raise ValueError('Excluded source')
    spec=dict(protocol=MINUTE,input=storage.digest(b),inventory=history.version(layout.data,files),
              readers=[storage.file_hash(x) for x in (__file__,history.__file__,intraday.__file__,history.history.__file__)])
    return spec,files


def folder(layout,spec):
    return li.path(layout,'training','minutes',storage.digest(spec))


def align(row,prior,member,prev_clock):
    a,sector,clock=row['asset'],row['benchmark'],row['decision_at']
    if not (prev_clock<clock==row['available_at']<row['end_at']<li.END and
            member['published_at']<=clock and member['benchmark']==sector):
        raise ValueError('Invalid minute timing or sector')
    if row['y'] is not None and not row['end_at']<=row['label_available_at']<li.END:
        raise ValueError('Invalid minute label')
    if row['features'] is not None and not row['features_available_at']<=clock:
        raise ValueError('Future minute feature')
    eligible=(prior and prior['benchmark']==sector and 1<=prior['rank']<=sectors.direction.TRAIN_RANK
              and prior['published_at']<=prev_clock)
    score=bool(eligible and max(prior['rank'],member['rank'])<=sectors.direction.TRADE_RANK
               and prior['trade_eligible'] and member['trade_eligible'])
    if not eligible:
        row['missing_reason']='no_prior_same_industry_member'
    return dict(row,prior_id=f'T3|{a}|{prev_clock}|{sector}' if eligible else None,
                prior_clock=prev_clock,rank=member['rank'],prior_rank=prior['rank'] if eligible else None,
                score=score)


def sample(tmp,db,loaded,indices,admitted,slots,checkpoint):
    _,_,sessions,members,_=loaded
    days=sorted(sessions)
    previous={days[i]:sessions[days[i-1]][2] for i in indices}
    counts=defaultdict(Counter)
    by_slot={}
    for slot in slots:
        buffer=[]
        n=0
        eligible={}
        for i in indices:
            day=days[i]
            op,close=map(labels.timestamp,sessions[day][:2])
            stamp=op+slot*intraday.STEP
            if stamp>=close:
                continue
            names=[]
            for a in sorted(admitted.get(day,())):
                rec=data._membership(members[a],day,stamp.isoformat())
                if (rec and rec['benchmark'] in sectors.ACTIVE and
                        1<=rec['rank']<=sectors.direction.TRAIN_RANK):
                    names.append(a)
                else:
                    counts['archive_only']['no_current_active_membership']+=1
            eligible[day]=names
        with pq.ParquetWriter(tmp/f'slot_{slot}.parquet',SCHEMA,compression='zstd') as writer:
            for row in intraday._sample_panels(db,loaded,indices,slot,daily=False,admitted=eligible):
                sector=row['benchmark']
                if sector not in sectors.ACTIVE:
                    continue
                day=row['decision_at'][:10]
                records=members[row['asset']]
                member=data._membership(records,day,row['decision_at'])
                if not 1<=member['rank']<=sectors.direction.TRAIN_RANK:
                    continue
                prev=previous[day]
                prior=data._membership(records,day,prev)
                aligned=align(row,prior,member,prev)
                c=counts[sector]
                c['rows']+=1
                c['prior']+=int(bool(aligned['prior_id']))
                c['score']+=int(aligned['score'])
                c['complete']+=int(aligned['score'] and row['features'] is not None and row['y'] is not None)
                c[row['missing_reason'] or 'features']+=1
                c[row['label_missing_reason'] or 'labels']+=1
                buffer.append(aligned)
                n+=1
                if len(buffer)>=4096:
                    writer.write_table(pa.Table.from_pylist(buffer,schema=SCHEMA))
                    buffer.clear()
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer,schema=SCHEMA))
        by_slot[str(slot)]=n
        checkpoint(dict(stage='aligning',completed=by_slot))
    return counts,by_slot


def build(tmp,layout,b,files,spec,checkpoint):
    loaded,_=li.market(layout,b)
    m,cutoff,sessions,members,prices=loaded
    days=sorted(sessions)
    indices=range(days.index(m['first_decision'])+1,days.index(m['last_decision'])+1)
    slots=sorted({n for i in indices for n in range(30,(labels.timestamp(sessions[days[i]][1])
                         -labels.timestamp(sessions[days[i]][0]))//intraday.STEP,30)})
    # Only eligible intervals route file reads. The actual sampler resolves the full original revision history.
    routed={a:[r for r in records if r['benchmark'] in sectors.ACTIVE and
            1<=r['rank']<=sectors.direction.TRAIN_RANK] for a,records in members.items()}
    with tempfile.TemporaryDirectory(dir=tmp) as cache:
        with closing(sqlite3.connect(str(safe_child(cache,'review.sqlite3')))) as db:
            db.execute('PRAGMA temp_store=MEMORY')
            db.execute('PRAGMA cache_size=-98304')
            admitted,coverage,content=history.project(layout.data,db,files,(m,cutoff,sessions,routed,prices),
                        indices,MINUTE['reader_batch'],checkpoint=checkpoint,expanded=True)
            checkpoint(dict(stage='projected',coverage=coverage))
            print('projected',coverage['scanned_minute_files'],coverage['archive_supported_review_slots'],flush=True)
            counts,by_slot=sample(tmp,db,loaded,indices,admitted,slots,checkpoint)
    if history.version(layout.data,files)!=spec['inventory']:
        raise ValueError('Unstable archive')
    storage.write(tmp/'manifest.json',dict(id=storage.digest(spec),source=content,version=b['version'],
        archive=coverage,counts=counts,slots=by_slot,hashes={p.name:storage.file_hash(p) for p in tmp.iterdir()}))


def verified(layout,spec):
    f=folder(layout,spec)
    m=storage.read(safe_child(f,'manifest.json'))
    if (storage.digest(spec)!=m['id'] or set(m['hashes'])!={f'slot_{s}.parquet' for s in m['slots']}
            or any(storage.file_hash(safe_child(f,k))!=v for k,v in m['hashes'].items())):
        raise ValueError('Unverified minute projection')
    return f,m


def prepare(layout,b):
    spec,files=inventory(layout,b)
    f=folder(layout,spec)
    meter=JobMeter()
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        log=li.path(layout,'training','progress',f'minute-{trial.attempt}.json')
        def checkpoint(info):
            storage.atomic_write(log,dict(design=trial.key,progress=info,resources=meter.snapshot()))
        created=storage.publish(f,lambda tmp:build(tmp,layout,b,files,spec,checkpoint))
        _,m=verified(layout,spec)
        trial.result=dict(fit=trial.key,input=m['id'],manifest=storage.digest(m),slots=m['slots'],
            complete={k:v.get('complete',0) for k,v in m['counts'].items()},new_fits=0,
            new_bytes=storage.tree_bytes(f) if created else 0,resources=meter.snapshot())
        checkpoint(dict(stage='verified',key=m['id']))
        print(json.dumps(trial.result),flush=True)
        return trial.result
