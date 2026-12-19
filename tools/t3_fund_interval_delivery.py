"""Retrieve the remaining dated input in two disjoint calendar windows under the same provider quota.

The DATA key identifies the requested logical span. The actual request parameters, response
hashes, coverage, and any failure are recorded per page. No simulated whole-span response hash.
"""
from datetime import date,datetime,timedelta,timezone
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from tickmark import storage,study,t3_long_inputs as li
from tools import t3_fund_december as dec,t3_fund_partitions as releases

SYMBOL='IGV'
MID='2025-12-12'
MODE='two ordered UTC intervals, one attempt per interval, stop on provider throttle, never fill a gap'


def windows(logical):
    if storage.digest(logical)!=storage.digest(dec.design(SYMBOL)):
        raise ValueError('Wrong historical source or dates')
    p=logical['params']
    first,last=p['startDate'],p['endDate']
    if not first<=MID<last<li.END:
        raise ValueError('Invalid historical interval split')
    next_day=(date.fromisoformat(MID)+timedelta(days=1)).isoformat()
    return [dict(logical,params=dict(p,startDate=a,endDate=b)) for a,b in [(first,MID),(next_day,last)]]


def page(data,request):
    half=request['params']
    for r in data:
        t=datetime.fromisoformat(r['date'].replace('Z','+00:00'))
        if t.tzinfo is None or not half['startDate']<=t.astimezone(timezone.utc).date().isoformat()<=half['endDate']:
            raise ValueError('Response outside its individual dated request')
    return dec.parse(data,request)


def collect(layout,logical):
    parts=[]
    events=[]
    for request in windows(logical):
        try:
            digest,data=dec.fetch(layout,request)
        except RuntimeError as error:
            kind={'Provider did not supply minute bars: provider_rate_limit':'provider_rate_limit',
                  'Provider status http_429':'http_429'}.get(str(error))
            if kind is None:
                raise
            events.append(dict(request=request,status=kind))
            break
        table=page(data,request)
        events.append(dict(request=request,status='ok',response_sha256=li.digest_key(digest),
                           received=len(data),rows=len(table),first=pc.min(table['session']).as_py(),
                           last=pc.max(table['session']).as_py()))
        parts.append(table)
    return events,parts


def deliver(layout):
    logical=dec.design(SYMBOL)
    dest=dec.folder(layout,logical)
    spec=dict(protocol=dec.RULES,adjustment=MODE,previous=storage.file_hash(releases.__file__),
              logical=logical,requests=windows(logical),implementation=storage.file_hash(__file__))
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        used,prior=releases.verified(layout,'later')
        events=[]
        added=0
        if SYMBOL not in used:
            if prior['absent']!=[SYMBOL]:
                raise ValueError('Not the documented single missing archive')
            with dec.budget.session_lock(layout.data) as allowed:
                if not allowed:
                    raise RuntimeError('Shared provider queue is busy')
                events,parts=collect(layout,logical)
            if parts:
                bars=pa.concat_tables(parts)
                if len(bars)!=sum(r.get('rows',0) for r in events) or pc.count_distinct(bars['ts']).as_py()!=len(bars):
                    raise ValueError('Overlapping or lost intervals')
                def publish(tmp):
                    target=tmp/'bars.parquet'
                    pq.write_table(bars,target,compression='zstd')
                    storage.write(tmp/'manifest.json',dict(source=logical,transfer=spec,requests=events,
                        response=[r['response_sha256'] for r in events if r['status']=='ok'],
                        received=sum(r.get('received',0) for r in events),rows=len(bars),
                        first=pc.min(bars['session']).as_py(),last=pc.max(bars['session']).as_py(),
                        sha256=storage.file_hash(target)))
                if storage.publish(dest,publish):
                    added=storage.tree_bytes(dest)
                _,m=dec.verified(layout,SYMBOL)
                if storage.digest(m.get('requests'))!=storage.digest(events):
                    raise ValueError('Different transfer receipts')
        used,now=releases.verified(layout,'later')
        m=used.get(SYMBOL,(None,{}))[1]
        trial.result=dict(logical=storage.digest(logical),prior=storage.digest(prior),current=storage.digest(now),
             status=[r['status'] for r in events],absent=now['absent'],first=m.get('first'),last=m.get('last'),
             rows=m.get('rows',0),new_bytes=added,new_fits=0)
        print(trial.result,flush=True)
        return trial.result
