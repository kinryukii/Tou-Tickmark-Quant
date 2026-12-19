"""Date-bounded replacement of the rejected mixed-UTC month. Isolated from frozen daily and sector inputs."""
from datetime import datetime,timezone
import hashlib
import json
import math
import os

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from tickmark import storage,study,t3_long_inputs as li,t3_peer_groups as policy
from tickmark.layout import safe_child
from tools import t3_fund_minutes as funds,t3_fund_blocks as blocks,t8_tiingo_quota as budget

NAME='december-utc'
MONTH='2025-12'
RULES=dict(target='T3',design=li.NAME+'-'+NAME,cutoff_exclusive=li.END,source='tiingo_consolidated',
           session='UTC minute-starts only. RTH, no filling, no after-hours, no sample or timestamp on or after cutoff.',
           fallback='when the entire named December archive is physically mixed. No data from mixed groups.',
           symbols=sorted(policy.ANCHORS.values()),delivery='no live availability or trade claims',
           quota=budget.SHARED_POLICY)
PARAMS=dict(startDate='2025-12-01',endDate='2025-12-24',resampleFreq='1min',
       afterHours='false',forceFill='false',columns='date,open,high,low,close,volume',format='json')


def design(s):
    if (s not in RULES['symbols'] or not s.isalpha() or
        not MONTH+'-01'<=PARAMS['startDate']<=PARAMS['endDate']<li.END):
        raise ValueError('Unapproved minute delivery request')
    return dict(symbol=s,params=PARAMS,protocol=RULES,
       endpoint='https://api.tiingo.com/tiingo/equity/intraday/'+s+'/prices',
       code=[storage.file_hash(p) for p in (__file__,budget.__file__,funds.__file__)])


def folder(layout,spec):
    return funds.folder(layout,NAME,storage.digest(spec))


def close_mixed(layout,*,verify):
    task=blocks.spec(layout,MONTH,RULES['symbols'])
    dest=blocks.destination(layout,task)
    def empty(tmp):
        remote=funds.Remote(task['url'])
        try:
            if remote.admit or remote.hashes or not remote.excluded:
                raise ValueError('The original month has eligible groups. Reassess the source.')
            proof=remote.proof()
        finally:
            remote.session.close()
        storage.write(tmp/'manifest.json',dict(key=storage.digest(task),spec=task,source=proof,
            observed={},strict_admission=False,unavailable='Every UTC group excluded. No observations read.',
            audit=storage.file_hash(__file__)))
    new=not verify and storage.publish(dest,empty)
    m=blocks.verified(dest,task)
    if (m['observed'] or not m.get('unavailable') or m['source']['valid'] or m['source']['observed']
        or m.get('audit')!=storage.file_hash(__file__)):
        raise ValueError('Overlapping December archives')
    return int(new)*storage.tree_bytes(dest)


def fetch(layout,spec):
    token=os.environ.get('TIINGO_API_TOKEN')
    if not token:
        raise RuntimeError('Tiingo configured login unavailable')
    ticket=budget.reserve_attempt(layout.data)
    if ticket is None:
        raise RuntimeError('Shared provider quota unavailable')
    status='failed'
    try:
        response=requests.get(spec['endpoint'],params=spec['params'],
                      headers={'Authorization':'Token '+token,'Accept':'application/json'},
                      timeout=(10,45),allow_redirects=False,stream=True)
        with response:
            status='http_'+str(response.status_code)
            if response.status_code!=200:
                raise RuntimeError('Provider status '+status)
            body=response.raw.read(4*1024*1024,decode_content=True)
            rows=json.loads(body)
            if not isinstance(rows,list):
                status='provider_rate_limit' if 'limit' in str(rows).lower() else 'unsupported_payload'
                raise RuntimeError('Provider did not supply minute bars: '+status)
            status='ok'
            return hashlib.sha256(body).hexdigest(),rows
    except requests.RequestException as exc:
        raise OSError('Provider connection '+type(exc).__name__) from None
    finally:
        budget.finish_attempt(layout.data,ticket,status)


def parse(rows,spec):
    seen=set()
    good=[]
    for r in rows:
        t=datetime.fromisoformat(r['date'].replace('Z','+00:00'))
        if t.tzinfo is None:
            raise ValueError('Naive minute')
        t=t.astimezone(timezone.utc)
        day=t.date().isoformat()
        if (not PARAMS['startDate']<=day<=PARAMS['endDate']<li.END or t.microsecond or t.second or t in seen):
            raise ValueError('Out of scope or duplicated minute')
        seen.add(t)
        fields=[r[k] for k in ('open','high','low','close','volume')]
        if any(v is None for v in fields):
            continue
        a,h,l,c,v=fields
        if (not all(type(z) in (int,float) and math.isfinite(z) for z in fields)
            or min(a,c)<l or max(a,c)>h or l<=0 or v<0 or int(v)!=v):
            raise ValueError('Broken market bar')
        good.append((t,day,spec['symbol'],float(a),float(c),float(v)))
    if not good:
        raise ValueError('Empty minute response')
    schema=pa.schema([('ts',pa.timestamp('us',tz='UTC')),('session',pa.string()),('asset',pa.string()),
                         ('open',pa.float64()),('close',pa.float64()),('volume',pa.float64())])
    return pa.Table.from_arrays([pa.array(v,type=f.type) for v,f in
             zip(zip(*sorted(good),strict=True),schema,strict=True)],schema=schema)


def supply(tmp,layout,spec):
    digest,rows=fetch(layout,spec)
    t=parse(rows,spec)
    p=tmp/'bars.parquet'
    pq.write_table(t,p,compression='zstd')
    storage.write(tmp/'manifest.json',dict(source=spec,response=digest,received=len(rows),rows=len(t),
            first=pc.min(t['session']).as_py(),last=pc.max(t['session']).as_py(),sha256=storage.file_hash(p)))


def verified(layout,s):
    spec=design(s)
    path=folder(layout,spec)
    m=storage.read(safe_child(path,'manifest.json'))
    if (storage.digest(m['source'])!=storage.digest(spec) or not m['rows']
        or not PARAMS['startDate']<=m['first']<=m['last']<=PARAMS['endDate']<li.END):
        raise ValueError('Invalid supplemental December receipt')
    file=safe_child(path,'bars.parquet')
    from tickmark import t3_review_bars as bar
    if (bar.physical(file)!=(m['first'],m['last'],'asset') or
        storage.file_hash(file)!=m['sha256']):
        raise ValueError('Wrong physical market-data delivery')
    return file,m


def run(layout,*,verify=False,probe=False):
    symbols=['SOXX'] if probe else RULES['symbols']
    spec=dict(protocol=RULES,deliveries=[design(x) for x in symbols],probe=probe)
    with study.track(li.scope(layout),'fit',spec) as trial:
        li.record(trial)
        added=close_mixed(layout,verify=verify)
        stats={}
        for symbol in symbols:
            job=design(symbol)
            dest=folder(layout,job)
            if not verify and not dest.is_dir():
                with budget.session_lock(layout.data) as granted:
                    if not granted:
                        raise RuntimeError('Provider queue busy')
                    if storage.publish(dest,lambda tmp:supply(tmp,layout,job)):
                        added+=storage.tree_bytes(dest)
            _,m=verified(layout,symbol)
            stats[symbol]=[m['first'],m['last'],m['rows']]
            print(symbol,*stats[symbol],flush=True)
        trial.result=dict(new_bytes=added,new_fits=0,verified=stats)
        return trial.result
