"""Expand the T2 first pass with the exact T3 theme and fund catalog, development only."""
from contextlib import closing
import json
import math
import re
import sqlite3

import numpy as np
import pyarrow.parquet as pq

from . import (data, storage, t1_history, t2_etf_data as source, t2_etf_legacy,
               t3_peer_groups as groups, t3_sector_plan as plan)
from .layout import safe_child, market_data_directory
from tools import t3_fund_holdings as catalog

CUT = data.HARD_STOP
ROOT = 'long-industry-v1'
PARENT = groups.PARENT
PEER = groups.STOCK + groups.CONTEXT


def _frozen(project, mid, early):
    """Only consult metadata of completed development input projections."""
    if not all(re.fullmatch('[0-9a-f]{64}', i) for i in (mid, early)):
        raise ValueError('Full T3 input identities required')
    db = project.path('training', 'development', 'research_trials.sqlite3')
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro', uri=True)) as con:
        def retrieve(key, field, role):
            value = con.execute("""
                SELECT d.spec, a.result FROM attempts a JOIN designs d ON d.id=a.design_id
                WHERE d.stage='fit' AND a.status='completed'
                AND json_extract(d.spec,'$.protocol.target')='T3'
                AND json_extract(CASE WHEN json_valid(a.result) THEN a.result ELSE '{}' END,?)=?
                ORDER BY a.id DESC LIMIT 1""", (field, key)).fetchone()
            if not value:
                raise ValueError('Missing T3 input receipt: '+role)
            return tuple(map(json.loads, value))
        info, receipt = retrieve(mid, '$.input', 'members')
        daily = info['source']['input']
        native, nreceipt = retrieve(daily, '$.input', 'daily')
        older, _ = retrieve(early, '$.id', 'early')
    if (storage.digest(info['source']) != mid or storage.digest(native['input']) != daily
            or storage.digest(older) != early or older['source'] != daily
            or info['protocol']['cutoff_exclusive'] != CUT or native['protocol']['cutoff_exclusive'] != CUT):
        raise ValueError('T3 projections do not share a registered development chain')
    folders = {k: project.path('training', 'development', 't3', ROOT, k, value)
               for k, value in [('members', mid), ('daily-input', daily), ('historical-input', early)]}
    meta = {k: storage.read(safe_child(f,'manifest.json')) for k,f in folders.items()}
    m, n, e = (meta[k] for k in ('members','daily-input','historical-input'))
    if (m['id'] != mid or n['id'] != daily or e['id'] != early or storage.digest(m) != receipt['manifest']
            or m['panel'] != n['sha256'] or nreceipt['sha256'] != m['panel']
            or any(v['daily']['cutoff'] != CUT for v in (e,n))
            or not max(e['calendar']) < min(n['calendar']) <= max(n['calendar']) < CUT):
        raise ValueError('T3 member panel, calendar or cutoff mismatch')
    return folders, meta


def routes(cohorts, mapping):
    """A fund is an independent T2 instrument. Its T3 comparison remains the theme anchor."""
    if set(cohorts) != set(groups.ANCHORS):
        raise ValueError('T3 theme set changed')
    expected, universe = {}, []
    for theme, anchor in groups.ANCHORS.items():
        funds = cohorts[theme]
        if anchor not in funds:
            raise ValueError('Missing theme anchor')
        expected[theme] = theme
        for ticker in funds:
            if ticker in universe or not re.fullmatch('[A-Z]{2,5}',ticker) or ticker in (PARENT,'SPY'):
                raise ValueError('Duplicate or invalid ETF role')
            expected['fund_'+ticker] = theme
            universe.append(ticker)
    if expected != mapping:
        raise ValueError('Group keys differ from frozen T3 membership')
    return {g: dict(theme=t, anchor=groups.ANCHORS[t], symbol=g[5:] if g.startswith('fund_')
                    else groups.ANCHORS[t]) for g,t in expected.items()}


def preflight(project, config, snapshot, members, early):
    if config['development_end_exclusive'] != CUT or CUT != '2026-01-01':
        raise ValueError('The frozen T3 release requires the original development cutoff')
    primary = source.preflight(project, config, snapshot=snapshot, tech_subsectors=True)
    if not primary['ready']:
        raise ValueError(str(primary['missing']))
    if primary['reference'] != PARENT or not primary['breadth_minute_snapshot']:
        raise ValueError('Missing T1 or XLK binding')
    folders, meta = _frozen(project,members,early)
    cohort = catalog.identity(project)
    m = meta['members']
    routing = routes(cohort['cohorts'],m['mapping'])
    directory = market_data_directory(project.data,'tech_etf_daily')
    archive = storage.read(safe_child(directory,'source.json'))
    tech = primary['binding']['technology']
    if cohort['cohorts'] != m['cohorts'] or cohort['release'] != tech['source_sha256']:
        raise ValueError('Technology release does not match T3')
    # The first-pass plan already validates the source schema, clocks, calendars and 10 files.
    symbols = [v['symbol'] for k,v in routing.items() if k.startswith('fund_')]
    entries = {r['symbol']:r for r in archive['files']}
    if set(entries) != set(symbols) or len(entries) != len(archive['files']):
        raise ValueError('Mismatch between fund cohorts and the development release')
    extras = {}
    for s in sorted(set(symbols)-set(tech['files'])):
        r = entries[s]
        seg = r['segments']
        if (r['path'] != s+'.parquet' or not seg or r['end'] >= CUT or seg[0]['start'] != r['start']
                or seg[-1]['end'] != r['end'] or sum(x['rows'] for x in seg) != r['rows']
                or any(x['strategy_segment']!=j or x['rows']<=0 or not x['start']<=x['end']
                       or (j and seg[j-1]['end']>=x['start']) for j,x in enumerate(seg))):
            raise ValueError('Invalid additional ETF segment '+s)
        extras[s] = dict(source._file(project.data,safe_child(directory,r['path']),r['start'],
                     source._exclusive(r['end']),r['parquet_sha256'],field='session',symbol=s,
                     rows=r['rows']),segments=seg)
    binding = dict(cutoff=CUT, snapshot=snapshot, technology=primary['delivery_id'],
                   release=tech['release_id'], extra_files=extras, routing=routing,
                   t3={k:dict(id=v['id'],manifest=storage.digest(v)) for k,v in meta.items()})
    return binding,(primary,folders,meta)


def _panel(project,primary,binding):
    loaded = source.load(project,primary)
    syms = tuple(loaded['symbols'])+tuple(binding['extra_files'])
    sessions = loaded['sessions']
    idx = {d:i for i,d in enumerate(sessions)}
    if syms[0]!=PARENT or set(syms[1:])!={r['symbol'] for r in binding['routing'].values()}:
        raise ValueError('Technology panel has an invalid reference or fund set')
    fields = ('adjusted_open','adjusted_close','raw_close','volume','volume_source','returns')
    prior = len(loaded['symbols'])
    for field in fields:
        x = loaded[field]
        out = np.full((len(sessions),len(syms)),0 if field=='volume_source' else np.nan,dtype=x.dtype)
        out[:,:prior] = x
        loaded[field] = out
    for field in ('breadth','last30'):
        loaded[field]={key:np.pad(x,((0,0),(0,len(syms)-prior)),constant_values=np.nan)
                       for key,x in loaded[field].items()}
    for j, ticker in enumerate(syms[prior:],prior):
        src = binding['extra_files'][ticker]
        for d,r in source._tech_rows(project.data,src,loaded['audit']['input_sha256']):
            if d not in idx:
                raise ValueError('Extra ETF row outside the registered calendar')
            i = idx[d]
            for name, raw in zip(fields[:4],('adj_open','adj_close','close','volume'),strict=True):
                val = r[raw]
                if val is not None and math.isfinite(val) and (val>0 or (name=='volume' and val==0)):
                    loaded[name][i,j]=val
            loaded['volume_source'][i,j]=4+r['strategy_segment']
        rets=source.close_returns(loaded['adjusted_close'][:,j])
        seg=loaded['volume_source'][:,j]
        rets[1:][seg[1:]!=seg[:-1]]=np.nan
        loaded['returns'][:,j]=rets
    loaded['symbols']=syms
    return loaded


def _clocks(project,primary,panel,meta):
    sessions = panel['sessions']
    calendars = [meta[k]['calendar'] for k in ('historical-input','daily-input')]
    combined = {**calendars[0],**calendars[1]}
    positions = {d:i for i,d in enumerate(sessions)}
    decisions = list(panel['decision_at'])
    for d,clock in combined.items():
        if d not in positions or clock[:10]!=d or clock>=CUT:
            raise ValueError('T3 calendar outside admitted ETF sessions')
        i=positions[d]
        if decisions[i]!=clock and not decisions[i].endswith('T23:59:59+00:00'):
            raise ValueError('Official T2 / T3 clock disagreement')
        decisions[i]=clock
    calendar=t1_history._calendar([safe_child(project.data,name) for name in primary['binding']['calendar']],CUT)
    opened,closed=t2_etf_legacy._session_clocks(sessions,decisions,calendar)
    # Early T3 official close+5 decisions supersede date-only ordering. No fills of price gaps.
    from datetime import datetime,timedelta
    for d in combined.keys()-calendar.keys():
        i=positions[d]
        closed[i]=(datetime.fromisoformat(decisions[i])-timedelta(minutes=5)).isoformat()
    if not all(decisions[i]<opened[i+1]<=closed[i+5]<decisions[i+6]<CUT for i in range(len(sessions)-6)):
        raise ValueError('Inconsistent five-day horizon')
    panel.update(decision_at=tuple(decisions),opened=opened,closed=closed,
                 calendar_t3=combined, official_first=min(calendar),positions=positions)


def peer_inputs(folders,meta,panel):
    """Use only T3 point-in-time features. Never read stock targets or eligibility inferred from outcomes."""
    member=folders['members']
    m=meta['members']
    path=safe_child(member,'members.parquet')
    base=safe_child(folders['daily-input'],'panel.parquet')
    if (storage.file_hash(path)!=m['hashes'][path.name] or storage.file_hash(base)!=m['panel']):
        raise ValueError('T3 panel changed after registration')
    allowed={}
    columns=['sample_id','asset','decision_at','rank','trade_eligible','benchmark']
    for batch in pq.ParquetFile(base).iter_batches(columns=columns,use_threads=False):
        for z in batch.to_pylist():
            if z['benchmark']!=PARENT or z['rank']>plan.direction.TRADE_RANK or not z['trade_eligible']:
                continue
            d=z['decision_at'][:10]
            if panel['calendar_t3'].get(d)!=z['decision_at'] or z['sample_id'] in allowed:
                raise ValueError('T3 decision or stock identity mismatch')
            allowed[z['sample_id']]=(panel['positions'][d],z['asset'])
    out={g:np.zeros((len(panel['sessions']),len(PEER))) for g in m['mapping']}
    counts={g:np.zeros(len(panel['sessions']),dtype=np.int32) for g in out}
    seen=set()
    for batch in pq.ParquetFile(path).iter_batches(columns=['group','sample_id','shadow','x','reason'],use_threads=False):
        for z in batch.to_pylist():
            if z['shadow'] or z['sample_id'] not in allowed or z['x'] is None:
                continue
            i,asset=allowed[z['sample_id']]
            g=z['group']
            if (g,i,asset) in seen or z['reason'] or len(z['x'])!=len(PEER) or not np.isfinite(z['x']).all():
                raise ValueError('Invalid group-day or stale peer vector')
            seen.add((g,i,asset))
            counts[g][i]+=1
            out[g][i]+=z['x']
    for g,values in out.items():
        n=counts[g]
        values[n<2]=np.nan
        ok=n>=2
        values[ok]/=n[ok,None]
        if int(ok.sum()) != m['counts'][g].get('comparable',0):
            raise ValueError('T3 peer availability changed for '+g)
    return out,counts


def load(project,args,expected):
    actual,(primary,folders,meta)=preflight(project,*args)
    if actual!=expected:
        raise ValueError('Changed T2/T3 inputs after registration')
    panel=_panel(project,primary,actual)
    _clocks(project,primary,panel,meta)
    peers,counts=peer_inputs(folders,meta,panel)
    return panel,peers,counts
