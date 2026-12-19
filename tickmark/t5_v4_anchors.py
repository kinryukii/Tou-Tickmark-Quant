"""Bounded historical open evidence for T5. Raw anchors never replace PIT membership."""
from collections import defaultdict, Counter
from pathlib import Path
import math

import pyarrow.parquet as pq

from . import storage, t5_v4_inputs as vi, t5_history_daily as hist
from .layout import safe_child
from .t1_history_daily import _bounds

STOP = '2026-01-01'


def _fingerprint(root, path):
    return (path.relative_to(root).as_posix(), storage.file_hash(path))


def archives(root):
    docs = []
    for f in sorted((root/'T3'/'stock-daily'/'tiingo-eod-as-traded').glob('*-2020-10-07-to-2025-12-31-v1/*.source.json')):
        docs.append(_fingerprint(root, f))
    for year in ('2024','2025'):
        folder = root/'美股日线'/year/'T8-development-as-traded-v1'
        for f in sorted(folder.glob('*/receipt.json')):
            if f.with_name('prices.parquet').is_file():
                docs.append(_fingerprint(root, f))
    return docs


def _bounded(path, col, sha):
    first,last = _bounds(path,col)
    if not '2019-01-01' <= first <= last < STOP or storage.file_hash(path)!=sha:
        raise ValueError('Invalid price archive or cutoff')
    return first,last


def _rows(root, ref, assets):
    f = safe_child(root,*Path(ref[0]).parts)
    if storage.file_hash(f)!=ref[1]:
        raise ValueError('Price receipt changed')
    w = storage.read(f)
    if f.name.endswith('.source.json'):
        if (w['scope']!='development_only_source_archive' or w['kind']!='t3-historical-stock-raw-eod-source'
                or w['provider']!='Tiingo historical EOD archive' or w['last_session']>=STOP
                or w['training_admission'] or w['formal_test_admission']):
            raise ValueError('Unexpected T3 source')
        if w['cusip'] not in assets:
            return
        path = safe_child(root,*Path(w['path']).parts)
        if _bounded(path,'session',w['sha256'])!=(w['first_session'],w['last_session']):
            raise ValueError('Wrong T3 archive dates')
        pf = pq.ParquetFile(path)
        if pf.metadata.num_rows!=w['rows']:
            raise ValueError('Wrong archive length')
        for batch in pf.iter_batches(batch_size=2048,use_threads=False):
            for x in batch.to_pylist():
                if (x['cusip'],x['symbol'])!=(w['cusip'],w['symbol']):
                    raise ValueError('Wrong T3 archive identity')
                yield x['cusip'],str(x['session'])[:10],x['open'],x['close'],x['div_cash'],x['split_factor'],'t3_raw',w['sha256']
    else:
        p = w['protocol']
        if (p['schema'] not in ('t8-development-daily-window-intake-v1','t8-development-daily-intake-v1') or not p['supply_only']
                or w['formal_admission'] or w['m4_execution_admission'] or p['session']>=STOP
                or p['provider']!='Tiingo historical EOD archive'):
            raise ValueError('Unexpected T8 archive')
        path = safe_child(f.parent,'prices.parquet')
        sha = w['hashes']['prices.parquet']
        _bounded(path,'date',sha)
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048,use_threads=False):
            for x in batch.to_pylist():
                a = x['cusip']
                if a in assets and x['currency']=='USD' and x['price_basis']=='as_traded':
                    yield a,str(x['date'])[:10],x['open'],x['close'],x['divCash'],x['splitFactor'],'t8_raw',sha


def raw_panel(project, binding, assets, rows):
    out = defaultdict(dict)
    def add(a,d,o,c,cash,split,tag,proof):
        if a not in assets:
            return
        if not d < STOP:
            raise ValueError('Outside T5 development')
        if any(x is None or not math.isfinite(x) for x in (o,cash,split)) or o<=0:
            return
        close = float(c) if c and math.isfinite(c) and c>0 else None
        rec = (float(o),close,float(cash),float(split),tag,proof)
        old = out[a].setdefault(d,rec)
        if old[:1]+old[2:4] != rec[:1]+rec[2:4]:
            out[a][d] = (None,None,None,None,'conflict',None)
        elif old[1]!=rec[1]:
            out[a][d] = (old[0],None,*old[2:])
    for ref in binding:
        for row in _rows(project.data,ref,assets):
            add(*row)
    for x in rows:
        add(x['cusip'],x['session'],x['open'],x['close'],x['div_cash'],x['split_factor'],'t5_raw',x['evidence'])
    return out


def _record(x, ext, cleared):
    if ext:
        x['cusip'] = x['holding_cusip']
        x['full_session_within_disclosure_window'] = x['whole_day_membership_proven']
    day = str(x['date'])[:10]
    ok = x['cusip']==x['traded_cusip'] and x['full_session_within_disclosure_window']
    if not ok:
        return None
    if not ext:
        base = vi.daily_item(x)
    else:
        bounds = cleared.get((x['quarter'],x['cusip'],x['traded_cusip']))
        permit = bool(bounds and bounds[0]<=day<=bounds[1])
        action,gap = hist._observation(x,permit,action_only=True)
        if not permit or not action or action[2]!=1:
            gap = gap or 'extension_not_clear'
        obs = hist._observation(x,permit)[0] if permit else None
        base = (x['quarter'],None,obs,gap,True)
    return base, x['price_basis'], x['open']


def panel(data, plan, assets):
    spec = vi.protocol(data,'historical-daily',plan['daily'])
    if spec['policy']['cutoff_exclusive']!=STOP:
        raise ValueError('Wrong release')
    clear = hist._coverage(data,spec,spec['parts'])
    out = defaultdict(dict)
    columns = set(vi.DAY_FIELDS)|set(vi.ACTION_FIELDS)|{'holding_cusip','whole_day_membership_proven'}
    for part in spec['parts']:
        # Earliest approved minute source is 2020-02. The older 2019Q2
        # extension no longer has its released hash. Never load its payload.
        if part['last']<'2019-11-18':
            continue
        path = safe_child(data,*Path(part['path']).parts)
        if _bounded(path,'date',part['sha256'])!=(part['first'],part['last']):
            raise ValueError('Wrong daily archive')
        ext = part['kind']=='historical_extension'
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=sorted(columns.intersection(pf.schema.names)),batch_size=4096,use_threads=False):
            for x in batch.to_pylist():
                a = x['holding_cusip'] if ext else x['cusip']
                if a not in assets:
                    continue
                rec = _record(x,ext,clear)
                if not rec:
                    continue
                d = str(x['date'])[:10]
                value = (*rec,part['sha256'])
                old = out[a].setdefault(d,value)
                if not old or old[0][:2]!=value[0][:2] or old[0][3:]!=value[0][3:] or old[1:3]!=value[1:3]:
                    out[a][d] = None
                elif old[0][2]!=value[0][2]:
                    out[a][d] = (old[0][:2]+(None,)+old[0][3:],*old[1:])
    return out


def resolve(a, row, supplement):
    base, basis, op, sha = row
    if basis=='as_traded':
        return base, ('native',sha)
    if basis!='vendor_split_adjusted' or not supplement or not supplement[0]:
        return (base[0],None,None,base[3],base[4]), ('unanchored',sha)
    raw,cl,cash,split,tag,proof = supplement
    gap = base[3] or ('raw_action_conflict' if cash or split!=1 else '')
    # Original prices are only archive checks for the same permanent share class.
    # The prior close is a separate observation and never an open admission condition.
    prev = ((a,'Tiingo','as_traded'),cl,1.) if cl and not gap else None
    return (base[0],raw,prev,gap,base[4]), (tag,proof,sha)


def extend_unit(a, dates, rows, px, route):
    """Separate proxy tier, verified unity only. Never transform share volume."""
    matches = []
    for j,d in enumerate(dates):
        matches = [x for x in matches if x[0] >= j-63]
        if (d not in rows or rows[d][1]!='vendor_split_adjusted' or px[d][3]
                or not rows[d][2] or rows[d][2]<=0):
            matches.clear()
            continue
        unit,_,opening,archive = rows[d]
        info = px[d]
        if not info[1] and len(matches)>=2:
            ref = matches[-2:]
            route[d] = ('prior_unit_proxy',archive,ref)
            cl = ((a,'Yahoo','prior_unit_proxy'),unit[2][1],1.) if unit[2] else None
            px[d] = (info[0],opening,cl,info[3],True)
        # Today's close and raw validation can affect tomorrow only.
        if route[d][0] not in ('t3_raw','t8_raw','t5_raw','finnhub_proxy'):
            if not unit[2]:
                matches.clear()
            continue
        if (info[2] and unit[2] and abs(info[1]/opening-1)<=vi.TOLERANCE and
                abs(info[2][1]/unit[2][1]-1)<=vi.TOLERANCE):
            matches.append((j,d,route[d][1]))
        else:
            matches.clear()


def project_asset(data, sessions, rows, raw, sources, a, days, used, counts):
    rows = {d:r for d,r in rows.items() if r}
    px, route = {}, {}
    for d,row in rows.items():
        px[d],route[d] = resolve(a,row,raw.get(d))
    # In unanchored periods use the documented unadjusted Finnhub historical
    # bar proxy only. Require a contemporaneous scale cross-check, never a
    # retroactive split factor. A close cannot affect that day's open or tape.
    candidates = {d:(x[0],rows[d][2],*x[2:]) for d,x in px.items()
                  if route[d][0]=='unanchored' and rows[d][1]=='vendor_split_adjusted'}
    fh = [x for x in sources if x[1]['source']=='finnhub_archive']
    fallback = vi.minute_tape(data,sessions,candidates,fh,set(candidates),used,Counter())
    for d,(bars,bad,evidence,_) in fallback.items():
        item = px[d]
        cl = None
        close = rows[d][0][2]
        if (close and not item[3] and not bad[-1] and bars[-1,4]>0
                and abs(bars[-1,3]/close[1]-1)<=vi.TOLERANCE):
            cl = ((a,'Finnhub','raw_proxy'),float(bars[-1,3]),1.)
        px[d] = (item[0],float(bars[0,0]),cl,*item[3:])
        route[d] = ('finnhub_proxy',evidence,rows[d][3])
    extend_unit(a,sorted(sessions),rows,px,route)
    tape = vi.minute_tape(data,sessions,px,sources,days-fallback.keys(),used,counts)
    tape.update(fallback)
    # The historical return-only basis can be used consistently for lagged
    # daily features even when the day's dollar ledger is unavailable.
    past = vi.completed_features(sorted(sessions),{d:r[0] for d,r in rows.items()})
    return px,route,tape,past
