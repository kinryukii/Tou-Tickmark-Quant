"""Targeted T3 historical cash evidence. Only cash ratios, never an execution-price conversion."""
import argparse
from collections import Counter
from copy import copy
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
import io
import json
import math
import re
import shutil
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import data, pipeline, storage, study, t3_history as history, t3_expanded_input as extension
from .layout import safe_child
from .resources import JobMeter

NAME = 'historical-cash-evidence-v1'
LIMIT = '2026-01-01'
NATIVE = ('date', 'cusip', 'traded_cusip', 'traded_ticker', 'source', 'price_basis', 'open', 'close',
          'divCash', 'splitFactor', 'split_event_id', 'official_new_per_old', 'dividend_event_ids',
          'dividend_verification_statuses', 'dividend_ids_with_prior_notice', 'split_day_status',
          'full_session_within_disclosure_window')
LEDGER = ('event_id', 'holding_cusip', 'traded_cusip', 'symbol', 'ex_date', 'distribution_type',
          'payment_basis', 'amount_basis', 'amount_source', 'cash_per_share', 'currency',
          'amounts_disagree', 'verification_status', 'known_from_et', 'source_amounts_json',
          'sec_public_latest_et', 'sec_accession', 'sec_evidence_status')
ISSUER = {'issuer_filing_confirmed': 'issuer_per_share_in_contemporaneous_SEC_filing',
          'issuer_confirmed': 'issuer_announced_per_share'}
RULES = dict(target='T3', design=NAME, phase='supply_and_continuity', no_training=True, cutoff=LIMIT,
             source='frozen native Yahoo dividend and price from same security and same share unit, 2021-25',
             basis='reported regular USD cash per US equity unit; exact issuer and Yahoo agreement, no conflict',
             clock='prior announcement plus actual ex-session completed bar; no forward ex-date signal',
             continuity='same identity and basis, adjacent full sessions only. Do not cross split or source change.',
             scope='historical_completed_bar_only', strict_admission=False, replace_native=False,
             adjustment='use vendor cash over same-basis price only, no use of subsequent split factors')
EVENT = re.compile('DIV-[a-f0-9]{20}')
SCHEMA = pa.schema([(k, pa.string()) for k in ('asset','day','ticker','event','source','announced_at',
                    'available_at','sec_accession','proof')] + [('cash',pa.float64())])
EXCLUDED = pa.schema([(k,pa.string()) for k in ('asset','day','event','reason')])


def ledger(root):
    return safe_child(root,'13F名单','分红与分配','分红与分配事件.csv')


def source_metadata(root):
    if pipeline.CUTOFF != LIMIT or data.HARD_STOP != LIMIT:
        raise ValueError('Unexpected T3 development cutoff')
    version, manifest = history._manifest(root, LIMIT)
    if manifest['cutoff'] != LIMIT:
        raise ValueError('Use a separate earlier source release')
    path = ledger(root)
    with path.open('r',encoding='utf-8-sig') as stream:
        fields = next(csv.reader(stream))
    if (fields[0] != 'event_id' or len(set(fields)) != len(fields) or not set(LEDGER) <= set(fields)):
        raise ValueError('Dividends ledger schema changed')
    files = {}
    for rel, _ in manifest['native_daily']:
        p = safe_child(root,rel)
        lo, hi = extension._bounds(p,'date')
        if not '2021-01-01' <= lo <= hi < LIMIT or not set(NATIVE) <= set(pq.ParquetFile(p).schema.names):
            raise ValueError('Mixed dates or incomplete corporate action fields')
        files[rel] = dict(first=lo, last=hi, bytes=p.stat().st_size, modified=p.stat().st_mtime_ns)
    return dict(protocol=RULES, native=version, files=files,
                ledger=dict(path=path.relative_to(root).as_posix(), fields=fields,
                            bytes=path.stat().st_size, modified=path.stat().st_mtime_ns),
                code=[storage.file_hash(s) for s in (__file__, history.__file__, extension.__file__)])


def select_ledger(path, fields, ids):
    """Source-side anchored ID query. Never load or copy the mixed-calendar ledger."""
    if not ids or any(not EVENT.fullmatch(e) for e in ids):
        raise ValueError('Only verified native identifiers can query the ledger')
    rg = shutil.which('rg')
    if not rg:
        raise ValueError('The bounded ledger projection requires ripgrep')
    filters = ''.join('^'+i+',\n' for i in sorted(ids)).encode('ascii')
    result = subprocess.run([rg,'--no-config','--no-heading','--no-filename','--no-line-number',
                             '--color','never','-f','-','--',str(path)],
                            input=filters,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
    if result.returncode != 0:
        raise ValueError('Source-side dividend lookup failed')
    picked = {}
    for row in csv.DictReader(io.StringIO(result.stdout.decode('utf-8')),fieldnames=fields):
        key = row['event_id']
        if (key not in ids or key in picked or None in row or row[fields[-1]] is None
                or not '2021-01-01' <= date.fromisoformat(row['ex_date']).isoformat() < LIMIT):
            raise ValueError('Conflicting or out-of-scope dividend identifier')
        picked[key] = {k:row[k] for k in LEDGER}
    return picked


def assess(r, event, clock):
    """A price-series bridge is allowed only once the session itself is observed."""
    d = str(r['date'])[:10]
    key = r['dividend_event_ids']
    if not d == clock[:10] or clock >= LIMIT:
        raise ValueError('Out-of-bounds action clock')
    if not event or event['event_id'] != key or not EVENT.fullmatch(key or ''):
        return 'ambiguous_or_missing_event'
    if not (r['cusip'] == r['traded_cusip'] == event['holding_cusip'] == event['traded_cusip']
            and r['traded_ticker'] and r['traded_ticker'] == event['symbol'] and d == event['ex_date']):
        return 'identity_or_date'
    if (r['source'] != 'Yahoo Finance' or r['price_basis'] != 'vendor_split_adjusted'
            or r['full_session_within_disclosure_window'] is not True):
        return 'basis_or_boundary'
    if (r['splitFactor'] != 1 or r['split_event_id'] or r['official_new_per_old'] not in (None,1)
            or r['split_day_status'] != 'no_split_observed_in_checked_sources'):
        return 'split_or_unverified'
    status = event['verification_status']
    if status not in ISSUER or status != r['dividend_verification_statuses']:
        return 'issuer_unconfirmed'
    if event['distribution_type'] != 'regular_cash':
        return 'not_regular_cash'
    if (event['currency'] != 'USD' or event['payment_basis'] != 'per US-listed equity unit as reported'
            or event['amount_basis'] != ISSUER[status]):
        return 'currency_or_share_unit'
    if event['amounts_disagree'] != '0':
        return 'cash_conflict'
    try:
        cash = Decimal(str(r['divCash']))
        prices = json.loads(event['source_amounts_json'],parse_float=Decimal)
        yahoo = {Decimal(str(x)) for x in prices['yahoo']}
        if (not cash.is_finite() or cash <= 0 or cash != Decimal(event['cash_per_share']) or yahoo != {cash}):
            return 'cash_conflict'
    except (InvalidOperation, KeyError, TypeError, ValueError):
        return 'missing_amount_witness'
    if not event['known_from_et'] or r['dividend_ids_with_prior_notice'] != key:
        return 'unproven_announcement'
    try:
        known = data._stamp(event['known_from_et'])
        if status == 'issuer_filing_confirmed':
            if (not event['sec_accession'] or not event['sec_public_latest_et']
                    or event['amount_source'] != 'SEC_issuer_filing'
                    or event['sec_evidence_status'] != 'issuer_amount_and_record_or_ex_date_matched'):
                return 'unproven_filing'
            known = max(known, data._stamp(event['sec_public_latest_et']))
    except (TypeError, ValueError):
        return 'unproven_announcement'
    if known >= clock:
        return 'late_announcement'
    return dict(asset=r['cusip'], day=d, ticker=r['traded_ticker'], event=key, source=status,
                cash=float(cash), announced_at=known, available_at=clock,
                sec_accession=event['sec_accession'] or None,
                proof=storage.digest(dict(native={k:str(r[k]) for k in NATIVE}, issuer=event)))


def collect(root, spec):
    """Join native ex-day events first. Exclude any break that has a second independent cause."""
    original, cutoff, sessions, members, prices = history.load(root, LIMIT, include_unclassified=True)
    if original['version'] != spec['native'] or cutoff != LIMIT:
        raise ValueError('Unbound T3 development delivery')
    rows = []
    for rel, bound in spec['files'].items():
        p = safe_child(root,rel)
        if extension._bounds(p,'date') != (bound['first'],bound['last']):
            raise ValueError('Changed native day range')
        filters = [('date','>=',date.fromisoformat(bound['first'])), ('date','<',date.fromisoformat(LIMIT)),
                   ('price_basis','=','vendor_split_adjusted'), ('divCash','>',0.)]
        rows.extend(pq.read_table(p, columns=list(NATIVE), filters=filters, use_threads=False).to_pylist())
    ids = {r['dividend_event_ids'] for r in rows if EVENT.fullmatch(r['dividend_event_ids'] or '')}
    public = select_ledger(ledger(root),spec['ledger']['fields'],ids)
    accepted, excluded, seen = [], [], set()
    for r in rows:
        key, asset, d = r['dividend_event_ids'],r['cusip'],str(r['date'])[:10]
        if d not in sessions or (asset,d) in seen:
            raise ValueError('Unmatched or duplicate dividend day')
        seen.add((asset,d))
        result = assess(r,public.get(key),sessions[d][2])
        if isinstance(result,dict):
            i = prices.index[d]
            panel = prices.assets.get(asset)
            if (panel is None or i < 1 or panel[i,5] != 1 or panel[i-1,5] != 1 or panel[i,8] != i
                    or panel[i,0] != r['open'] or panel[i,1] != r['close'] or panel[i,3] != 0 or panel[i,4] != 1):
                result = 'not_an_adjacent_native_cash_boundary'
        if isinstance(result,str):
            excluded.append(dict(asset=asset,day=d,event=key,reason=result))
        else:
            accepted.append(result)
    if source_metadata(root) != spec:
        raise ValueError('Sources changed during dividend lookup')
    if not accepted or len(accepted) + len(excluded) != len(rows):
        raise ValueError('No eligible bridge or incomplete audit')
    return sorted(accepted,key=lambda r:(r['day'],r['asset'])), excluded, storage.digest(public)


def repair(panel, events):
    """Rebuild affected TRI series with the existing price engine. Never change the input."""
    result = copy(panel)
    result.assets = panel.assets.copy()
    result.counts = panel.counts.copy()
    update = history.PricePanel(panel.sessions)
    used = set()
    for r in events:
        a,d = r['asset'],r['day']
        if (a,d) in used or a not in panel.assets or d not in panel.index:
            raise ValueError('Unexpected cash key')
        used.add((a,d))
        i = panel.index[d]
        raw = panel.assets[a]
        if (i <= 0 or not r['announced_at'] < r['available_at'] == panel.sessions[d][2] < LIMIT
                or not math.isfinite(r['cash']) or r['cash'] <= 0 or raw[i,5] != 1 or raw[i-1,5] != 1
                or raw[i,8] != i or raw[i,3] != 0 or raw[i,4] != 1):
            raise ValueError('Cannot bridge an unverified, non-cash or noncontinuous boundary')
        if a not in update.assets:
            fresh = raw.copy()
            # PricePanel.finish consumes column 8 as a break flag, then writes the new segment ID.
            observed = np.isfinite(raw[:,5])
            fresh[observed,8] = raw[observed,8] == np.flatnonzero(observed)
            update.assets[a] = fresh
        update.assets[a][i,3] = r['cash']
        update.assets[a][i,8] = 0
    update.finish()
    for a,d in used:
        i = panel.index[d]
        p = update.assets[a]
        if (p[i,8] != p[i-1,8] or not math.isclose(p[i,6]/p[i-1,7], (p[i,0]+p[i,3])/p[i-1,1], rel_tol=1e-12)
                or not math.isclose(p[i,7]/p[i,6],p[i,1]/p[i,0],rel_tol=1e-12)):
            raise ValueError('Dividend total return reconciliation failed')
    added = 0
    for asset, new in update.assets.items():
        old = panel.assets[asset]
        if not np.array_equal(np.isfinite(old),np.isfinite(new)):
            raise ValueError('Unexpected change to the missing-quote mask')
        before = old[1:,8] == old[:-1,8]
        after = new[1:,8] == new[:-1,8]
        if np.any(before & ~after):
            raise ValueError('Lost a previously valid segment')
        added += int((after & ~before).sum())
    if added != len(used):
        raise ValueError('Unexpected number of restored links')
    result.assets.update(update.assets)
    result.counts['confirmed_cash_boundaries'] = len(used)
    return result


def paths(layout,key):
    if len(key) != 64 or set(key)-set('0123456789abcdef'):
        raise ValueError('Expected a T3 historical cash receipt SHA256')
    return safe_child(layout.data,'T3',NAME,key), layout.path('results','development','t3',NAME,key)


def verified(layout, key, *, with_rows=False):
    dest, review = paths(layout,key)
    meta = storage.read(safe_child(dest,'manifest.json'))
    spec = meta['source']
    # A previously published projection retains its own producer identity. Bind the current
    # reader separately. Native version, input files, policy and source readers must still match.
    current = source_metadata(layout.data)
    current['code'][0] = spec['code'][0]
    if (storage.digest(meta['binding']) != key or meta['binding']['source'] != storage.digest(spec)
            or spec != current or meta['strict_admission'] is not False
            or meta['sha256'] != storage.file_hash(safe_child(dest,'events.parquet'))
            or meta['binding']['excluded'] != storage.file_hash(safe_child(review,'excluded.parquet'))):
        raise ValueError('Changed or unbound T3 cash delivery')
    if with_rows:
        table = pq.read_table(dest/'events.parquet',use_threads=False)
        if table.schema != SCHEMA or table.num_rows != meta['accepted']:
            raise ValueError('Invalid cash schema or size')
        rows = table.to_pylist()
        if storage.digest(rows) != meta['binding']['accepted']:
            raise ValueError('Unverified cash evidence')
        return meta,rows
    return meta


def corrected(layout, key, loaded):
    scope, limit, sessions, members, combined = loaded
    meta, rows = verified(layout,key,with_rows=True)
    if limit != LIMIT or meta['source']['native'] != history.identity(layout.data,LIMIT):
        raise ValueError('Cash and historical delivery versions differ')
    prices = copy(combined)
    prices.legacy = repair(combined.legacy,rows)
    prices.counts = prices.legacy.counts + prices.extension.counts
    return scope,limit,sessions,members,prices


def deliver(layout, meter):
    spec = source_metadata(layout.data)
    with study.track(layout.scope('training','development'),'fit',spec) as trial:
        print('registered',trial.key,trial.attempt,flush=True)
        rows, excluded, source_id = collect(layout.data,spec)
        # Compact audit stays separate from reusable event inputs.
        buffer = pa.BufferOutputStream()
        pq.write_table(pa.Table.from_pylist(excluded,schema=EXCLUDED),buffer,compression='zstd')
        payload = buffer.getvalue().to_pybytes()
        import hashlib
        binding = dict(source=storage.digest(spec), ledger=source_id, accepted=storage.digest(rows),
                       excluded=hashlib.sha256(payload).hexdigest())
        key = storage.digest(binding)
        # Changes confined to the consumer do not create a second physical evidence package.
        base = safe_child(layout.data,'T3',NAME)
        if base.is_dir():
            for item in sorted(base.iterdir()):
                if not re.fullmatch('[a-f0-9]{64}',item.name):
                    continue
                record = storage.read(safe_child(base,item.name,'manifest.json'))
                origin = record['source']
                prior = {**spec,'code':[origin['code'][0], *spec['code'][1:]]}
                if (prior == origin and record['binding'] == dict(binding,source=storage.digest(prior))
                        and storage.digest(record['binding']) == item.name):
                    key,binding = item.name,record['binding']
                    break
        dest, review = paths(layout,key)
        def publish(tmp):
            pq.write_table(pa.Table.from_pylist(rows,schema=SCHEMA),tmp/'events.parquet',compression='zstd')
            storage.write(tmp/'manifest.json',dict(binding=binding,source=spec,accepted=len(rows),
                assets=len({r['asset'] for r in rows}), excluded=len(excluded),
                reasons=dict(Counter(x['reason'] for x in excluded)), strict_admission=False,
                sha256=storage.file_hash(tmp/'events.parquet')))
        audit = storage.publish(review,lambda temp:(temp/'excluded.parquet').write_bytes(payload))
        fresh = storage.publish(dest,publish)
        meta,_ = verified(layout,key,with_rows=True)
        trial.result = dict(new_fits=0,key=key,accepted=meta['accepted'],assets=meta['assets'],excluded=len(excluded),
                    reasons=meta['reasons'],new_data=fresh,new_audit=audit,bytes=dict(
                    data=storage.tree_bytes(dest) if fresh else 0,results=storage.tree_bytes(review) if audit else 0),
                    resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    deliver(pipeline.LAYOUT,JobMeter())
