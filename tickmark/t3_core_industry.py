"""Review T3 sector gaps using SEC filings without replacing the disclosed sector roster."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq

from . import (data, pipeline, storage, study, t3_cash_study as broad, t3_challenger,
               t3_core_coverage as coverage, t3_peer_groups as groups, t3_peer_inputs as peer,
               t3_sector_supply as supply)
from .layout import safe_child
from .resources import JobMeter

NAME = 'core-industry-review-v1'
LIMIT = data.HARD_STOP
RULE = dict(target='T3', design=NAME, phase='review_only', cutoff=LIMIT,
            purpose='audit unclassified intersections using existing historical issuer evidence; no training',
            sector='disclosed parent only. SIC is descriptive and never grants XLK eligibility',
            identity='same holding and traded CUSIP, single issuer, SEC filing clock at or before decision',
            review='prior quarter clues and same roster quarter clues separately. No current-day backfill.')


def filings(path, candidates, last):
    """Load only bounded SEC filings for the missing names, retaining auditable source keys."""
    if last >= LIMIT:
        raise ValueError('Out of bounds review day')
    rows = defaultdict(list)
    with closing(supply.history._db(path)) as db:
        db.execute('BEGIN')
        for a in sorted(candidates):
            for q, cik, accession, known, filed, sic, form in db.execute("""
              SELECT quarter,issuer_cik,accession,known_from_et,file_date,sic,form
              FROM sic_filings WHERE holding_cusip=? AND traded_cusip=holding_cusip
                AND quarter>=? AND quarter<=? AND file_date>=? AND file_date<=?
                AND known_from_et>=? AND substr(known_from_et,1,10)<=?
                AND julianday(known_from_et)<julianday(?)
              ORDER BY known_from_et,quarter,accession""",
                    (a, '2019Q1', last[:4]+'Q4', '2019-01-01', last, '2019-01-01', last, LIMIT)):
                if (not re.fullmatch(r'\d{4}Q[1-4]', q) or not re.fullmatch(r'\d{4}', sic or '')
                        or not re.fullmatch(r'\d{10}-\d\d-\d{6}', accession or '') or not str(cik).isdigit()
                        or not form or not filed <= known[:10] <= last):
                    continue
                rows[a].append(dict(quarter=q, issuer=str(cik), accession=accession, filing=filed,
                                    known=data._stamp(known), sic=sic, form=form))
    return rows


def witness(events, roster, clock):
    if clock >= LIMIT:
        raise ValueError('Unexpected observation')
    eligible = [r for r in events if r['known'] <= clock and r['quarter'] <= roster]
    if not eligible:
        return 'no_exact_filing', {}
    if len({r['issuer'] for r in eligible}) != 1:
        return 'issuer_conflict', {}
    latest = max(r['known'] for r in eligible)
    pending = [r for r in eligible if r['known'] == latest]
    if len({r['sic'] for r in pending}) != 1:
        return 'simultaneous_conflict', {}
    record = max(pending, key=lambda r: (r['quarter'], r['accession']))
    return ('same_roster' if record['quarter'] == roster else 'earlier_roster'), record


def build(folder, layout, spec, source, path, common):
    loaded, _, _ = coverage.market(layout, source)
    meta, _, sessions, _, prices = loaded
    _, gaps, status = supply.disclosed_universe(layout.data, loaded, groups.PLAN['train_rank'],
                                                groups.PLAN['trade_rank'])
    unresolved = {(r['asset'], r['membership_id']):r['status'] for r in gaps}
    events = filings(path, {a for a,_ in unresolved}, meta['last_decision'])
    book, _, _ = peer.fund_book(layout, source['membership'])
    select = t3_challenger._member_items(loaded)
    totals, final, intervals = defaultdict(Counter), [], {}
    primary = groups.PLAN['primary']
    sample = storage.read(common / 'coverage.json')
    latest = {r['asset']: r for r in sample['example']['examples'] if r['reason']=='unclassified'}
    for d in sorted(sample_day for sample_day in sessions if meta['first_decision'] <= sample_day <= meta['last_decision']):
        clock = sessions[d][2]
        roster = peer.roster_at(select, d, clock)
        snapshot = book.at(d, clock)
        for a, r in roster.items():
            if r['benchmark']:
                continue
            themes = [k for k,g in snapshot.items() if a in g['members']]
            if not themes:
                continue
            roster_id = r['membership_id']
            quarter = roster_id.split('|')[0]
            state = unresolved[a, roster_id]
            code, ev = witness(events.get(a, ()), quarter, clock)
            _, reason = groups.stats(prices, a, prices.days, prices.index[d], clock)
            key = (a, roster_id, code, ev.get('accession'), tuple(sorted(themes)), reason)
            item = intervals.setdefault(key, dict(asset=a, rank=r['rank'], themes=sorted(themes),
                roster=quarter, sector_status=state, membership=roster_id, price_gap=reason, evidence=code,
                first=d, sessions=0, **{'sec_'+k:v for k,v in ev.items()}))
            item['last'] = d
            item['sessions'] += 1
            for name in ['union', *themes]:
                totals[name].update(['unclassified', code, 'price_ok' if not reason else reason])
                if ev and not reason and r['rank'] <= groups.PLAN['trade_rank']:
                    totals[name]['review_with_history'] += 1
            if d == meta['last_decision'] and primary in themes:
                if a not in latest or latest[a]['rank'] != r['rank']:
                    raise ValueError('Unmatched latest semiconductor member')
                final.append(dict(ticker=latest[a]['ticker'], rank=r['rank'], roster=quarter,
                                  status=state, observation=d, evidence=code, price_gap=reason, **ev))
    if len(final) != len(latest) or any(
            totals[k]['unclassified'] != v['unclassified'] for k,v in sample['themes'].items()):
        raise ValueError('Industry gap counts disagree with pre-fit audit')
    if stamp(path) != spec['filings']:
        raise ValueError('Industry database changed')
    if not intervals:
        raise ValueError('No reviewable equity intervals')
    keys = sorted({k for row in intervals.values() for k in row})
    ordered = [{k:r.get(k) for k in keys} for r in intervals.values()]
    dest = folder/'evidence.parquet'
    pq.write_table(pa.Table.from_pylist(ordered), dest, compression='zstd')
    storage.write(folder/'review.json', dict(spec=spec, identity=storage.digest(spec), universe=status,
        security_count=len({r['asset'] for r in ordered}), totals=totals, groups=len(ordered),
        day=meta['last_decision'], latest=sorted(final,key=lambda r:r['rank']),
        sha256=storage.file_hash(dest), admissions=0))


def stamp(path):
    return dict(file=path.name, size=path.stat().st_size, modified=path.stat().st_mtime_ns)


def review(layout, key):
    meter = JobMeter()
    path = safe_child(layout.data,'T3','sec-filing-industry.sqlite3')
    source = broad.source(layout, key)
    common = broad.directory(layout, source)
    meta = broad.checked(common, source)
    spec = dict(protocol=RULE, source=meta['id'], coverage=meta['daily']['coverage_sha256'],
                filings=stamp(path), code=[storage.file_hash(p) for p in (__file__, supply.disclosed.__file__)])
    dest = layout.path('results','development','t3',NAME,storage.digest(spec))
    with study.track(layout.scope('training','development'),'fit',spec) as trial:
        print('registered',trial.key,trial.attempt,flush=True)
        new = storage.publish(dest, lambda f: build(f, layout, spec, source, path, common))
        report = storage.read(dest/'review.json')
        if (report['identity'] != storage.digest(spec) or storage.digest(report['spec']) != report['identity']
                or report['sha256'] != storage.file_hash(dest/'evidence.parquet') or report['admissions'] != 0):
            raise ValueError('Changed industry review')
        trial.result = dict(report=str(dest/'review.json'), sha256=storage.file_hash(dest/'review.json'),
                            new_fits=0, new_bytes=storage.tree_bytes(dest) if new else 0,
                            union=report['totals']['union'], resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cash-evidence', required=True)
    review(pipeline.LAYOUT, parser.parse_args().cash_evidence)
