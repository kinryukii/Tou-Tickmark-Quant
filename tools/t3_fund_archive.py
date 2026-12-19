"""Bounded historical SEC N-PORT series catalog for the T3 research hierarchy."""
import argparse
import json
import re

from tickmark import pipeline, storage, study
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tools import t3_archive_ranges as ranges
from tools.t3_archive_ranges import (BASE, PIN, CUTOFF, QUARTERS, bounds, Columns, as_date, publish, verified)

CATALOG = 'subsector-fund-series-v1'
FILTER = (r'semiconductor|software|robot|cyber|cloud|internet|digital infrastructure|data cent'
          r'|artificial intelligence|AI\s*(?:&|and)|telecom|communication|video gam|esport|e-sport'
          r'|digital econom|5G|nextg|next generation|gaming|networking|AI technology|tech.*innov')
ACC = 'ACCESSION_NUMBER'


def folder(layout, name, key, part):
    bounds(part)
    return safe_child(layout.data, 'T3', name, key, part)


def check_dates(submission, part):
    lo, hi = bounds(part)
    for i in range(submission.meta.num_row_groups):
        for name in ('FILING_DATE', 'REPORT_DATE'):
            stats = submission.col(i, name).statistics
            if not stats or not stats.has_min_max or as_date(stats.max) >= hi or (
                    name == 'FILING_DATE' and as_date(stats.min) < lo):
                raise ValueError(f'Unverified archive clock {part} {name}')


def projection(source, part):
    sub = Columns(source, 'SUBMISSION', part)
    check_dates(sub, part)
    forms = {}
    for r in sub.rows([ACC, 'FILING_DATE', 'SUB_TYPE', 'REPORT_DATE']):
        if r['SUB_TYPE'] not in ('NPORT-P', 'NPORT-P/A') or not r['REPORT_DATE']:
            continue
        a, d, filed = r[ACC], as_date(r['REPORT_DATE']), as_date(r['FILING_DATE'])
        if a in forms or not d <= filed < CUTOFF:
            raise ValueError(f'Ambiguous clock {part} {a}')
        if d > '2019-08-31':
            forms[a] = dict(accession=a, report_date=d, filed=filed, form=r['SUB_TYPE'])
    info = Columns(source, 'FUND_REPORTED_INFO', part)
    selected = {}
    for r in info.rows([ACC, 'SERIES_NAME', 'SERIES_ID']):
        a, name = r[ACC], ' '.join((r['SERIES_NAME'] or '').split())
        if a in forms and re.search(FILTER, name, re.I) and r['SERIES_ID']:
            if a in selected:
                raise ValueError('Duplicate fund series')
            selected[a] = dict(**forms[a], series=r['SERIES_ID'], name=name)
    trust = Columns(source, 'REGISTRANT', part)
    for r in trust.rows([ACC, 'CIK']):
        if r[ACC] in selected:
            selected[r[ACC]]['cik'] = str(int(r['CIK'])).zfill(10)
    if not selected or not all(r.get('cik') for r in selected.values()):
        raise ValueError(f'Missing series identities in {part} ({len(forms)} forms)')
    return [selected[k] for k in sorted(selected)], {x.role: x.footer for x in (sub, info, trust)}


def catalog_id():
    return storage.digest(dict(archive=BASE, earliest_exclusive='2019-08-31', filter=FILTER,
                               gate='public NPORT-P and amendments only', version=CATALOG))


def acquire(parts, name, key, make, protocol, code):
    meter, layout = JobMeter(), pipeline.LAYOUT
    spec = dict(protocol=dict(target='T3', phase='historical_fund_supply_only', no_training=True,
                design=name, cutoff=CUTOFF, partitions=list(parts), **protocol),
                archive=BASE, data_id=key, code=[storage.file_hash(f) for f in (*code, ranges.__file__)])
    with study.track(layout.scope('training', 'development'), 'fit', spec) as trial:
        print('registered', trial.key, trial.attempt, key, flush=True)
        receipts, count, size, network = {}, 0, 0, 0
        for part in parts:
            dest = folder(layout, name, key, part)
            meta, fresh = publish(dest, key, part, make)
            receipts[part] = meta['sha256']
            if fresh:
                count += 1
                size += sum((dest / x).stat().st_size for x in ('rows.json', 'manifest.json'))
                network += meta['download_bytes']
                print(part, meta['rows'], meta['requests'], meta['download_bytes'], meter.snapshot()['elapsed_s'], flush=True)
        trial.result = dict(new_fits=0, new_partitions=count, bytes=size, download_bytes=network,
                            receipts=receipts, resources=meter.snapshot())
        print(json.dumps({k: v for k, v in trial.result.items() if k != 'receipts'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('quarters', nargs='+', choices=QUARTERS)
    args = parser.parse_args()
    acquire(sorted(set(args.quarters)), CATALOG, catalog_id(), projection,
            dict(purpose='discover historical fund series, not stock membership', filter=FILTER), [__file__])
