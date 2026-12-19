"""Independent EDGAR master-index clock check. No present-day holdings or ticker-based joins."""
import argparse
from collections import Counter
import json
import re

import pyarrow as pa
import pyarrow.compute as pc

from tickmark import pipeline, storage, study
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tools import t3_archive_ranges as archive, t3_fund_holdings as holdings

NAME = 'subsector-edgar-index-v1'
FORMS = ('NPORT-P', 'NPORT-P/A')
CIKS = sorted({cik for cik, _ in holdings.IDENTITIES.values()})


def identity():
    return storage.digest(dict(version=NAME, source=archive.INDEX, ciks=CIKS, forms=FORMS,
                               lower='2019-10-01', upper=archive.CUTOFF))


def folder(layout, year):
    if year not in archive.YEARS:
        raise ValueError('Expected a completed development index year')
    return safe_child(layout.data, 'T3', NAME, identity(), year)


def extract(source, year):
    index = archive.Columns(source, 'MASTER', year)
    for i in range(index.meta.num_row_groups):
        s = index.col(i, 'date_filed').statistics
        if (not s or not s.has_min_max or not year + '-01-01' <= archive.as_date(s.min)
                <= archive.as_date(s.max) <= year + '-12-31' < archive.CUTOFF):
            raise ValueError('Unverified EDGAR master clock ' + year)
    seen = {}
    for i in range(index.meta.num_row_groups):
        forms = index.group(i, ['form_type']).column('form_type')
        mask = pc.is_in(forms, value_set=pa.array(FORMS, type=forms.type))
        if not pc.any(mask).as_py():
            continue
        rows = index.group(i, ['cik', 'date_filed', 'filename']).filter(mask)
        for r, form in zip(rows.to_pylist(), pc.filter(forms, mask).to_pylist(), strict=True):
            cik = str(int(r['cik'])).zfill(10)
            if cik not in CIKS:
                continue
            day = archive.as_date(r['date_filed'])
            if day < '2019-10-01':
                continue
            match = re.search(r'(?:^|/)(\d{10}-\d{2}-\d{6})\.(?:txt|html?)$', r['filename'], re.I)
            if not match or not day.startswith(year + '-') or day >= archive.CUTOFF:
                raise ValueError('Unrecognized master index identifier or clock')
            accession = match.group(1)
            item = dict(accession=accession, form=form, cik=cik, filed=day)
            if seen.setdefault(accession, item) != item:
                raise ValueError('Conflicting EDGAR index rows')
    if not seen:
        raise ValueError('Empty master-index projection')
    return [seen[a] for a in sorted(seen)], dict(footer=index.footer, ciks=CIKS, forms=FORMS,
                                                 implementation=storage.file_hash(__file__))


def status(layout):
    proof, missing = {}, []
    for y in archive.YEARS:
        path = folder(layout, y)
        if not path.is_dir():
            missing.append(y)
            continue
        meta = archive.verified(path, identity(), y)
        if meta['archive'] != archive.INDEX:
            raise ValueError('Unbound EDGAR master mirror')
        proof[y] = meta['sha256']
    return dict(key=identity(), partitions=proof, missing=missing)


def lookup(layout, receipt):
    if receipt['missing'] or status(layout) != receipt:
        raise ValueError('Incomplete secondary index delivery')
    values = {}
    for year in receipt['partitions']:
        for r in storage.read(safe_child(folder(layout, year), 'rows.json')):
            if not r['filed'].startswith(year + '-') or r['filed'] >= archive.CUTOFF:
                raise ValueError('Unbounded EDGAR index')
            if r['accession'] in values:
                raise ValueError('Ambiguous EDGAR accession')
            values[r['accession']] = r
    return values


def check(events, index):
    stats = Counter()
    for event in events:
        found = index.get(event['accession'])
        if found is None:
            stats['absent'] += 1
        elif any(found[k] != event[k] for k in ('filed', 'cik', 'form')):
            stats['conflict'] += 1
        else:
            stats['matched'] += 1
    return dict(stats)


def run(layout, years):
    meter = JobMeter()
    protocol = dict(target='T3', phase='master_index_supply_only', cutoff=archive.CUTOFF,
                    historical=True, no_training=True, scope='trust, form, accession and filing date',
                    since='2019-10-01', years=years, registrants=CIKS, forms=FORMS)
    spec = dict(protocol=protocol, archive=archive.INDEX, data_id=identity(),
                code=[storage.file_hash(f) for f in (__file__, archive.__file__)])
    with study.track(layout.scope('training','development'), 'fit', spec) as trial:
        print('registered', trial.key, trial.attempt, identity(), flush=True)
        added = network = size = 0
        checks = {}
        for year in years:
            dest = folder(layout, year)
            meta, fresh = archive.publish(dest, identity(), year, extract, origin=archive.INDEX)
            checks[year] = meta['sha256']
            if fresh:
                added += 1
                network += meta['download_bytes']
                size += storage.tree_bytes(dest)
                print(year, meta['rows'], meta['download_bytes'], meter.snapshot()['elapsed_s'], flush=True)
        trial.result = dict(new_fits=0, new_partitions=added, bytes=size, download_bytes=network,
                            receipts=checks, resources=meter.snapshot())
        print(json.dumps({k:v for k,v in trial.result.items() if k != 'receipts'}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('years', nargs='+', choices=archive.YEARS)
    run(pipeline.LAYOUT, sorted(set(p.parse_args().years)))
