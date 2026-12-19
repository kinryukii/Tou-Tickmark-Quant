"""Historical fund holdings only. Never substitute today's tickers for as-filed securities."""
import argparse
from collections import Counter
from datetime import date, timedelta
from math import isfinite
import re

import pyarrow as pa
import pyarrow.compute as pc

from tickmark import pipeline, storage
from tickmark.layout import market_data_directory, safe_child
from tools import t3_fund_archive as archive, t3_sector_membership as broad

NAME = 'subsector-nport-public-v1'
# SEC trust and series identifiers, not portfolio positions. HACK changed trusts.
SERIES = {
    'SOXX': ('1100663', '004354'), 'SMH': ('1137360', '034411'), 'XSD': ('1064642', '010020'),
    'SOXQ': ('1378872', '072470'), 'PSI': ('1209466', '003032'),
    'XSW': ('1064642', '012329'), 'IGV': ('1100663', '004355'),
    'SKYY': ('1364608', '033237'), 'CLOU': ('1432353', '065121'), 'WCLD': ('1350487', '066390'),
    'IHAK': ('1100663', '065015'), 'CIBR': ('1364608', '050385'), 'BUG': ('1432353', '066713'),
    'HACK': ('1633061', '082278'), 'HACK_OLD': ('1467831', '047480'),
    'BOTZ': ('1432353', '054693'), 'ROBO': ('1452937', '042659'), 'ROBT': ('1552740', '061316'),
    'ARTY': ('1100663', '062201'), 'AIQ': ('1432353', '061326'),
    'FDN': ('1329377', '012479'), 'PNQI': ('1209466', '012109'),
    'ESPO': ('1137360', '062930'), 'HERO': ('1432353', '066518'),
    'NXTG': ('1364608', '030172'), 'XTL': ('1064642', '012323'),
    'DTCR': ('1432353', '069709'), 'SRVR': ('1616668', '061573'),
}
IDENTITIES = {'S000' + number: (cik.zfill(10), ticker.split('_')[0]) for ticker, (cik, number) in SERIES.items()}
CLOCK = 'NPORT-P(/A) filed date + 1 NY calendar day at midnight; mirror proxy, no first-publication assertion'
METHOD = 'exact trust and SEC series, complete filed portfolio; long positive EC, valid CUSIP check digit; reserve unresolved'
ACC = archive.ACC


def identity(layout):
    receipt = safe_child(market_data_directory(layout.data, 'tech_etf_daily'), 'source.json')
    source = storage.read(receipt)
    groups = source['group_symbols']
    if (source['development_end_exclusive'] != archive.CUTOFF or source['training_admission'] is not False
            or source['scope'] != 'development_source_archive'
            or {e for group in groups.values() for e in group} != {x[1] for x in IDENTITIES.values()}):
        raise ValueError('T2 fund family mismatch')
    return dict(version=NAME, catalog=archive.catalog_id(), series=IDENTITIES, clock=CLOCK, selection=METHOD,
                cohorts=groups, release=storage.file_hash(receipt), legacy_supplement='exact SEC series formerly outside name filter')


def supplemental(source, part, existing):
    """Resolve predecessor names and a data-infrastructure series omitted by the discovery filter."""
    missing = set(IDENTITIES) - {r['series'] for r in existing}
    if not missing:
        return []
    info = archive.Columns(source, 'FUND_REPORTED_INFO', part)
    additional = {r[ACC]: r for r in info.rows([ACC, 'SERIES_ID', 'SERIES_NAME'])
                  if r['SERIES_ID'] in missing}
    if not additional:
        return []
    trust = archive.Columns(source, 'REGISTRANT', part)
    registered = {r[ACC]: str(int(r['CIK'])).zfill(10) for r in trust.rows([ACC, 'CIK']) if r[ACC] in additional}
    sub = archive.Columns(source, 'SUBMISSION', part)
    archive.check_dates(sub, part)
    rows = []
    for r in sub.rows([ACC, 'FILING_DATE', 'SUB_TYPE', 'REPORT_DATE']):
        a = r[ACC]
        if a not in additional or r['SUB_TYPE'] not in ('NPORT-P', 'NPORT-P/A') or not r['REPORT_DATE']:
            continue
        report, filed = archive.as_date(r['REPORT_DATE']), archive.as_date(r['FILING_DATE'])
        if report > '2019-08-31':
            rows.append(dict(accession=a, name=additional[a]['SERIES_NAME'], series=additional[a]['SERIES_ID'],
                             form=r['SUB_TYPE'], cik=registered[a], filed=filed, report_date=report))
    return rows


def filings(source, part):
    lo, hi = archive.bounds(part)
    catalog = archive.catalog_id()
    dest = archive.folder(pipeline.LAYOUT, archive.CATALOG, catalog, part)
    receipt = archive.verified(dest, catalog, part)
    entries = [r for r in storage.read(dest / 'rows.json') if r['series'] in IDENTITIES]
    entries += supplemental(source, part, entries)
    selected = {}
    for row in entries:
        cik, ticker = IDENTITIES[row['series']]
        a, filed = row['accession'], row['filed']
        if (cik != row['cik'] or a in selected or not re.fullmatch(r'\d{10}-\d{2}-\d{6}', a)
                or row['form'] not in ('NPORT-P', 'NPORT-P/A') or not lo <= filed < hi
                or not '2019-08-31' < row['report_date'] <= filed):
            raise ValueError(f'Identity or public date mismatch in {part}/{a}')
        visible = (date.fromisoformat(filed) + timedelta(days=1)).isoformat()
        if visible < archive.CUTOFF:
            selected[a] = dict(**row, ticker=ticker, published_at=broad.local_time(visible))
    if not selected:
        raise ValueError(f'Empty catalog {part}')
    return selected, receipt['sha256']


def candidates(table, i, keys):
    """Prune only on a trustworthy min/max. Equality still checked at the row level."""
    stat = table.col(i, ACC).statistics
    if stat and stat.has_min_max:
        return [k for k in keys if stat.min <= k <= stat.max]
    return list(keys)


def positions(table, selected, part):
    counts = Counter()
    equity, unknown = Counter(), Counter()
    stocks = {a: set() for a in selected}
    scanned = matched = 0
    for i in range(table.meta.num_row_groups):
        keys = candidates(table, i, selected)
        if not keys:
            continue
        scanned += 1
        ids = table.group(i, [ACC]).column(ACC)
        mask = pc.is_in(ids, value_set=pa.array(keys, type=ids.type))
        if not pc.any(mask).as_py():
            continue
        matched += 1
        cols = ['ISSUER_CUSIP', 'BALANCE', 'PAYOFF_PROFILE', 'ASSET_CAT']
        block = table.group(i, cols).filter(mask)
        for a, r in zip(pc.filter(ids, mask).to_pylist(), block.to_pylist(), strict=True):
            counts[a] += 1
            if r['ASSET_CAT'] != 'EC' or str(r['PAYOFF_PROFILE']).upper().startswith('S'):
                continue
            v = float(r['BALANCE'] or 0)
            if not isfinite(v) or v <= 0:
                continue
            equity[a] += 1
            cusip = str(r['ISSUER_CUSIP'] or '').strip().upper()
            if not broad.cusip_ok(cusip) or cusip == '000000000':
                unknown[a] += 1
            else:
                stocks[a].add(cusip)
    out = []
    for a in sorted(selected):
        if not counts[a]:
            raise ValueError(f'No holdings delivered for {part}/{a}')
        out.append(dict(**selected[a], reported=counts[a], equity=equity[a], unknown=unknown[a],
                        holdings=sorted(stocks[a])))
    return out, dict(footer=table.footer, groups=table.meta.num_row_groups, checked=scanned, matched=matched)


def projection(source, part):
    selected, digest = filings(source, part)
    table = archive.Columns(source, 'FUND_REPORTED_HOLDING', part)
    rows, meta = positions(table, selected, part)
    return rows, dict(series_catalog=digest, holdings=meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('quarters', nargs='+', choices=archive.QUARTERS)
    parts = sorted(set(parser.parse_args().quarters))
    plan = identity(pipeline.LAYOUT)
    archive.acquire(parts, NAME, storage.digest(plan), projection, plan, [__file__, archive.__file__, broad.__file__])


if __name__ == '__main__':
    main()
