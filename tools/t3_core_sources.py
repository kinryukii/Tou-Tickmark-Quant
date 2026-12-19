"""Independent T3 archive additions. Keep the original sector and peer freezes intact."""
import argparse
from collections import Counter
from datetime import date, timedelta
import json
import re
import shutil
import time

from urllib3.exceptions import HTTPError as TransferError

from tickmark import data, pipeline, storage, study
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tools import (t3_archive_ranges as ranges, t3_fund_archive as archive,
                   t3_fund_holdings as funds, t3_sector_membership as broad,
                   t3_filing_index as index)

NAME = 'core-sector-filings-v1'
MASTER = 'core-sector-index-v1'
# SEC series denote portfolios, including each Vanguard index fund's ETF share class.
VANGUARD = dict(VAW=('52848','004441'), VOX=('52848','004443'), VDE=('52848','004448'),
                 VFH=('52848','004449'), VIS=('52848','004451'), VGT=('52848','004452'),
                 VDC=('52848','004447'), VNQ=('734383','002924'), VPU=('52848','004445'),
                 VHT=('52848','004450'), VCR=('52848','004446'))
TECH = dict(IXN=('1100663','004305'), IYW=('1100663','004329'), IGM=('1100663','004352'),
            FTEC=('945908','042577'), PSCT=('1378872','028301'))
COUNTRY = dict(EIS=('930667','021462'), EWN=('930667','004252'))
SERIES = {'S000'+s: (c.zfill(10), etf) for etf, (c,s) in {**VANGUARD, **TECH, **COUNTRY}.items()}
EXTRA_CIKS = sorted({c for c,_ in SERIES.values()} - set(index.CIKS))
CUTOFF = ranges.CUTOFF
ACC = archive.ACC
RULE = dict(version=NAME, source=ranges.BASE, role='only paired Vanguard series eligible for primary sector evidence',
            corroborating_tech=sorted(TECH), identity_only=sorted(COUNTRY), series=SERIES,
            membership=funds.METHOD, clock=funds.CLOCK, cutoff=CUTOFF,
            use='historical delivery only, no silent change of parent or training admission')


def key():
    return storage.digest(RULE)


def index_key():
    return storage.digest(dict(version=MASTER, archive=ranges.INDEX, forms=index.FORMS,
                               ciks=EXTRA_CIKS, lower='2019-10-01', end=CUTOFF))


def identify(r, trust, hit, part):
    lo, hi = ranges.bounds(part)
    sid = hit['SERIES_ID']
    cik, symbol = SERIES[sid]
    a = r[ACC]
    report, filed = ranges.as_date(r['REPORT_DATE']), ranges.as_date(r['FILING_DATE'])
    if (not re.fullmatch(r'\d{10}-\d{2}-\d{6}', a) or str(int(trust)).zfill(10) != cik
            or not lo <= filed < hi or report > filed or not hit['SERIES_NAME']
            or r['SUB_TYPE'] not in index.FORMS or a != hit[ACC]):
        raise ValueError('Unexpected fund, date, registrant or accession')
    visible = (date.fromisoformat(filed) + timedelta(days=1)).isoformat()
    if report <= '2019-08-31' or visible >= CUTOFF:
        return None
    return dict(series=sid, ticker=symbol, cik=cik, name=' '.join(hit['SERIES_NAME'].split()),
                accession=a, form=r['SUB_TYPE'], filed=filed, report_date=report,
                published_at=broad.local_time(visible))


class RetryReader:
    """Retry only the same vetted byte range when a CDN closes a response mid-read."""
    def __init__(self, source):
        self.source = source

    def chunk(self, link, start, end=None):
        for attempt in range(4):
            try:
                return self.source.chunk(link,start,end)
            except (TransferError, OSError):
                if attempt == 3:
                    raise
                self.source.session.close()
                time.sleep(2 ** attempt)


def master_part(source, year):
    return index.extract(RetryReader(source),year)


def extract(source, part):
    """Bind by exact SEC series and trust, including filings under predecessor names."""
    source = RetryReader(source)
    sub = ranges.Columns(source, 'SUBMISSION', part)
    archive.check_dates(sub, part)
    info = ranges.Columns(source, 'FUND_REPORTED_INFO', part)
    hits = {}
    for r in info.rows([ACC,'SERIES_ID','SERIES_NAME']):
        if r['SERIES_ID'] in SERIES:
            data._insert(hits, r[ACC], r)
    registered = ranges.Columns(source, 'REGISTRANT', part)
    ciks = {}
    for r in registered.rows([ACC,'CIK']):
        if r[ACC] in hits:
            data._insert(ciks, r[ACC], r['CIK'])
    keep = {}
    for r in sub.rows([ACC,'FILING_DATE','REPORT_DATE','SUB_TYPE']):
        a = r[ACC]
        if a not in hits or r['SUB_TYPE'] not in index.FORMS or not r['REPORT_DATE']:
            continue
        entry = identify(r, ciks[a], hits[a], part)
        if entry:
            data._insert(keep,a,entry)
    if not keep:
        raise ValueError('No matched public fund submissions')
    table = ranges.Columns(source,'FUND_REPORTED_HOLDING',part)
    rows, detail = funds.positions(table,keep,part)
    detail['sources'] = {i.role:i.footer for i in (sub,info,registered)}
    detail['vanguard_missing'] = sorted(set(VANGUARD)-{r['ticker'] for r in rows})
    detail['implementation'] = [storage.file_hash(p) for p in (__file__,funds.__file__,archive.__file__)]
    return rows, detail


def master_folder(layout, year):
    if year not in ranges.YEARS:
        raise ValueError('Year outside the development perimeter')
    return safe_child(layout.data, 'T3', MASTER, index_key(), year)


def add_masters(years):
    """Run the legacy annual projection serially with only the missing registrants."""
    meter,layout = JobMeter(),pipeline.LAYOUT
    spec = dict(protocol=dict(target='T3', phase='historical_index_only', design=MASTER,
                cutoff=CUTOFF, years=years, ciks=EXTRA_CIKS, no_training=True),
                data=index_key(), files=[storage.file_hash(p) for p in (__file__,index.__file__,ranges.__file__)])
    with study.track(layout.scope('training','development'),'fit',spec) as trial:
        print('registered',trial.key,trial.attempt,index_key(),flush=True)
        receipts = {}
        count = size = network = 0
        # Only this acquisition CLI runs in its process. Other code sees its original catalog.
        saved = index.CIKS
        try:
            index.CIKS = EXTRA_CIKS
            for year in years:
                dest = master_folder(layout,year)
                receipt, fresh = ranges.publish(dest,index_key(),year,master_part,origin=ranges.INDEX)
                if receipt['archive'] != ranges.INDEX:
                    raise ValueError('Incompatible index archive')
                receipts[year] = receipt['sha256']
                if fresh:
                    count += 1
                    size += storage.tree_bytes(dest)
                    network += receipt['download_bytes']
                print(year,receipt['rows'],fresh,receipt['download_bytes'],flush=True)
        finally:
            index.CIKS = saved
        trial.result = dict(new_fits=0, new_partitions=count, bytes=size, download_bytes=network,
                            receipts=receipts,resources=meter.snapshot())
        print(json.dumps({k:v for k,v in trial.result.items() if k!='receipts'}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('holdings','index'))
    p.add_argument('parts',nargs='+')
    a = p.parse_args()
    parts = list(dict.fromkeys(a.parts))
    if pipeline.CUTOFF!=CUTOFF or set(VANGUARD)!=set(broad.PAIRS.values()):
        raise ValueError('Changed sector roster or cutoff')
    if parts==['all']:
        parts = list(reversed(ranges.QUARTERS if a.stage=='holdings' else ranges.YEARS))
    if not set(parts) <= set(ranges.QUARTERS if a.stage=='holdings' else ranges.YEARS):
        raise ValueError('Unexpected historical partition')
    if shutil.disk_usage(pipeline.LAYOUT.data).free < 1<<28:
        raise ValueError('Insufficient room for a bounded filing delivery')
    if a.stage=='index':
        return add_masters(parts)
    archive.acquire(parts,NAME,key(),extract,dict(core_evidence=RULE),[__file__,funds.__file__,archive.__file__])


if __name__=='__main__':
    main()
