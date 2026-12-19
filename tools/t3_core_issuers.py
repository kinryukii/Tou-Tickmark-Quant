"""Historical SEC filing header evidence, tied to the same traded and reported US security."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import re
from time import sleep
from urllib.error import HTTPError
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

from tickmark import data, pipeline, storage, study, t3_sec_fundamentals as sec
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tools import t3_sector_membership as sector

NAME = 'core-issuer-sic-v1'
LIMIT = data.HARD_STOP
NY = ZoneInfo('America/New_York')
RULE = dict(design=NAME, target='T3', phase='issuer_evidence_only', cutoff=LIMIT,
            no_training=True, training_admission=False, sector_assignment=False,
            source=sec.MIRROR, policy='exact traded and reported CUSIP and SEC registrant. SIC is issuer evidence only',
            clock='Later of original filing and source day, following day 05:00 UTC. No pre-filing backfill.')


def fetch(url, *, max_attempts=3):
    if not url.startswith(sec.MIRROR+'Archives/edgar/data/') or '..' in url:
        raise ValueError('Unapproved evidence URL')
    for attempt in range(max_attempts):
        try:
            return sec._read_url(url)
        except (OSError, HTTPError) as exc:
            if attempt+1==max_attempts or getattr(exc,'code',0) in (403,404):
                raise
            sleep(3*(attempt+1))


def urls(cik, accession):
    if not re.fullmatch(r'[1-9][0-9]{0,9}',cik) or not sec.ACCESSION.fullmatch(accession):
        raise ValueError('Invalid SEC identity')
    suffix = f"Archives/edgar/data/{cik}/{accession.replace('-', '')}/{accession}-index.htm"
    return 'https://www.sec.gov/'+suffix, sec.MIRROR+suffix


def header(blob, cik, accession, form=None, filed=None):
    """A mirror hit alone is insufficient. Reconcile accession, filer, form, public day and SIC."""
    soup = BeautifulSoup(blob,'html.parser')
    title = soup.title.get_text(' ',strip=True) if soup.title else ''
    article = ' '.join(' '.join(soup.stripped_strings).split())
    fields = {a.get_text(strip=True):a.find_next_sibling().get_text(' ',strip=True)
              for a in soup.select('.infoHead') if a.find_next_sibling()}
    report = fields.get('Filing Date','')
    accepted = fields.get('Accepted','')
    found = {str(int(x)) for x in re.findall(r'\bCIK\s*:\s*(\d{1,10})\b',article)}
    forms = set(re.findall(r'\bType:\s*([0-9A-Z/-]+)\s*\|',article))
    codes = {a.get_text(strip=True) for a in soup.select('a[href*="SIC="]')}
    if (accession not in title or found != {str(int(cik))} or len(forms)!=1
            or not re.fullmatch(r'20\d\d-\d\d-\d\d',report) or not '2019-01-01' <= report < LIMIT
            or (filed and report!=filed) or (form and forms!={form})
            or not re.fullmatch(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d',accepted)
            or accepted[:10]>report or accepted[:10]>=LIMIT or len(codes)!=1
            or not re.fullmatch(r'\d{4}',next(iter(codes)))):
        raise ValueError('Unverified SEC header '+accession)
    clock = datetime.fromisoformat(accepted).replace(tzinfo=NY).astimezone(timezone.utc).isoformat()
    if clock>=LIMIT:
        raise ValueError('Late SEC timestamp')
    official,mirror = urls(cik,accession)
    return dict(filed=report, accepted=clock, form=next(iter(forms)), sic=next(iter(codes)),
                url=official, mirror=mirror, document_sha256=hashlib.sha256(blob).hexdigest())


def input_files(layout):
    if pipeline.CUTOFF!=LIMIT:
        raise ValueError('Invalid development boundary')
    files = sec._partition_paths(layout,LIMIT)
    available = {year:p for year,p in files.items() if p.is_file()}
    if not available or set(available)!=set(range(min(available),int(LIMIT[:4]))):
        raise ValueError('Gap inside delivered SEC event partitions')
    return available


def inventory(layout):
    return {str(y): dict(source=p.relative_to(layout.data).as_posix(), size=p.stat().st_size,
                 modified=p.stat().st_mtime_ns) for y,p in input_files(layout).items()}


def issuer_rows(layout, tickers):
    records = defaultdict(dict)
    identity = defaultdict(set)
    upper = sec.methods._utc(LIMIT,cutoff=True)
    for year,file in input_files(layout).items():
        with file.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                name = row['symbol']
                if (name not in tickers or row['traded_cusip']!=row['holding_cusip']
                        or not sector.cusip_ok(row['holding_cusip'])
                        or row['sec_public_filing_day'][:4]!=str(year)
                        or row['sec_public_filing_day']>=LIMIT or row['known_from_et']>=LIMIT):
                    continue
                clk = sec._timing(row,upper)
                if not clk:
                    continue
                a, cik, asset = row['accession'],str(int(row['issuer_cik'])),row['holding_cusip']
                url = urls(cik,a)[0].rsplit('/',1)[0]+'/'
                if not row['source_url'].startswith(url):
                    raise ValueError('Event identity disagreement')
                identity[name].add((cik,asset))
                entry = dict(ticker=name,asset=asset,cik=cik,accession=a,form=row['form'],
                             filed=clk['public_filing_day'],known=clk['known_at'],
                             accepted=clk['accepted_at'],quarter=row['quarter'],filing=row['source_url'])
                if records[name].setdefault(a,entry)!=entry:
                    raise ValueError('Conflicting SEC event clock or security')
    if set(identity)!=set(tickers) or any(len(v)!=1 for v in identity.values()):
        raise ValueError('Missing or ambiguous security identifiers')
    return {t:sorted(v.values(),key=lambda r:(r['filed'],r['accession'])) for t,v in records.items()}


def folder(layout, items):
    identity = storage.digest(dict(protocol=RULE, records=items))
    return safe_child(layout.data,'T3',NAME,identity)


def match(row):
    raw = fetch(urls(row['cik'],row['accession'])[1])
    item = header(raw,row['cik'],row['accession'],row['form'],row['filed'])
    if data._stamp(row['accepted'])!=data._stamp(item['accepted']) or item['accepted']>=row['known']:
        raise ValueError('Changed SEC acceptance time '+row['accession'])
    return {**row,**item}


def verify(path, items):
    meta=storage.read(safe_child(path,'manifest.json'))
    file=safe_child(path,'rows.json')
    if (meta['id']!=path.name or meta['source']!=storage.digest(items) or meta['policy']!=RULE
            or storage.file_hash(file)!=meta['sha256']):
        raise ValueError('Unbound issuer evidence')
    rows=storage.read(file)
    for r,q in zip(rows,items,strict=True):
        if (any(r[k]!=q[k] for k in ('accession','asset','filed','form','cik','quarter','ticker','known'))
                or not r['accepted']<r['known']<LIMIT or data._stamp(r['accepted'])!=data._stamp(q['accepted'])
                or not re.fullmatch(r'\d{4}',r['sic']) or r['url']!=urls(q['cik'],q['accession'])[0]):
            raise ValueError('Invalid as-filed issuer proof')
    return rows


def run(layout, tickers):
    meter=JobMeter()
    spec=dict(protocol=RULE,tickers=sorted(tickers),events=inventory(layout),
              code=[storage.file_hash(p) for p in (__file__,sec.__file__)])
    with study.track(layout.scope('training','development'),'fit',spec) as trial:
        print('registered',trial.key,trial.attempt,flush=True)
        records=issuer_rows(layout,tickers)
        receipts={}
        size=0
        for name in tickers:
            items=records[name]
            path=folder(layout,items)
            def build(work):
                values=[match(r) for r in items]
                storage.write(work/'rows.json',values)
                storage.write(work/'manifest.json',dict(id=path.name,policy=RULE,source=storage.digest(items),
                              sha256=storage.file_hash(work/'rows.json'),files=spec['events'],code=spec['code']))
            new=storage.publish(path,build)
            rows=verify(path,items)
            if new:
                size+=storage.tree_bytes(path)
            receipts[name]=dict(key=path.name,rows=len(rows),codes=dict(Counter(r['sic'] for r in rows)),
                                sha256=storage.file_hash(path/'rows.json'),latest=rows[-1]['filed'])
            print(name,len(rows),receipts[name]['codes'],rows[-1]['filed'],new,flush=True)
        if spec['events']!=inventory(layout):
            raise ValueError('SEC inventory changed')
        trial.result=dict(new_fits=0,deliveries=receipts,bytes=size,resources=meter.snapshot())
        print(json.dumps(dict(new_bytes=size,rows=sum(v['rows'] for v in receipts.values()))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('symbols',nargs='+')
    run(pipeline.LAYOUT,list(dict.fromkeys(p.parse_args().symbols)))
