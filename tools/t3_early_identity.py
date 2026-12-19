"""Recover historical SPDR membership proxies using *independent* CUSIP and period-price evidence."""
from collections import Counter,defaultdict
from datetime import date,datetime,timedelta
from decimal import Decimal
from hashlib import sha256
import csv
import gzip
import json
import re

from lxml import html,etree
import pyarrow.parquet as pq

from tickmark import storage,study,data
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tickmark.t3_peer_groups import MAX_REPORT_AGE
from tools import t3_sector_membership as members

NAME='early-spdr-security-v1'
FOLDER='sector-spdr-pre-nport'
LIMIT='2020-01-01'
RULE=dict(target='T3',design=NAME,cutoff_exclusive=LIMIT,scope='historical classification only, zero fits',
          attribution='published ETF holdings proxy, not continuous index constituent evidence',
          identifier='verified quarter security ID + uniquely resolved normalized issuer/class plus contemporaneous common-stock price in independent 13F submissions',
          require_distinct_managers=2,minimum_filing_shares=1000,
          price_tolerance='one-half USD on ETF valuation and $500 on each 13F reported in thousands, plus half cent per share; cap 2 cents',
          release='later of conservatively released roster and NY midnight following acceptance of latest complete SPDR schedule and corroborating filings',
          max_age_days=MAX_REPORT_AGE,conflicts='exclude conflicting share classes, multiple admissible IDs and cross-sector portfolios',
          gaps='no name-only assignments, no carry through newer conflicting or missing reports, no inferred constituents',
          universe='verified 2013Q2 to 2019Q1 original holdings filings, historical development proxy only')


def hashbytes(value):
    return sha256(value).hexdigest()


def readcsv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def folder(layout,key):
    return safe_child(layout.data,'T3',NAME,key)


def period(day):
    d=date.fromisoformat(day)
    return f'{d.year}Q{(d.month-1)//3+1}'


def raw_folder(layout):
    return safe_child(layout.data,'T3',FOLDER)


def identity(layout):
    root=raw_folder(layout)
    meta=storage.read(safe_child(root,'evidence-index.json'))
    if (meta['max_filing_date_exclusive']>LIMIT or meta['end_inclusive']>=LIMIT or meta['errors']
            or meta['kind']!='issuer_as_filed_historical_portfolio_reports'):
        raise ValueError('Unexpected fund schedule')
    files={}
    for item in meta['reports']:
        q=period(item['period_end'])
        if not (item['period_end']<item['accepted_at_utc']<LIMIT and item['filed_date']<LIMIT):
            raise ValueError('Invalid filing bound')
        if q<'2013Q2':
            continue
        base=safe_child(layout.data,'13F名单','历史申报依据',q)
        if q in files:
            raise ValueError('Ambiguous reporting period')
        files[q]={s:storage.file_hash(safe_child(base,s)) for s in (
                    '名册核验回执.json','申报来源.csv','candidate_identity.parquet')}
    return dict(protocol=RULE,issuer=storage.digest(meta),sources=files,code=storage.file_hash(__file__))


def normalize(text):
    """Match whole names, with deterministic legal abbreviations; no fuzzy or substring matching."""
    s=text.upper().replace('&',' AND ').replace("'",'').replace('’','')
    s=re.sub(r'\s*\([A-Z]\)\s*$','',s)
    s=re.sub(r'[^\w]+',' ',s,flags=re.ASCII).strip()
    words=s.split()
    if words and words[0]=='THE':
        words=words[1:]
    mapping={'INCORPORATED':'INC','CORPORATION':'CORP','COMPANY':'CO','LIMITED':'LTD',
             'INTERNATIONAL':'INTL','TECHNOLOGIES':'TECH','TECHNOLOGY':'TECH',
             'HOLDINGS':'HLDGS','GROUP':'GRP','SYSTEMS':'SYS','SERVICES':'SVCS'}
    return ''.join(mapping.get(w,w) for w in words)


def legal(text):
    m=re.search(r'\b(?:CLASS|CL)\s*[-. ]?\s*([A-Z0-9])\b',text.upper())
    issuer=re.sub(r'\b(?:CLASS|CL)\s*[-. ]?\s*[A-Z0-9]\b','',text,flags=re.I)
    return normalize(issuer),m.group(1) if m else None


def valuations(blob):
    """Issuer-level common-share rows. Require both an integer share count and an integer value."""
    root=html.fromstring(blob)
    found=defaultdict(set)
    for tr in root.xpath('//tr'):
        cells=[' '.join(cell.text_content().replace('\xa0',' ').split()) for cell in tr.xpath('./th|./td')]
        values=[s for s in cells if s and s!='$' and not re.fullmatch(r'\([a-z]\)',s)]
        if len(values)!=3 or not all(re.fullmatch(r'\$?[\d,]+',s) for s in values[1:]):
            continue
        shares,total=(int(s.lstrip('$').replace(',','')) for s in values[1:])
        if shares>0 and total>0:
            found[legal(values[0])].add((shares,total))
    return found


def xml_positions(raw):
    """Exclude options and nonshare holdings. Entity and network expansion are disabled."""
    pattern=rb'<(?:[\w.-]+:)?infoTable\b[^>]*>(.*?)</(?:[\w.-]+:)?infoTable\s*>'
    for group in re.finditer(pattern,raw,flags=re.I|re.S):
        body=re.sub(rb'<(/?)[\w.-]+:',rb'<\1',group.group(1))
        record=etree.fromstring(b'<infoTable>'+body+b'</infoTable>',
                    parser=etree.XMLParser(resolve_entities=False,no_network=True))
        def one(key):
            return (record.findtext('.//'+key) or '').strip().upper()
        if one('putCall') or one('sshPrnamtType')!='SH':
            yield None
            continue
        asset=one('cusip')
        shares=int(Decimal(one('sshPrnamt') or '0'))
        total=int(Decimal(one('value') or '0')*1000)
        if (not members.cusip_ok(asset) or shares<RULE['minimum_filing_shares'] or total<=0):
            yield None
            continue
        yield asset,shares,total,one('nameOfIssuer'),one('titleOfClass')


def public_after(stamp):
    first=date.fromisoformat(stamp[:10])+timedelta(days=1)
    return data._stamp(members.local_time(first.isoformat()))


def corroboration(root,q,end):
    base=safe_child(root,'13F名单','历史申报依据',q)
    verification=storage.read(safe_child(base,'名册核验回执.json'))
    path=safe_child(base,'candidate_identity.parquet')
    if (verification['status']!='verified' or verification['report_period']!=end or
            verification['quarter']!=q or verification['public_date']>=LIMIT or
            verification['files_sha256']['candidate_identity.parquet']!=storage.file_hash(path)):
        raise ValueError('Invalid contemporaneous security verification '+q)
    rows=pq.read_table(path,columns=['cusip','issuer','company','title','ticker','security_type',
                 'source','source_date','ftd_date','ftd_ticker','identity_status'],use_threads=False,
                 filters=[('quarter','=',q),('source_date','<=',end),('ftd_date','<=',end)])
    names=defaultdict(dict)
    for r in rows.to_pylist():
        asset=r['cusip']
        if (not members.cusip_ok(asset) or r['identity_status']!='verified' or not r['ticker']
                or not r['source'] or not r['source_date'] or not r['ftd_date'] or not r['ftd_ticker']
                or r['security_type']!='Common / ordinary equity'):
            continue
        for field in ('company','issuer'):
            key,cls=legal(r[field] or '')
            if key:
                names[key][asset]=dict(ticker=r['ticker'],source=r['source'],asof=r['source_date'],
                    ftd_date=r['ftd_date'],ftd_ticker=r['ftd_ticker'],class_id=cls or legal(r['title'] or '')[1])
    by_asset=defaultdict(list)
    sources={}
    for src in readcsv(safe_child(base,'申报来源.csv')):
        if src['source_status']!='used':
            continue
        accession=src['accession']
        if (src['quarter']!=q or src['report_period']!=end or not end<src['accepted_at_sec']<LIMIT
                or not re.fullmatch(r'\d{10}-\d{2}-\d{6}',accession)):
            raise ValueError('Invalid contemporaneous filing')
        payload=gzip.decompress(safe_child(base,'原件',accession+'.txt.gz').read_bytes())
        if hashbytes(payload)!=src['sha256']:
            raise ValueError('13F document has changed')
        positions=list(xml_positions(payload))
        if len(positions)!=int(src['raw_entry_count']):
            raise ValueError('13F share reconciliation failed '+accession+' '+str(len(positions)))
        sources[accession]=dict(cik=src['cik'],accepted=src['accepted_at_sec'],sha256=src['sha256'])
        for item in positions:
            if item:
                a,n,v,issuer,cls=item
                by_asset[a].append(dict(cik=src['cik'],accession=accession,
                            shares=n,value_usd=v,known=public_after(src['accepted_at_sec'])))
    return names,by_asset,sources,data._stamp(verification['conservative_available_from_et'])


def price_match(shares,total,reported):
    if min(shares,total,reported['shares'],reported['value_usd'])<=0:
        return False
    n=reported['shares']
    delta=abs(total/shares-reported['value_usd']/n)
    return delta<=min(.02,.005+.5/shares+500/n)+1e-10


def resolve(name,prices,names,positions):
    key,cls=legal(name)
    if not prices:
        return None,'unparsed_or_not_common'
    found=[]
    for a,e in names.get(key,{}).items():
        if cls and e['class_id'] and cls!=e['class_id']:
            continue
        for shares,total in prices:
            witnesses={}
            for r in positions.get(a,()):
                if price_match(shares,total,r):
                    witnesses[r['cik']]=r
            if len(witnesses)>=RULE['require_distinct_managers']:
                found.append(dict(asset=a,proof=e,shares=shares,total_usd=total,
                      checks=sorted(witnesses.values(),key=lambda r:r['accession'])))
    if len(found)==1:
        return found[0],'verified'
    if found:
        return None,'ambiguous_identity'
    return None,'no_independent_price_pair' if names.get(key) else 'no_legal_name'


def build(layout,spec,tmp):
    root=raw_folder(layout)
    index=storage.read(safe_child(root,'evidence-index.json'))
    meta=index['normalized_common_share_memberships']
    path=safe_child(root,meta['path'])
    if storage.digest(index)!=spec['issuer'] or storage.file_hash(path)!=meta['payload_sha256']:
        raise ValueError('Historical fund normalization changed')
    by_report=defaultdict(list)
    with gzip.open(path,'rt',encoding='utf-8-sig') as stream:
        for r in csv.DictReader(stream):
            if not r['report_date']<r['known_at_utc']<LIMIT:
                raise ValueError('Historical disclosure outside bound')
            by_report[r['accession']].append(r)
    audits={}
    receipts={}
    schedules=[]
    for report in index['reports']:
        end=report['period_end']
        q=period(end)
        if q not in spec['sources']:
            continue
        acc=report['accession']
        payload=gzip.decompress(safe_child(root,report['local_gzip']).read_bytes())
        if hashbytes(payload)!=report['raw_html_sha256']:
            raise ValueError('Issuer schedule changed')
        price=valuations(payload)
        names,positions,receipts[q],release=corroboration(layout.data,q,end)
        known=max(public_after(report['accepted_at_utc']),release)
        groups=defaultdict(list)
        counts=Counter()
        for r in by_report[acc]:
            if r['report_date']!=end or data._stamp(r['known_at_utc'])!=data._stamp(report['accepted_at_utc']):
                raise ValueError('Fund date mismatch '+q)
            name=r['security_name_as_filed']
            result,reason=resolve(name,price.get(legal(name)),names,positions)
            counts[reason]+=1
            if result:
                ready=max(known,max(x['known'] for x in result['checks']))
                groups[result['asset']].append(dict(result,issuer=name,sector=r['sector_etf'],known=ready))
        resolved={}
        for asset,values in sorted(groups.items()):
            sectors={v['sector'] for v in values}
            if len(sectors)!=1 or len(values)!=1:
                counts['ambiguous_portfolio']+=1
                continue
            resolved[asset]=values[0]
        audits[q]=dict(counts=counts,sectors=Counter(v['sector'] for v in resolved.values()),rows=len(resolved))
        schedules.append(dict(quarter=q,date=end,accession=acc,known=known,
                     reported_at=report['accepted_at_utc'],members=resolved))
    if storage.digest(identity(layout))!=storage.digest(spec):
        raise ValueError('Unstable historical references')
    storage.write(tmp/'schedules.json',sorted(schedules,key=lambda r:r['date']))
    storage.write(tmp/'filings.json',receipts)
    storage.write(tmp/'manifest.json',dict(id=storage.digest(spec),binding=spec,strict_admission=False,
         hashes={p.name:storage.file_hash(p) for p in tmp.iterdir()},audit=audits))


def verify(layout,key):
    path=folder(layout,key)
    m=storage.read(safe_child(path,'manifest.json'))
    if (m['id']!=key or storage.digest(m['binding'])!=key or m['strict_admission'] is not False
            or any(storage.file_hash(safe_child(path,n))!=v for n,v in m['hashes'].items())):
        raise ValueError('Changed historical evidence')
    return m


def collect(layout):
    spec=identity(layout)
    key=storage.digest(spec)
    dest=folder(layout,key)
    meter=JobMeter()
    with study.track(layout.scope('training','development'),'fit',spec) as trial:
        print('registered',trial.attempt,key,flush=True)
        new=storage.publish(dest,lambda tmp:build(layout,spec,tmp))
        m=verify(layout,key)
        ct,st=Counter(),Counter()
        for values in m['audit'].values():
            ct.update(values['counts'])
            st.update(values['sectors'])
        trial.result=dict(id=key,new_fits=0,new_bytes=storage.tree_bytes(dest) if new else 0,
             issuers=ct,sectors=st,quarters={q:s['rows'] for q,s in m['audit'].items()},resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
