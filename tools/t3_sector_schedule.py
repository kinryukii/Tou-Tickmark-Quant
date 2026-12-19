"""Resolve historical sector schedules by matching stock lines to same-period N-PORT XML."""
import argparse
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal
import hashlib
import re
from urllib.parse import urljoin, parse_qs, urlsplit
from xml.etree import ElementTree as ET

from bs4 import BeautifulSoup

from tickmark import pipeline, storage, study
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tools import t3_core_issuers as sec, t3_core_sources as a

NAME='core-sector-schedules-v1'
CIK='0000205323'
SERIES='S000006011'
ALT_CIK='0000819118'
ALT_SERIES='S000055366'
ALT_NAME='core-sector-schedule-supplement-v1'
ANNUAL=('N-CSR','N-CSRS','N-CSR/A','N-CSRS/A')
YEARS=tuple(y for y in a.ranges.YEARS if y>='2020')
NAMES=dict(ARM='armholdings',ASML='asmlhold',CAMT='camtek',SMTC='semtech',SITM='sitime',COHR='coherent')
LIMIT=a.CUTOFF
RULE=dict(target='T3',design=NAME,phase='industry_evidence_only',no_training=True,cutoff=LIMIT,
          portfolio=SERIES,cik=CIK,strict_admission=False,role='Issuer schedule classification only, never a sector ETF membership.',
          clock='After both filings, and identifier proof, on the next New York day. Do not extend missing schedules.',
          match='Reported common equity, exact CUSIP, US ISIN encoding, or an earlier same-filing CUSIP and ISIN pair. '
                'Same issuer, positive number of shares and same report date, unique sector and industry attachment.')
SECTORS=('communication services','consumer discretionary','consumer staples','energy','financials',
         'health care','industrials','information technology','materials','real estate','utilities')


def compact(text):
    return re.sub('[^a-z0-9]+','',text.casefold())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def isin_ok(value):
    if not re.fullmatch('[A-Z]{2}[A-Z0-9]{9}[0-9]',value or ''):
        return False
    digits=''.join(str(int(c,36)) for c in value)
    return sum(sum(divmod(int(x)*(1+i%2),10)) for i,x in enumerate(reversed(digits)))%10==0


def idxkey(forms):
    return storage.digest(dict(version=a.MASTER,archive=a.ranges.INDEX,forms=forms,ciks=[CIK],
                               lower='2019-10-01',end=LIMIT))


def index(layout,year,forms):
    if year not in YEARS:
        raise ValueError('Out-of-scope index year')
    key=idxkey(forms)
    path=safe_child(layout.data,'T3',a.MASTER,key,year)
    if a.ranges.verified(path,key,year)['archive']!=a.ranges.INDEX:
        raise ValueError('EDGAR index source mismatch')
    pairs={}
    for r in storage.read(path/'rows.json'):
        if (r['cik']!=CIK or r['form'] not in forms or not r['filed'].startswith(year+'-')
                or not r['filed']<LIMIT):
            raise ValueError('Wrong registrant, form or clock')
        q=(int(r['filed'][5:7])-1)//3+1
        if q in pairs:
            raise ValueError('Multiple revisions require resolution')
        pairs[q]=r
    return pairs


def year_entries(layout,year):
    primary=index(layout,year,a.index.FORMS)
    secondary=index(layout,year,ANNUAL)
    if set(primary)!={1,2,3,4} or set(secondary)!={1,3}:
        raise ValueError('Non-standard filing frequency or missing schedule '+year)
    return {year+'Q'+str(q):[r,secondary.get(q)] for q,r in primary.items()}


def info(r):
    acc=r['accession']
    official,mirror=sec.urls(str(int(r['cik'])),acc)
    raw=sec.fetch(mirror)
    bs=BeautifulSoup(raw,'html.parser')
    fields={v.get_text(strip=True):v.find_next_sibling().get_text(' ',strip=True) for v in bs.select('.infoHead')
            if v.find_next_sibling()}
    matter=' '.join(bs.stripped_strings)
    ciks=set(re.findall(r'\bCIK\s*:\s*(\d+)\b',matter))
    form=r['form']
    dt=fields.get('Period of Report','')
    accepted=fields.get('Accepted','')
    if (not bs.title or acc not in bs.title.get_text() or {str(int(c)).zfill(10) for c in ciks}!={r['cik']}
            or fields.get('Filing Date')!=r['filed'] or not accepted[:10]<=r['filed']<LIMIT
            or not re.fullmatch(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d',accepted)
            or not '2019-09-01'<=date.fromisoformat(dt).isoformat()<=r['filed']):
        raise ValueError('Unmatched filer or clock '+acc)
    files={}
    for tr in bs.select('tr'):
        cells=[v.get_text(strip=True) for v in tr.select('td')]
        if len(cells)<4 or cells[3] not in (form,'NPORT-EX') or not tr.select_one('a[href]'):
            continue
        href=tr.select_one('a[href]')['href']
        if urlsplit(href).path in ('/ix','/ixviewer/doc/action','/ixviewer/ix.html'):
            docs=parse_qs(urlsplit(href).query).get('doc',[])
            if len(docs)!=1:
                continue
            href=docs[0]
        fn=href.split('/')[-1]
        if not re.fullmatch(r'[\w.-]+\.(?:html?|xml)',fn,re.I) or urljoin(mirror,href)!=urljoin(mirror,fn):
            continue
        if files.setdefault(cells[3],fn)!=fn:
            raise ValueError('Multiple eligible attachments in '+acc)
    if form not in files:
        raise ValueError('No matching SEC form '+acc)
    return dict(**r,report_date=dt,accepted_et=accepted,index=official,index_sha256=sha(raw),
                archive=mirror,files=files)


def document(record,form):
    fn=record['files'][form]
    url=urljoin(record['archive'],fn)
    blob=sec.fetch(url)
    return blob,dict(url=urljoin(record['index'],fn),mirror=url,sha256=sha(blob),form=form)


def securities(blob,cik,series,dt):
    root=ET.fromstring(blob)
    if (root.findtext('.//{*}repPdDate')!=dt or
            str(int(root.findtext('.//{*}regCik'))).zfill(10)!=cik
            or {e.text for e in root.findall('.//{*}seriesId')}!={series}):
        raise ValueError('N-PORT legal portfolio or report date mismatch')
    for x in root.findall('.//{*}invstOrSec'):
        if x.findtext('{*}assetCat')!='EC' or x.findtext('{*}payoffProfile')=='Short':
            continue
        shares=Decimal(x.findtext('{*}balance') or 0)
        if shares<=0 or x.findtext('{*}units')!='NS':
            continue
        ids={v.attrib.get('value','').upper() for v in x.findall('.//{*}isin')}
        yield dict(issuer=x.findtext('{*}name') or '',title=x.findtext('{*}title') or '',
                   cusip=x.findtext('{*}cusip'),isin=next(iter(ids)) if len(ids)==1 else '',
                   shares=str(shares),value=x.findtext('{*}valUSD'))


def mapping(layout,asset):
    """Locate a published fund holding with both foreign ISIN and US CUSIP. No current security master."""
    key=storage.digest(a.funds.identity(layout))
    master=a.index.lookup(layout,a.index.status(layout))
    matches=[]
    for year in YEARS:
        for q in (1,2,3,4):
            part=f'{year}Q{q}'
            path=a.archive.folder(layout,a.funds.NAME,key,part)
            a.ranges.verified(path,key,part)
            for r in storage.read(path/'rows.json'):
                if asset in r['holdings'] and r['accession'] in master:
                    m=master[r['accession']]
                    if any(m[k]!=r[k] for k in ('form','cik','filed')):
                        raise ValueError('Identifier source disagrees with registration')
                    matches.append(r)
    if not matches:
        raise ValueError('Absent historical security identifier pair')
    r=min(matches,key=lambda v:(v['filed'],v['accession']))
    identity=storage.digest(dict(rule=RULE,asset=asset,source=r['accession'],series=r['series'],key=key))
    dest=safe_child(layout.data,'T3',NAME,'identifier',identity)
    def build(work):
        meta=info(master[r['accession']])
        if meta['report_date']!=r['report_date']:
            raise ValueError('Different identifier report date')
        blob,doc=document(meta,r['form'])
        rows=[q for q in securities(blob,r['cik'],r['series'],r['report_date']) if q['cusip']==asset]
        if len(rows)!=1 or not isin_ok(rows[0]['isin']) or not compact(rows[0]['issuer']).startswith(NAMES['CAMT']):
            raise ValueError('Non-unique foreign security identifier')
        storage.write(work/'proof.json',dict(id=identity,filing=meta,primary=doc,ticker=r['ticker'],
                      series=r['series'],holding=rows[0],published_at=r['published_at']))
    fresh=storage.publish(dest,build)
    proof=storage.read(dest/'proof.json')
    if (proof['id']!=identity or proof['holding']['cusip']!=asset or not isin_ok(proof['holding']['isin'])
            or proof['filing']['accession']!=r['accession'] or proof['published_at']!=r['published_at']):
        raise ValueError('Changed cross-reference')
    return proof,storage.tree_bytes(dest) if fresh else 0


def match(name,asset,x,proof):
    if not any(compact(x[k]).startswith(NAMES[name]) for k in ('issuer','title')):
        return None
    i=x['isin']
    if x['cusip']==asset:
        if i.startswith('US') and (not isin_ok(i) or i[2:11]!=asset):
            raise ValueError('Conflicting CUSIP and US ISIN')
        return 'direct_cusip'
    if x['cusip'] not in (None,'N/A','','000000000'):
        return None
    if isin_ok(i):
        if i.startswith('US') and i[2:11]==asset:
            return 'US_ISIN'
        if proof['holding']['cusip']==asset and proof['holding']['isin']==i:
            return 'filing_pair'
    return None


def lines(document):
    """Keep actual headings and position quantities, including non-tech evidence. Ignore totals."""
    bs=BeautifulSoup(document,'html.parser')
    sector=industry=None
    hits=[]
    for tr in bs.select('tr'):
        cells=[' '.join(c.stripped_strings).strip() for c in tr.find_all('td',recursive=False)]
        fields=[s for s in cells if s and s!='$']
        if not fields:
            continue
        label=' '.join(fields[0].split())
        if re.search(r'[-–—]\s*[\d.]+%',label):
            title=re.split(r'\s*[-–—]\s*[\d.]+%',label)[0].strip()
            if title.casefold() in SECTORS:
                sector=title
                industry=None
            else:
                industry=title
            continue
        tag=compact(label)
        for t,prefix in NAMES.items():
            if not tag.startswith(prefix) or len(fields)<3:
                continue
            values=[Decimal(v.replace(',','')) for v in fields[1:] if re.fullmatch(r'[\d,]+(?:\.\d+)?',v)]
            if len(values)>=2:
                hits.append(dict(ticker=t,heading=sector,industry=industry,caption=label,
                                 shares=str(values[0]),value=str(values[1])))
    return hits


def reconcile(t,x,items):
    matched=[r for r in items if r['ticker']==t and Decimal(r['shares'])==Decimal(x['shares'])
             and abs(Decimal(r['value'])-Decimal(x['value']))<=1]
    if len(matched)!=1 or not matched[0]['heading'] or not matched[0]['industry']:
        return None
    return matched[0]


def collect(pair,assets,proof,series=SERIES):
    r,aux=pair
    cik={SERIES:CIK,ALT_SERIES:ALT_CIK}[series]
    if r['cik']!=cik or aux and aux['cik']!=cik:
        raise ValueError('Schedule filed by another registrant')
    n=info(r)
    raw,xml=document(n,r['form'])
    if aux:
        s=info(aux)
        if n['report_date']!=s['report_date'] or 'NPORT-EX' in n['files']:
            raise ValueError('Concurrent schedule conflict or wrong annual date')
        article,detail=document(s,s['form'])
    else:
        s=n
        article,detail=document(n,'NPORT-EX')
    rows=lines(article)
    positions=list(securities(raw,n['cik'],series,n['report_date']))
    pub=(date.fromisoformat(max(n['filed'],s['filed']))+timedelta(days=1)).isoformat()
    clk=a.broad.local_time(pub)
    if clk>=LIMIT:
        raise ValueError('No eligible publication date')
    out={}
    for name,asset in assets.items():
        picks=[(m,x) for x in positions if (m:=match(name,asset,x,proof))]
        if len(picks)>1:
            raise ValueError('Duplicate security at filing date')
        if not picks:
            continue
        method,x=picks[0]
        item=reconcile(name,x,rows)
        known=max(clk,proof['published_at']) if method=='filing_pair' else clk
        out[name]=dict(asset=asset,known=known,method=method,security=x,line=item,
                       status='verified' if item else 'no_unique_schedule_match')
    return dict(series=series,report_date=n['report_date'],published_at=clk,filing=n,supplement=s if aux else None,
                xml=xml,schedule=detail,targets=out)


def setup(layout):
    refs=sec.issuer_rows(layout,list(NAMES))
    assets={n:rows[0]['asset'] for n,rows in refs.items()}
    proof,used=mapping(layout,assets['CAMT'])
    identity=storage.digest(dict(protocol=RULE,assets=assets,source=storage.digest(proof),
                                 index=[idxkey(a.index.FORMS),idxkey(ANNUAL)]))
    return assets,proof,used,identity


def folder(layout,key,q):
    return safe_child(layout.data,'T3',NAME,key,q)


def read(layout,key,q,pair):
    dest=folder(layout,key,q)
    meta=storage.read(safe_child(dest,'manifest.json'))
    path=safe_child(dest,'schedule.json')
    if (meta['key']!=key or meta['part']!=q or meta['pair']!=pair or meta['rule']!=RULE
            or meta['sha256']!=storage.file_hash(path)):
        raise ValueError('Unverified schedule receipt')
    r=storage.read(path)
    if (r['series']!=SERIES or r['published_at']>=LIMIT or r['report_date']>=r['published_at']
            or r['filing']['accession']!=pair[0]['accession'] or
            pair[1] and r['supplement']['accession']!=pair[1]['accession']):
        raise ValueError('Wrong schedule, date or replacement')
    return r


def run(layout,years):
    meter=JobMeter()
    spec=dict(protocol=RULE,years=years,code=[storage.file_hash(p) for p in (__file__,a.__file__,sec.__file__)])
    with study.track(layout.scope('training','development'),'fit',spec) as trial:
        assets,proof,size,key=setup(layout)
        print('registered',trial.attempt,key,flush=True)
        receipts={}
        counts=Counter()
        for y in years:
            for q,pair in sorted(year_entries(layout,y).items(),reverse=True):
                dest=folder(layout,key,q)
                def build(work):
                    storage.write(work/'schedule.json',collect(pair,assets,proof))
                    storage.write(work/'manifest.json',dict(key=key,part=q,pair=pair,rule=RULE,code=spec['code'],
                                  sha256=storage.file_hash(work/'schedule.json')))
                new=storage.publish(dest,build)
                size+=storage.tree_bytes(dest) if new else 0
                r=read(layout,key,q,pair)
                receipts[q]=storage.file_hash(dest/'schedule.json')
                ok=[k for k,v in r['targets'].items() if v['line']]
                counts.update(ok)
                print(q,len(ok),[k for k in r['targets'] if k not in ok],new,flush=True)
        trial.result=dict(new_fits=0,counts=dict(counts),key=key,receipts=receipts,new_bytes=size,resources=meter.snapshot())
        print('completed',dict(counts),size,flush=True)


def alt_index(layout,year):
    forms=a.index.FORMS+ANNUAL
    key=storage.digest(dict(version=a.MASTER,archive=a.ranges.INDEX,forms=forms,ciks=[ALT_CIK],
                            lower='2019-10-01',end=LIMIT))
    path=safe_child(layout.data,'T3',a.MASTER,key,year)
    if a.ranges.verified(path,key,year)['archive']!=a.ranges.INDEX:
        raise ValueError('Missing supplemental index')
    rows=storage.read(path/'rows.json')
    if any(r['cik']!=ALT_CIK or r['form'] not in forms or not r['filed'].startswith(year+'-')
           or r['filed']>=LIMIT for r in rows):
        raise ValueError('Unexpected supplemental filing')
    return {x['accession']:x for x in rows}


def alternate(layout,key,selection,assets,proof,*,publish=False):
    """For unequal schedules only. Do not change the original rejected line or borrow its release date."""
    ident=storage.digest(dict(primary=key,choice=selection,series=ALT_SERIES,cik=ALT_CIK,version=ALT_NAME))
    out={}
    size=0
    for q,accs in sorted(selection.items()):
        prev=read(layout,key,q,year_entries(layout,q[:4])[q])
        required=sorted(n for n,v in prev['targets'].items() if not v['line'])
        if not required:
            raise ValueError('No unsettled target to review')
        catalog=alt_index(layout,q[:4])
        first,second=accs
        pair=[catalog[first],catalog[second] if second else None]
        if pair[0]['form'] not in a.index.FORMS or pair[1] and pair[1]['form'] not in ANNUAL:
            raise ValueError('Incorrect document class')
        dest=safe_child(layout.data,'T3',ALT_NAME,ident,q)
        def build(work):
            records=collect(pair,{t:assets[t] for t in required},proof,series=ALT_SERIES)
            if records['report_date']!=prev['report_date']:
                raise ValueError('Cannot swap reporting periods')
            storage.write(work/'schedule.json',records)
            storage.write(work/'manifest.json',dict(id=ident,part=q,primary=key,pair=pair,selection=selection,
                          rule=RULE,assets=required,sha256=storage.file_hash(work/'schedule.json'),
                          primary_digest=storage.digest(prev),source=storage.file_hash(__file__)))
        if publish and storage.publish(dest,build):
            size+=storage.tree_bytes(dest)
        meta=storage.read(safe_child(dest,'manifest.json'))
        path=safe_child(dest,'schedule.json')
        if (meta['id']!=ident or meta['primary']!=key or meta['assets']!=required or meta['part']!=q
                or meta['pair']!=pair or meta['selection']!=selection or meta['rule']!=RULE
                or meta['primary_digest']!=storage.digest(prev) or meta['sha256']!=storage.file_hash(path)):
            raise ValueError('Invalid secondary receipt')
        r=storage.read(path)
        if (r['series']!=ALT_SERIES or r['report_date']!=prev['report_date'] or r['published_at']>=LIMIT
                or set(r['targets'])-set(required) or r['filing']['accession']!=first
                or second and r['supplement']['accession']!=second):
            raise ValueError('Incompatible supplemental filing')
        out[q]=r
    return out,ident,size


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('years',nargs='+',choices=YEARS)
    run(pipeline.LAYOUT,list(dict.fromkeys(p.parse_args().years)))
