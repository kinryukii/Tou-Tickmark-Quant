"""Historical issuer-currency and depositary evidence. Never an ex-session USD action."""
import argparse
from datetime import date, datetime
from decimal import Decimal
from io import BytesIO
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup
import requests

from tickmark import pipeline, storage, study
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tools import t3_action_evidence as w, t3_core_issuers as issuer

NAME='core-foreign-distributions-v1'
MANUAL='core-action-reference-v1'
POLICY=dict(target='T3',design=NAME,phase='cash_basis_only',cutoff=w.LIMIT,no_training=True,
            strict_admission=False,bridge=False,policy='Tie approved fiscal-period ordinary dividends to the traded '
            'security. A final ADR settlement is retrospective only. Never backfill a USD rate at ex-date or '
            'infer a conversion from finance vendor fields. Require pre-cutoff declarations, no later settlements.')


def citi_pdf(url):
    if re.fullmatch(r'https://depositaryreceipts\.citi\.com/adr/guides/viewDocument\.aspx\?annid=\d+&divid=\d+&secid=TSM&type=P',url):
        response=requests.get(url,timeout=25,allow_redirects=False)
        response.raise_for_status()
        return response.content
    return w.get(url)


def text_date(s):
    return datetime.strptime(s,'%d-%b-%Y').date().isoformat()


def parse_deposit(pdf,refs):
    """Two early notices are image-only. Manual transcriptions are bound to the exact page bytes."""
    from pypdf import PdfReader
    digest=w.blob_hash(pdf)
    if not pdf.startswith(b'%PDF'):
        raise ValueError('Invalid depositary document')
    manual=[x for x in refs['TSM'] if x['sha256']==digest]
    if manual:
        if len(manual)!=1:
            raise ValueError('Ambiguous scanned notice')
        return dict(**manual[0],notice_day=None,source='Citi_original_scan_visually_checked')
    page=PdfReader(BytesIO(pdf)).pages[0].extract_text(extraction_mode='layout')
    raw=' '.join(page.split())
    def grab(pattern):
        found=re.search(pattern,raw,re.I)
        if not found:
            raise ValueError('Unrecognized Citi field '+pattern[:25])
        return found.group(1)
    def dt(field):
        return text_date(grab(field+r'\s*:?\s*(\d{1,2}-[a-zA-Z]{3}-20\d\d)'))
    dt0=r'(\d{1,2}-[a-zA-Z]{3}-20\d\d) \d{1,2}:\d{2}'
    notice=text_date(grab(dt0))
    if notice>=w.LIMIT:
        raise ValueError('Late settlement notice')
    nums=re.search(r'(?m)^\s*((?:[0-9]+\.[0-9]+\s+){5}[0-9]+\.[0-9]+)\s*$',page)
    if (not nums or not re.search(r'Final\s*:?\s*X',raw,re.I)
            or not re.search(r'TAIWAN SEMICONDUCTOR MANUFACTURING',raw,re.I)
            or not re.search(r'Ticker\s*:\s*TSM\b',raw,re.I)):
        raise ValueError('Unverified final ADR notification')
    gross,tax,withheld,fee,relief,net=nums.group(1).split()
    return dict(ex=dt('ADR Ex-Date'),record=dt('ADR Record Date'),cusip=grab(r'CUSIP:\s*(\w+)'),
                ratio=int(grab(r'Ratio \(ORD:ADR\):\s*(\d+)\s*:\s*1')),gross=gross,net=net,
                fx=grab(r'(?:F/X )?Conversion Rate:\s*([0-9.]+)'),final=True,
                ordinary=grab(r'Ordinary Rate:\s*([0-9.]+)'),tax_pct=tax,withheld=withheld,
                fee=fee,relief=relief,notice_day=notice,source='Citi_final_notice',updated='Updated Announcement' in raw,sha256=digest)


def compare_adr(p, asset, day, rd, ordinary, gross, net):
    units=(p['cusip']==asset and p['ratio']==5 and p['ex']==day and p['record']==rd and p['final']
           and day<=rd<w.LIMIT and (not p['notice_day'] or rd<=p['notice_day']<w.LIMIT))
    if not units:
        raise ValueError('Citi CUSIP, ex-date, ADR ratio, record or notice date mismatch '+day)
    facts=[(key,Decimal(p[key]),Decimal(value)) for key,value in
           (('ordinary',ordinary),('gross',gross),('net',net))]
    differences=[key for key,v,u in facts if v!=u]
    cash=Decimal(p['gross'])
    computed=Decimal(p['ordinary'])*p['ratio']/Decimal(p['fx'])
    if abs(computed-cash)>Decimal('0.000001'):
        differences.append('FX_math')
    if 'withheld' in p:
        computed_net=cash-sum(Decimal(p[k]) for k in ('withheld','fee','relief'))
        if abs(computed_net-Decimal(p['net']))>Decimal('0.000001'):
            differences.append('net_math')
    return differences


def adjust(filings,day,ordinary):
    rows=[r for r in filings if r['form']=='6-K' and r['filed']<day
          and 0<(date.fromisoformat(day)-date.fromisoformat(r['filed'])).days<37
          and 'dividendadj' in r['filing'].lower()]
    if not rows:
        return None
    if len(rows)!=1:
        raise ValueError('Ambiguous issuer adjustment')
    r=rows[0]
    h=issuer.match(r)
    url=urljoin(h['mirror'],r['filing'].split('/')[-1])
    payload=issuer.fetch(url)
    body=w.compact(BeautifulSoup(payload,'html.parser').get_text())
    amounts=re.findall(r'nt\$([0-9.]+)percommonshare',body)
    if not amounts or Decimal(amounts[-1])!=Decimal(ordinary):
        raise ValueError('Disagreement with ordinary share adjustment '+day)
    return dict(url=r['filing'],filed=h['filed'],accepted=h['accepted'],public_bound=w.conservative(h['filed']),
                accession=h['accession'],sha256=w.blob_hash(payload),amount=amounts[-1],unit='TWD/common')


def tsm(row,it,filings,refs):
    day=row['day']
    y,m=map(int,day.split('-')[:2])
    q,year={3:(3,y-1),6:(4,y-1),9:(1,y),12:(2,y)}[m]
    period=f'{q}q{year%100:02}'
    url='https://investor.tsmc.com/english/dividends/'+period
    raw=w.get(url)
    bs=BeautifulSoup(raw,'html.parser')
    early=date.fromisoformat(day).toordinal()+65<date.fromisoformat(w.LIMIT).toordinal()
    tbl={}
    for line in bs.select('tr'):
        cols=line.find_all(['td','th'])
        if not cols:
            continue
        k=w.compact(cols[0].get_text())
        if k in ('ex-dividenddate','recorddate','cashdividend'):
            tbl[k]=' '.join(' '.join(x.stripped_strings) for x in cols[1:])
    ex=tbl['ex-dividenddate'].strip().replace('/','-')
    rd=re.search(r'(\d{4}/\d\d/\d\d)\s*\(ADR\)',tbl['recorddate'],re.I).group(1).replace('/','-')
    ordinary=re.search(r'NT\$\s*([0-9.]+)\s*per common share',tbl['cashdividend'],re.I).group(1)
    if ex!=day or rd>=w.LIMIT or (row['record'] and row['record']!=rd):
        raise ValueError('Foreign issuer period mismatch '+day)
    pre=adjust(filings,day,ordinary)
    facts=dict(period=period,ex=ex,record=rd,ordinary=ordinary,unit='TWD/common',url=url,adjustment=pre,
               kind='issuer_ordinary_and_ADR',tradable_at=None,source='TSMC_quarterly_notice',bridge=False)
    if not early:
        if not pre or not pre['public_bound']<day:
            raise ValueError('No pre-ex ordinary rate evidence')
        return dict(**facts,settlement=None,reason='no_in_scope_final_USD_evidence')
    rates=re.findall(r'US\$\s*([0-9.]+)\s*per ADR',tbl['cashdividend'],re.I)
    if len(rates)!=2 or 'net' not in tbl['cashdividend'].lower():
        raise ValueError('Unknown issuer gross or net rate '+day)
    targets=[urljoin(url,a['href']) for a in bs.select('a[href]') if
             'announcement' in a.get_text(strip=True).lower() and a['href'].lower().endswith('.pdf')]
    if day in refs['Citi'] and not targets:
        targets=[refs['Citi'][day]]
    if len(set(targets))!=1:
        raise ValueError('Ambiguous original depositary statement '+day)
    doc=targets[0]
    notice=parse_deposit(citi_pdf(doc),refs)
    conflicts=compare_adr(notice,it['asset'],day,rd,ordinary,*rates)
    return dict(**facts,issuer_gross=rates[0],issuer_net=rates[1],settlement=dict(**notice,url=doc),
                reconciliation=conflicts,reason='settlement_not_verified_before_ex_date')


def asml(row,it,filings,refs):
    day=row['day']
    if day[5:7] in ('04','05'):
        record=refs['ASML'][day[:4]]
        if (not record['published']<day or not record['url'].endswith('/asml-discloses-'+day[:4]+'-agm-results')
                or not Decimal(record['amount'])>0):
            raise ValueError('AGM receipt does not match year')
        proof=dict(**record,source='issuer_AGM_adopted_final_browser_read',fact_hash=storage.digest(record))
    else:
        rs=[r for r in filings if r['form']=='6-K' and '6-kquarterly' in r['filing'].lower() and r['filed']<day
            and 0<(date.fromisoformat(day)-date.fromisoformat(r['filed'])).days<=31]
        if len(rs)!=1:
            raise ValueError('No unique ASML press filing '+day)
        r=rs[0]
        for filed,meta,soup in w.exhibits(it['cik'],r['accession'],r['form'],r['filed']):
            if 'pressrelease' not in meta['url'].lower():
                continue
            body=w.compact(soup.get_text(' ',strip=True))
            hits=re.findall(r'interim(?:cash)?dividend(?:of|for'+day[:4]+r'willbe)(?:€|eur)(\d+\.\d{2})perordinaryshare',body)
            if len(set(hits))!=1:
                raise ValueError('Cannot uniquely identify stated euro interim amount '+day)
            proof=dict(**meta,published=filed,amount=hits[0])
            break
        else:
            raise ValueError('Missing dated quarterly exhibit')
    return dict(**proof,kind='ordinary_distribution_only',unit='EUR/ordinary',
                public_bound=w.conservative(proof['published']),bridge=False,
                reason='no_verified_NY_registry_USD_conversion',tradable_at=None)


def folder(layout,key,manual,t):
    return safe_child(layout.data,'T3',NAME,storage.digest(dict(policy=POLICY,locator=key,manual=manual,ticker=t)))


def read(layout,key,manual,t,it):
    dest=folder(layout,key,manual,t)
    meta=storage.read(safe_child(dest,'manifest.json'))
    path=safe_child(dest,'rows.json')
    rows=storage.read(path)
    if (meta['id']!=dest.name or meta['policy']!=POLICY or meta['locator']!=key or meta['manual']!=manual
            or meta['sha256']!=storage.file_hash(path)):
        raise ValueError('Unbound foreign distribution')
    for e,r in zip(it['expected'],rows,strict=True):
        if (any(e[k]!=r[k] for k in e) or (r['asset'],r['cik'],r['ticker'])!=(it['asset'],it['cik'],t)
                or not r['day']<w.LIMIT or r['witness']['bridge'] is not False or r['witness']['tradable_at'] is not None):
            raise ValueError('Inconsistent foreign evidence or attempted USD backfill')
    return rows


def run(layout,key,manual,names):
    from pypdf import __version__ as reader
    loc=w.catalog(layout,key)
    refs=storage.read(safe_child(layout.data,'T3',MANUAL,manual,'references.json'))
    if storage.digest(refs)!=manual or refs['cutoff']!=w.LIMIT:
        raise ValueError('Unbound manual source')
    meter=JobMeter()
    spec=dict(protocol=POLICY,locator=key,manual=manual,reader=reader,tickers=sorted(names),
              code=[storage.file_hash(p) for p in (__file__,issuer.__file__,w.__file__)])
    with study.track(layout.scope('training','development'),'fit',spec) as trial:
        print('registered',trial.attempt,trial.key,flush=True)
        events,source=w.select(layout,loc,names)
        size=0
        receipts={}
        for t in names:
            it=loc['issuers'][t]
            dest=folder(layout,key,manual,t)
            def build(work):
                rows=[]
                for e in it['expected']:
                    try:
                        p={'TSM':tsm,'ASML':asml}[t](e,it,source[t],refs)
                    except Exception:
                        print('review',t,e['day'],flush=True)
                        raise
                    rows.append(dict(**e,asset=it['asset'],cik=it['cik'],ticker=t,witness=p))
                storage.write(work/'rows.json',rows)
                storage.write(work/'manifest.json',dict(policy=POLICY,locator=key,manual=manual,id=dest.name,
                              code=spec['code'],sha256=storage.file_hash(work/'rows.json')))
            new=storage.publish(dest,build)
            rows=read(layout,key,manual,t,it)
            size+=storage.tree_bytes(dest) if new else 0
            receipts[t]=dict(id=dest.name,rows=len(rows),sha256=storage.file_hash(dest/'rows.json'))
            print(t,len(rows),new,[(r['day'],r['witness'].get('reconciliation')) for r in rows
                                if r['witness'].get('reconciliation')],flush=True)
        trial.result=dict(new_fits=0,new_bytes=size,receipts=receipts,resources=meter.snapshot())
        print('bytes',size,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('locator')
    p.add_argument('references')
    p.add_argument('symbols',nargs='+',choices=['TSM','ASML'])
    args=p.parse_args()
    run(pipeline.LAYOUT,args.locator,args.references,list(dict.fromkeys(args.symbols)))
