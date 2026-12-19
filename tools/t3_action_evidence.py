"""Reconcile excluded historical T3 dividends with public releases, without changing frozen inputs."""
import argparse
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal
import hashlib
import json
import re
from time import sleep
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
import pyarrow.parquet as pq
import requests

from tickmark import data, pipeline, storage, study, t3_cash_supply as cs
from tickmark.layout import safe_child
from tickmark.resources import JobMeter
from tools import t3_core_issuers as issuer

LIMIT = cs.LIMIT
LOCATORS = 'core-action-releases-v1'
NAME = 'core-action-witness-v1'
POLICY = dict(target='T3',design=NAME,phase='historical_issuer_notice',no_training=True,
              cutoff=LIMIT,strict_admission=False,rule='Exclusions only. Exact security, ex-date and record date. '
              'Dated regular USD common-stock releases are checked independently of archived notice flags. '
              'A following-day 05 UTC bound for the press or filing must precede ex-session availability. '
              'Foreign currency or post-ex confirmation is audit only.')
PRESS = {'TXN':r'https://www\.prnewswire\.com/news-releases/texas-instruments-board-declares-[a-z0-9-]+\.html',
         'QCOM':r'https://investor\.qualcomm\.com/news-events/press-releases/news-details/202[1-5]/Qualcomm-Announces-Quarterly-Cash-Dividend[a-z0-9-]*/default\.aspx'}
ISSUERS = {'ADI':'analogdevices','MPWR':'monolithicpowersystems',
           'QCOM':'qualcommincorporated','TXN':'texasinstrumentsincorporated'}
MONTHS = 'jan feb mar apr may jun jul aug sep oct nov dec'.split()
DAY = r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?(\d{1,2}),?(20\d\d)'


def compact(s):
    return re.sub(r'[\s\u200b\u00ad]+','',s).casefold()


def month_day(s):
    match = re.search(DAY,compact(s))
    if not match:
        raise ValueError('Unparseable release date')
    m,d,y = match.groups()
    return date(int(y),MONTHS.index(m)+1,int(d)).isoformat()


def conservative(day):
    stamp = (date.fromisoformat(day)+timedelta(days=1)).isoformat()+'T05:00:00+00:00'
    if not '2020-01-01'<=day<stamp<LIMIT:
        raise ValueError('Disclosure outside development')
    return stamp


def blob_hash(raw):
    return hashlib.sha256(raw).hexdigest()


def get(url):
    if not (any(re.fullmatch(p,url) for p in PRESS.values()) or
            re.fullmatch(r'https://investor\.tsmc\.com/english/dividends/[1234]q2[0-5]',url) or
            re.fullmatch(r'https://investor\.tsmc\.com/system/files/202[1-5]-(0[1-9]|1[0-2])/[a-zA-Z0-9_% .()-]+\.pdf',url)):
        raise ValueError('Unapproved issuer page')
    for n in range(3):
        sleep(.38*(n+1))
        try:
            r = requests.get(url,timeout=(10,35),allow_redirects=False)
            r.raise_for_status()
            if r.status_code!=200 or not r.content:
                raise ValueError('Unexpected issuer redirect or empty notice')
            return r.content
        except requests.RequestException:
            if n==2:
                raise


def parse_release(ticker, body, published):
    """Only a positive per-common-share quarterly declaration with a unique record date."""
    s = compact(body)
    if ISSUERS[ticker] not in s or not re.search(r'(?:declared|announced|approved)',s):
        raise ValueError('Unverified issuer or declaration')
    part = r'(?:quarterly|(?:first|second|third|fourth|[1234](?:st|nd|rd|th))quarter)(?:cash)?(?:dividend|distribution)'
    money = r'(?:of|in(?:the)?amountof)?(?:us)?\$([0-9]+\.[0-9]+)per(?:outstanding)?(?:commonshare|shareofcommonstock)'
    hits = list(re.finditer(part+money,s))
    if len(hits)!=1:
        raise ValueError('Expected one dated quarterly common-stock amount')
    m = hits[0]
    if re.search(r'special|extraordinary|supplemental',s[max(0,m.start()-42):m.end()]):
        raise ValueError('Special distribution')
    section = s[m.end():m.end()+280]
    record = re.search(r'(?:share|stock)holdersofrecord(?:asof)?(?:at)?(?:the)?(?:closeofbusiness)?(?:on)?('+DAY+r')',section)
    if not record:
        raise ValueError('Missing common-stock record date')
    day = month_day(record.group(1))
    amount = m.group(1)
    if not published<day<LIMIT or not Decimal(amount)>0:
        raise ValueError('Invalid announcement or amount')
    return dict(kind='quarterly_USD_per_common_share',published=published,
                public_bound=conservative(published),record=day,amount=amount,unit='USD/common')


def press(ticker, url):
    if not re.fullmatch(PRESS[ticker],url):
        raise ValueError('Unexpected dated press locator')
    blob = get(url)
    soup = BeautifulSoup(blob,'html.parser')
    paragraphs = [p.get_text(' ',strip=True) for p in soup.select('p')
                  if 'dividend' in compact(p.get_text()) and 'record' in compact(p.get_text())]
    if len(paragraphs)!=1:
        raise ValueError('Missing unique announcement paragraph')
    p = paragraphs[0]
    if ticker=='QCOM':
        dates = {a.get_text(strip=True) for a in soup.select('.module_date-text')}
        if len(dates)!=1:
            raise ValueError('Ambiguous official publication date')
        m,d,y = map(int,dates.pop().split('/'))
        published = date(y,m,d).isoformat()
        if published[:4]!=url.split('/')[-3]:
            raise ValueError('Different annual release')
    else:
        published = month_day(p.split('PRNewswire')[0])
        if '-'+published[:4]+'-' not in url:
            raise ValueError('Different annual release')
    return dict(**parse_release(ticker,p,published),url=url,source='issuer_news_release',
                sha256=blob_hash(blob),paragraph_sha256=blob_hash(compact(p).encode()))


def exhibits(cik, accession, form, filed=None):
    original,mirror = issuer.urls(cik,accession)
    idx = issuer.fetch(mirror)
    hdr = issuer.header(idx,cik,accession,form,filed)
    for tr in BeautifulSoup(idx,'html.parser').select('tr'):
        cells = [a.get_text(strip=True) for a in tr.select('td')]
        a = tr.select_one('a[href]')
        if len(cells)<4 or not re.fullmatch(r'EX-99(?:\.\d+)?',cells[3]) or a is None:
            continue
        path = a['href']
        fn = urlsplit(path).path.split('/')[-1]
        if (not re.fullmatch(r'[\w.-]+\.html?',fn)
                or not urljoin(mirror,path)==urljoin(mirror,fn)):
            raise ValueError('SEC link outside accession')
        blob = issuer.fetch(urljoin(mirror,fn))
        meta = dict(source='SEC_public_exhibit',accession=accession,index=original,
                    accepted=hdr['accepted'],index_sha256=hdr['document_sha256'],
                    url=urljoin(original,fn),mirror=urljoin(mirror,fn),sha256=blob_hash(blob))
        yield hdr['filed'],meta,BeautifulSoup(blob,'html.parser')


def domestic_sec(ticker, cik, acc, filed=None):
    out=[]
    for day,meta,soup in exhibits(cik,acc,'8-K',filed):
        body = soup.get_text(' ',strip=True)
        if 'dividend' not in compact(body) or 'ofrecord' not in compact(body):
            continue
        out.append(dict(**parse_release(ticker,body,day),**meta))
    if len(out)!=1:
        raise ValueError('No unique dividend declaration in '+acc)
    return out[0]


def catalog(layout,key):
    if not re.fullmatch('[a-f0-9]{64}',key) or not pipeline.CUTOFF==LIMIT==data.HARD_STOP:
        raise ValueError('Locator identity or cutoff')
    loc = storage.read(safe_child(layout.data,'T3',LOCATORS,key,'locators.json'))
    if storage.digest(loc)!=key or loc['version']!=LOCATORS or loc['cutoff']!=LIMIT:
        raise ValueError('Unbound locators')
    return loc


def select(layout,loc,names, *, with_source=True):
    """Verify every target against the frozen exclusion receipt, as opposed to unbounded ticker searches."""
    meta = cs.verified(layout,loc['source'])
    _,root = cs.paths(layout,loc['source'])
    keys = {}
    for t in names:
        item=loc['issuers'][t]
        for e in item['expected']:
            if (e['event'] in keys or not cs.EVENT.fullmatch(e['event']) or not '2021-01-01'<=e['day']<LIMIT
                    or e['record'] and not e['day']<=e['record']<LIMIT):
                raise ValueError('Unexpected locator date or event')
            keys[e['event']] = (item['asset'],e['day'],t)
    excluded=pq.read_table(root/'excluded.parquet',columns=['asset','day','event'],
                filters=[('asset','in',sorted({v[0] for v in keys.values()})),('day','<',LIMIT)],use_threads=False)
    actual={x['event']:(x['asset'],x['day']) for x in excluded.to_pylist()}
    if len(actual)!=excluded.num_rows or actual!={e:v[:2] for e,v in keys.items()}:
        raise ValueError('Locator coverage differs from previous exclusion set')
    events=cs.select_ledger(cs.ledger(layout.data),meta['source']['ledger']['fields'],set(keys))
    if set(events)!=set(keys) or any((r['holding_cusip'],r['ex_date'],r['symbol'])!=keys[e]
            or r['holding_cusip']!=r['traded_cusip'] for e,r in events.items()):
        raise ValueError('Native ledger and prior exclusion identities differ')
    if not with_source:
        return events
    source=issuer.issuer_rows(layout,names)
    for t,rs in source.items():
        it=loc['issuers'][t]
        if any((r['cik'],r['asset'])!=(it['cik'],it['asset']) for r in rs):
            raise ValueError('CUSIP and SEC identity mismatch')
    return events,source


def collect_us(t, item, events, filings):
    proofs={}
    if t in PRESS:
        locs=item['releases']
    elif t=='MPWR':
        locs=[events[r['event']]['sec_accession'] for r in item['expected']]
    elif t=='ADI':
        locs=item['releases']
    else:
        raise ValueError('Not domestic')
    existing={r['accession']:r['filed'] for r in filings if r['form']=='8-K'}
    for link in locs:
        try:
            p=press(t,link) if t in PRESS else domestic_sec(t,item['cik'],link,existing.get(link))
        except Exception as exc:
            print('check',t,link.split('/')[-2:] if link.startswith('https') else link,type(exc).__name__,flush=True)
            raise
        if p['record'] in proofs:
            raise ValueError('Duplicate record date')
        proofs[p['record']]=p
    result=[]
    for r in item['expected']:
        p=proofs.pop(r['record'])
        result.append(dict(ticker=t,asset=item['asset'],cik=item['cik'],**r,witness=p))
    if proofs:
        raise ValueError('Excess release')
    return result


def dst(layout, key, t):
    if t not in {*ISSUERS,'TSM','ASML'}:
        raise ValueError('Unknown ticker')
    return safe_child(layout.data,'T3',NAME,storage.digest(dict(policy=POLICY,locators=key,ticker=t)))


def read(layout,key,t,item):
    dest=dst(layout,key,t)
    meta=storage.read(safe_child(dest,'manifest.json'))
    path=safe_child(dest,'rows.json')
    rows=storage.read(path)
    if (meta['id']!=dest.name or meta['policy']!=POLICY or meta['locator']!=key
            or meta['sha256']!=storage.file_hash(path) or len(rows)!=len(item['expected'])):
        raise ValueError('Invalid witness delivery')
    for r,e in zip(rows,item['expected'],strict=True):
        if (r['ticker']!=t or r['asset']!=item['asset'] or r['cik']!=item['cik'] or
                any(r[k]!=v for k,v in e.items()) or not e['day']<LIMIT):
            raise ValueError('Security, unit or date changed')
        p=r['witness']
        if t in ISSUERS:
            if (p['record']!=e['record'] or p['unit']!='USD/common' or p['kind']!='quarterly_USD_per_common_share'
                    or p['public_bound']!=conservative(p['published']) or not p['published']<e['record']<LIMIT
                    or not Decimal(p['amount'])>0 or not re.fullmatch('[a-f0-9]{64}',p['sha256'])):
                raise ValueError('Unverified regular USD notice')
            if t in PRESS:
                if p['url'] not in item['releases'] or not re.fullmatch(PRESS[t],p['url']):
                    raise ValueError('Missing issuer news release')
            elif (p['index']!=issuer.urls(item['cik'],p['accession'])[0] or p['accepted']>=p['public_bound']
                  or not p['url'].startswith(p['index'].rsplit('/',1)[0]+'/')):
                raise ValueError('Missing SEC document')
    return rows


def run(layout,key,names):
    meter=JobMeter()
    loc=catalog(layout,key)
    code=[storage.file_hash(p) for p in (__file__,issuer.__file__,cs.__file__)]
    spec=dict(protocol=POLICY,locator=key,tickers=sorted(names),code=code,
              inventory=issuer.inventory(layout))
    with study.track(layout.scope('training','development'),'fit',spec) as trial:
        print('registered',trial.attempt,trial.key,flush=True)
        events,source=select(layout,loc,names)
        size=0
        receipts={}
        for t in names:
            dest=dst(layout,key,t)
            it=loc['issuers'][t]
            def build(work):
                rows=collect_us(t,it,events,source[t])
                storage.write(work/'rows.json',rows)
                storage.write(work/'manifest.json',dict(policy=POLICY,locator=key,id=dest.name,code=code,
                              ticker=t,sha256=storage.file_hash(work/'rows.json')))
            new=storage.publish(dest,build)
            rows=read(layout,key,t,it)
            size+=storage.tree_bytes(dest) if new else 0
            receipts[t]=dict(id=dest.name,rows=len(rows),sha256=storage.file_hash(dest/'rows.json'))
            print(t,len(rows),new,flush=True)
        if spec['inventory']!=issuer.inventory(layout):
            raise ValueError('SEC files changed')
        trial.result=dict(new_fits=0,new_bytes=size,receipts=receipts,resources=meter.snapshot())
        print('bytes',size,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('locator')
    parser.add_argument('symbols',nargs='+')
    args=parser.parse_args()
    run(pipeline.LAYOUT,args.locator,list(dict.fromkeys(args.symbols)))
