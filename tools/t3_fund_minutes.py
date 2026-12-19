"""Public, pinned ETF minute supplements. Never request an observation from a cross-boundary group."""
from collections import Counter,defaultdict
import hashlib
import io
import json
import re
import struct
import time
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
import requests

from tickmark import data,storage,study,t3_long_inputs as li,t3_sector_plan as sectors,t3_peer_groups as peers
from tickmark.layout import safe_child
from tickmark.resources import JobMeter

NAME='fund-minute-history-v1'
EARLY='2013-08-16'
FUNDS=(*sectors.ACTIVE,*peers.ANCHORS.values())
RULES=dict(target='T3',design=NAME,stage='public historical bar delivery only, no models',
           cutoff_exclusive=data.HARD_STOP,earliest=EARLY,anchors=peers.ANCHORS,parents=sectors.ACTIVE,
           access='metadata first, UTC timestamp statistics required on every requested row group; exclude mixed-year blocks',
           clock='UTC minute open, available after full minute, historical proxy, no exchange broadcast claim',
           basis='same source same day ratios only, unverified corrections, no overnight stitching',
           membership='stock entry by original classified 13F; fund grouping uses historical public portfolios',
           providers='existing data archive revisions only; sector and leaf instruments only')


def digest(x):
    return hashlib.sha256(x).hexdigest()


def checked_url(url):
    if not re.fullmatch(r'https://huggingface\.co/datasets/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/resolve/[a-f0-9]{40}/data/(stocks/1m/[A-Z]/[A-Z]+|ohlcv_20\d\d-\d\d)\.parquet',url):
        raise ValueError('Unrecognized public data path')
    return url


class Space(io.RawIOBase):
    """Sparse virtual file, only observed column chunks and physical Parquet metadata are present."""
    def __init__(self,size,footer):
        super().__init__()
        self.length=size
        self.offset=0
        self.known={0:b'PAR1',size-len(footer):footer}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self,offset,whence=0):
        self.offset=(0,self.offset,self.length)[whence]+offset
        if not 0<=self.offset<=self.length:
            raise ValueError('Incorrect public archive offsets')
        return self.offset

    def read(self,n=-1):
        start=self.offset
        end=min(self.length,start+n) if n>=0 else self.length
        if end-start>48*1024*1024:
            raise ValueError('Oversized column chunk')
        self.offset=end
        data=bytearray(end-start)
        for at,content in self.known.items():
            a,b=max(start,at),min(end,at+len(content))
            if b>a:
                data[a-start:b-start]=content[a-at:b-at]
        return bytes(data)


class Remote:
    def __init__(self,url):
        self.url=checked_url(url)
        self.bytes=0
        self.calls=0
        self.session=requests.Session()
        trailer,self.size=self.part('-8')
        n=struct.unpack('<I',trailer[:4])[0]
        if trailer[4:]!=b'PAR1' or not 0<n<8000000:
            raise ValueError('Invalid parquet trailer')
        footer=self.part(f'{self.size-8-n}-{self.size-9}')[0]+trailer
        self.footer=digest(footer)
        self.stream=Space(self.size,footer)
        self.pq=pq.ParquetFile(self.stream,pre_buffer=False)
        self.meta=self.pq.metadata
        self.fields=self.pq.schema.names
        self.time='ts' if 'ts' in self.fields else 'timestamp'
        self.ticker='symbol' if 'symbol' in self.fields else 'ticker'
        if (not set(self.fields)>={self.time,self.ticker,'open','close','volume'} or
            getattr(self.pq.schema_arrow.field(self.time).type,'tz',None)!='UTC'):
            raise ValueError('Missing UTC minute schema')
        self.admit={}
        self.excluded=Counter()
        for i in range(self.meta.num_row_groups):
            g=self.meta.row_group(i)
            stat=g.column(self.fields.index(self.time)).statistics
            if not stat or not stat.has_min_max or stat.num_values!=g.num_rows:
                self.excluded['unproven']+=1
                continue
            lo,hi=stat.min.date().isoformat(),stat.max.date().isoformat()
            if hi>=li.END or hi<EARLY:
                self.excluded['outside_or_mixed']+=1
                continue
            self.admit[i]=(lo,hi)
        self.hashes=[]

    def part(self,span):
        for retry in range(4):
            try:
                self.calls+=1
                with self.session.get(self.url,stream=True,timeout=(10,70),
                        headers={'Range':'bytes='+span,'Accept-Encoding':'identity'}) as response:
                    host=urlparse(response.url).hostname
                    if not host or not (host.endswith('.hf.co') or host=='huggingface.co' or host.endswith('.huggingface.co')):
                        raise ValueError('Unrecognized archival host')
                    if response.status_code in (404,401,403):
                        raise FileNotFoundError('Historical object unavailable '+str(response.status_code))
                    if response.status_code!=206:
                        raise OSError('Range request refused '+str(response.status_code))
                    raw=response.headers.get('Content-Range','')
                    m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',raw)
                    if not m:
                        raise ValueError('No exact response range')
                    a,b,size=map(int,m.groups())
                    if (getattr(self,'size',size)!=size or
                         (span=='-8' and (a!=size-8 or b!=size-1)) or
                         (span!='-8' and f'{a}-{b}'!=span)):
                        raise ValueError('Misaligned historical range')
                    result=response.raw.read(b-a+1)
                    if len(result)!=b-a+1:
                        raise OSError('Truncated public response')
                    self.bytes+=len(result)
                    return result,size
            except FileNotFoundError:
                raise
            except (requests.RequestException,OSError) as exc:
                if retry==3:
                    raise OSError('Repeated public range failure: '+type(exc).__name__) from None
                time.sleep(1+2**retry)

    def scan(self,i,names):
        if i not in self.admit:
            raise ValueError('Unapproved physical row group')
        g=self.meta.row_group(i)
        sections=[]
        for name in names:
            col=g.column(self.fields.index(name))
            a=col.dictionary_page_offset if col.dictionary_page_offset is not None else col.data_page_offset
            b=a+col.total_compressed_size
            if not 4<=a<b<self.size:
                raise ValueError('Invalid column range')
            sections.append((a,b))
        a=min(x for x,_ in sections)
        b=max(y for _,y in sections)
        if b-a>40*1024**2:
            raise ValueError('Unexpected archive group length')
        raw=self.part(f'{a}-{b-1}')[0]
        self.stream.known[a]=raw
        self.hashes.append(dict(group=i,columns=names,offset=a,bytes=len(raw),sha256=digest(raw)))
        try:
            return self.pq.read_row_group(i,columns=names,use_threads=False)
        finally:
            del self.stream.known[a]

    def proof(self):
        return dict(url=self.url,footer=self.footer,size=self.size,observed=self.hashes,
            valid={str(i):v for i,v in self.admit.items()},excluded=self.excluded,
            calls=self.calls,received=self.bytes)


def normalize(t,clock,symbol,provider,start,stop):
    if stop>li.END or start<EARLY:
        raise ValueError('Unapproved supplemental date range')
    ts=pc.cast(t[clock],pa.timestamp('us',tz='UTC'))
    day=pc.strftime(ts,format='%Y-%m-%d')
    out=pa.table(dict(ts=ts,session=day,asset=pc.cast(t[symbol],pa.string()),
                 open=pc.cast(t['open'],pa.float64()),close=pc.cast(t['close'],pa.float64()),
                 volume=pc.cast(t['volume'],pa.float64())))
    out=out.filter(pc.and_(pc.greater_equal(day,start),pc.less(day,stop)))
    if len(out) and (pc.max(out['session']).as_py()>=li.END or not set(pc.unique(out['asset']).to_pylist())<=set(FUNDS)):
        raise ValueError('Out of scope symbol or session')
    return out


def folder(layout,provider,key):
    return safe_child(layout.data,'T3',NAME,provider,key)


def original(layout):
    path=safe_child(layout.data,'T3','sector-etf-minutes','source-archives','XLK-syncster.json')
    m=storage.read(path)
    if m['date_limit_exclusive']!=li.END or m['revision'] not in m['archive_url']:
        raise ValueError('Wrong historical base')
    return checked_url(m['archive_url'])


def origin_spec(layout):
    return dict(protocol=RULES,source=original(layout),implementation=storage.file_hash(__file__))


def persist(dest,token,url,table,proof,kind):
    if not len(table):
        raise ValueError('No bounded historical observations')
    if set(pc.unique(table['asset']).to_pylist())!={token}:
        raise ValueError('Duplicate instrument feed')
    def create(tmp):
        f=tmp/'bars.parquet'
        pq.write_table(table,f,row_group_size=80000,compression='zstd')
        storage.write(tmp/'manifest.json',dict(symbol=token,url=url,kind=kind,cutoff=li.END,proof=proof,
             rows=len(table),first=pc.min(table['session']).as_py(),last=pc.max(table['session']).as_py(),
             sha256=storage.file_hash(f),strict_admission=False))
    return storage.publish(dest,create)


def verify(dest):
    m=storage.read(safe_child(dest,'manifest.json'))
    if m['cutoff']!=li.END or m['last']>=li.END or m['sha256']!=storage.file_hash(safe_child(dest,'bars.parquet')):
        raise ValueError('Invalid public minute receipt')
    return m


def sync(layout):
    spec=origin_spec(layout)
    base=folder(layout,'syncster',storage.digest(spec))
    meter=JobMeter()
    attempts={}
    with study.track(li.scope(layout),'fit',spec) as trial:
        print('registered',trial.attempt,storage.digest(spec),flush=True)
        added=0
        for symbol in FUNDS:
            url=spec['source'].replace('/X/XLK.parquet','/'+symbol[0]+'/'+symbol+'.parquet')
            f=safe_child(base,symbol)
            if not f.is_dir():
                try:
                    remote=Remote(url)
                    if not remote.admit:
                        attempts[symbol]='no_wholly_pre_cutoff_row_group'
                        continue
                    frames=[]
                    for i in remote.admit:
                        cols=[remote.time,remote.ticker,'open','close','volume']
                        t=remote.scan(i,cols)
                        # Standard sector coverage from 2019 onwards is already in the shared input.
                        first,stop=(EARLY,'2019-01-01') if symbol in sectors.ACTIVE else ('2019-01-01',li.END)
                        frames.append(normalize(t,remote.time,remote.ticker,'syncster',first,stop))
                        del t
                    remote.session.close()
                    t=pa.concat_tables(frames)
                    if not len(t):
                        attempts[symbol]='no_eligible_dates'
                        continue
                    if persist(f,symbol,url,t,remote.proof(),'syncster'):
                        added+=storage.tree_bytes(f)
                    del frames,t
                except (OSError,ValueError) as exc:
                    attempts[symbol]=type(exc).__name__+' '+str(exc)[:120]
                    print(symbol,attempts[symbol],flush=True)
                    continue
            m=verify(f)
            if m['url']!=url:
                raise ValueError('Unexpected fund URL')
            attempts[symbol]=dict(first=m['first'],last=m['last'],rows=m['rows'],sha=m['sha256'])
            print(symbol,m['first'],m['last'],m['rows'],flush=True)
        trial.result=dict(key=storage.digest(spec),funds=attempts,new_bytes=added,new_fits=0,resources=meter.snapshot())
        print('saved',added,meter.snapshot(),flush=True)
    return trial.result
