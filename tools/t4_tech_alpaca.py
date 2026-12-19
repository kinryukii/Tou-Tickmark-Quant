"""New development-only ETF supply using independently dated Alpaca archive blocks.
Only the four funds identified by the pre-registered footer survey can be admitted.
"""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json,sqlite3,struct
import requests
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tickmark import storage,study,t4_wide as w,t4_tech_views as view
from tickmark.t4_sector import single_writer
from tickmark.resources import JobMeter
from tools import t4_tech_market as market,t3_fund_minutes as remote

ORIGIN='https://huggingface.co/datasets/CryptoSpartan/stocks_bars_1m/resolve/'
REVISIONS=('0c6f25f287918b1421c2572d2c9e2b75bd8959a9','3a4e8b6f13d4c9e294a4ae428eaf06e33c19fd48','b21d46e47ea2f39801d174ca850af76999cc5113')
NAMES={'PSI':'Invesco Semiconductors ETF','SMH':'VanEck Semiconductor ETF',
       'SOXX':'iShares Semiconductor ETF','XSD':'SPDR S&P Semiconductor ETF'}
RULE=dict(market.RULE,stage='additional physically bounded minute records for the four exact technology fund matches',
    sources='Archive revisions present in approved development supply. No combined files, no current credential use.',
    scope=NAMES,price='UTC left-edge minute OHLCV proxy. No claim about actual execution or exchange dissemination.',
    definition='https://docs.alpaca.markets/us/docs/market-data-faq',
    choice='Use the first pinned revision for each covered UTC date, in the declared order. Omit both outer dates of each consecutive run. Do not combine partial days across revisions.',
    revisions=REVISIONS,admission='Survey receipt, full footer hash, UTC group statistics, unique registered ticker and exact name, origin and segment checked before use. No cross-cutoff groups.')
STAGE='verify physical time range and security name of exact ETF symbol groups on pre-cutoff archives'


def survey(number):
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        row=db.execute("""SELECT d.id,d.spec,a.result FROM attempts a JOIN designs d ON a.design_id=d.id
                     WHERE a.id=? AND a.status='completed' AND d.stage='fit'
                     AND json_extract(d.spec,'$.protocol.target')='T4'
                     AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
                     AND json_extract(d.spec,'$.protocol.stage')=?""",(number,w.END,STAGE)).fetchone()
    if not row:
        raise ValueError('Missing metadata-only trial')
    tag,spec,r=row[0],json.loads(row[1]),json.loads(row[2])['records']
    src=spec['input']['archives']
    if (storage.digest(dict(stage='fit',spec=spec))!=tag or set(src)!=set(REVISIONS)
        or set(r)!=set(REVISIONS) or spec['code']['reader']!=storage.file_hash(remote.__file__)):
        raise ValueError('Missing development identity')
    original=spec['input']['etf_index']
    symbols=w.verify(view.index_location(original),original)['symbols']
    if not set(NAMES)<=set(symbols) or len(symbols)!=27:
        raise ValueError('Wrong fund roots')
    for rev in REVISIONS:
        if (src[rev]['uri']!=ORIGIN+rev+'/stocks_bars_1m.parquet' or not r[rev].get('footer') or
            any(n not in NAMES or label!=NAMES[n] or not remote.EARLY<=lo<=hi<w.END
                for n,_,_,lo,hi,label in r[rev]['detail'])):
            raise ValueError('Non-matching symbol, name or physical date')
    return dict(index=original,trial=number,confirmation=tag,archives=src,footers=r)


def contract(number):
    origin=survey(number)
    spec,key=market.contract()
    return dict(protocol=RULE,input=dict(origin=origin,market=key,spans={s:spec['input']['spans'][s] for s in NAMES}),
         code=dict(delivery=storage.file_hash(__file__),remote=storage.file_hash(remote.__file__),
                   market=storage.file_hash(market.__file__)))


def segments(origin,sym):
    """Assign disjoint whole historical sessions before touching any observation."""
    from datetime import date,timedelta
    assigned=set()
    for rev in REVISIONS:
        matches=sorted([r for r in origin['footers'][rev]['detail'] if r[0]==sym],key=lambda r:r[1])
        if not matches:
            continue
        if any(b[1]!=a[1]+1 or not a[4]<=b[3] for a,b in zip(matches,matches[1:])):
            raise ValueError('Noncontiguous archive for '+sym)
        a=date.fromisoformat(matches[0][3])+timedelta(days=1)
        z=date.fromisoformat(matches[-1][4])
        dates={(a+timedelta(days=i)).isoformat() for i in range((z-a).days)}-assigned
        if dates:
            rows=[v for v in matches if any(v[3]<=d<=v[4] for d in dates)]
            yield rev,dates,rows
            assigned.update(dates)


class Archive:
    # The common remote transport checks the response host, exact byte range, length and every allowed data column.
    part=remote.Remote.part
    scan=remote.Remote.scan
    proof=remote.Remote.proof

    def __init__(self,origin,rev,session):
        target=origin['archives'][rev]
        self.url=target['uri']
        if rev not in REVISIONS or self.url!=ORIGIN+rev+'/stocks_bars_1m.parquet':
            raise ValueError('Not a pinned historical minute archive')
        self.size=target['size']
        self.calls=self.bytes=0
        self.session=session
        last=self.part('-8')[0]
        length=struct.unpack('<I',last[:4])[0]
        if last[4:]!=b'PAR1' or not 0<length<8000000:
            raise ValueError('Unsupported historical footer')
        payload=self.part(f'{self.size-length-8}-{self.size-9}')[0]+last
        self.footer=remote.digest(payload)
        if self.footer!=origin['footers'][rev]['footer']:
            raise ValueError('Unconfirmed ETF metadata')
        self.stream=remote.Space(self.size,payload)
        self.pq=pq.ParquetFile(self.stream,pre_buffer=False)
        self.meta=self.pq.metadata
        self.fields=self.pq.schema.names
        self.time='timestamp'
        self.ticker='ticker'
        if (getattr(self.pq.schema_arrow.field(self.time).type,'tz',None)!='UTC' or
            self.meta.num_row_groups!=target['groups'] or not set(market.BARS)<=set(self.fields)):
            raise ValueError('Wrong ETF schema or clock')
        self.admit={}
        self.hashes=[]
        self.excluded=Counter()

    def select(self,row,sym):
        name,j,n,lo,hi,label=row
        if sym not in NAMES or name!=sym or label!=NAMES[sym] or not remote.EARLY<=lo<=hi<w.END:
            raise ValueError('Unapproved development range')
        group=self.meta.row_group(j)
        if n!=group.num_rows:
            raise ValueError('Unexpected historical bounds')
        for col,expected in [(self.time,(lo,hi)),(self.ticker,(sym,sym)),('name',(label,label))]:
            stats=group.column(self.fields.index(col)).statistics
            if not stats or not stats.has_min_max or stats.num_values!=n:
                raise ValueError('Missing column-level proof')
            observed=(stats.min,stats.max)
            if col==self.time:
                observed=tuple(d.date().isoformat() for d in observed)
            if expected!=observed:
                raise ValueError('Different time or security')
        self.admit[j]=(lo,hi)


def deliver(tmp,identity,spec,sym,pool,session,meter):
    origin=spec['input']['origin']
    parts=[]
    provenance={}
    for rev,dates,rows in segments(origin,sym):
        if rev not in pool:
            pool[rev]=Archive(origin,rev,session)
        source=pool[rev]
        previous=len(source.hashes)
        current=set()
        subset=pa.array(sorted(dates))
        for entry in rows:
            w.guard(meter)
            source.select(entry,sym)
            part=market.bounded(source,entry[1],[sym],spec['input']['spans'],remote.EARLY,w.END)
            if part is None:
                continue
            part=part.filter(pc.is_in(part['session'],value_set=subset))
            if len(part):
                current.update(pc.unique(part['session']).to_pylist())
                parts.append(part)
        provenance[rev]=dict(sha=source.footer,dates=sorted(current),groups=rows,reads=source.hashes[previous:])
    if not parts:
        raise ValueError('No eligible dates in the new archive')
    t=pa.concat_tables(parts).sort_by([('ts','ascending')])
    days=sorted(pc.unique(t['session']).to_pylist())
    if (pc.unique(t['asset']).to_pylist()!=[sym] or not remote.EARLY<=days[0]<=days[-1]<w.END or
         days!=sorted(d for m in provenance.values() for d in m['dates'])):
        raise ValueError('Unverified archive splice')
    path=tmp/(sym+'.parquet')
    pq.write_table(t,path,compression='zstd',row_group_size=16384)
    w.seal(tmp,identity,symbol=sym,source=provenance,days=days,rows=len(t))


def root(key,sym):
    if sym not in NAMES:
        raise ValueError('Unknown supplemental asset')
    return market.destination(key,'supplement',sym)


def verify(key,sym,origin):
    dest=root(key,sym)
    m=w.verify(dest,storage.digest([key,sym]))
    if (m['symbol']!=sym or set(m['files'])!={sym+'.parquet'} or not m['rows'] or
        m['days']!=sorted({d for v in m['source'].values() for d in v['dates']})):
        raise ValueError('Wrong stored fund')
    for rev,dates,rows in segments(origin,sym):
        v=m['source'][rev]
        if (v['sha']!=origin['footers'][rev]['footer'] or v['groups']!=rows or
              not set(v['dates'])<=dates or set(z['group'] for z in v['reads'])!={g[1] for g in rows}):
            raise ValueError('Changes in date or symbol scope')
    return m


def execute(number,selection=None):
    spec=contract(number)
    key=storage.digest(spec)
    names=sorted(NAMES) if not selection else sorted(set(selection))
    if not set(names)<=set(NAMES):
        raise ValueError('Outside validated fund list')
    meter=JobMeter()
    with study.track(w.scope(),'fit',dict(spec,requested=names)) as trial,requests.Session() as session:
        pool={}
        summary={}
        added=0
        for sym in names:
            with single_writer(w.path('training','locks',key,'supply-'+sym)):
                dest=root(key,sym)
                made=storage.publish(dest,lambda tmp:deliver(tmp,storage.digest([key,sym]),spec,sym,pool,session,meter))
                ok=verify(key,sym,spec['input']['origin'])
                added+=storage.tree_bytes(dest) if made else 0
                summary[sym]=dict(days=len(ok['days']),start=ok['days'][0],last=ok['days'][-1],rows=ok['rows'],
                               sha=storage.file_hash(dest/'manifest.json'))
                w.emit('fund_archive',attempt=trial.attempt,asset=sym,added=made,**summary[sym])
        info=dict(delivery=key,new_fits=0,new_bytes=added,received=sum(v.bytes for v in pool.values()),
                  resources=w.guard(meter))
        trial.result=dict(symbols=summary,**info)
        w.emit('supplement_ready',attempt=trial.attempt,**info)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('survey',type=int)
    p.add_argument('symbols',nargs='*')
    a=p.parse_args()
    execute(a.survey,a.symbols)
