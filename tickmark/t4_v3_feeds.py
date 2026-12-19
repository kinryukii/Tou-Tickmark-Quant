"""Bounded raw reconstruction for V3. The transient quote projection has no execution outcomes."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from argparse import ArgumentParser
from time import perf_counter
from datetime import datetime
import numpy as np
import pyarrow.parquet as pq
from . import t4_v3 as v,t4_v3_data as data,t4_wide as w,storage,study,t4_wide_bars as bars
from . import t4_minute_index as minute
from .layout import safe_child
from .resources import JobMeter
from .t4_sector import single_writer

def cache(month):
    return v.path('training','cache','quotes',month)

def identity(m,month):
    if month not in m.months:
        raise ValueError('Not a V3 month')
    return storage.digest([v.RELEASE,m.plan['input']['index'],m.plan['input']['etf_archives'],month,'V3-selected-quote-1'])

def fund_sources(m):
    loc=defaultdict(list)
    conf=m.schema['source_sets']
    def prior(code):
        s=conf[code]
        key=s['projection']
        folder=w.path('training','industry-funds-open30-v2',key,'index')
        proof=storage.read(v.checked(folder,'manifest.json',s['manifest_sha256']))
        spec=storage.read(v.checked(folder,'spec.json',proof['files']['spec.json']))
        if storage.digest(spec)!=key or proof['cutoff']!=w.END:
            raise ValueError('Invalid ETF prior')
        return spec['input']
    main=prior('etf_27')
    extra=prior('etf_4_supplement')['augmentation']
    if extra['original']!=conf['etf_27']['projection']:
        raise ValueError('Incompatible supplemental ETF')
    for key,kind,part,sha in main['commitments']:
        if key not in m.plan['input']['etf_archives'] or kind not in ('symbols','months'):
            raise ValueError('ETF source changed')
        root=safe_child(v.ROOT,'etf-ohlcv-open30-v1',key,kind,part)
        info=storage.read(v.checked(root,'manifest.json',sha))
        if info['id']!=key or info['cutoff']!=w.END or info['high']>w.END:
            raise ValueError('ETF out of range')
        feed=bars.VENDORS.index('syncster' if kind=='symbols' else 'finnhub_archive')
        for sym,entry in info['observed'].items():
            if sym not in m.spans or max(entry['dates'])>=w.END:
                raise ValueError('ETF outside approved dates')
            for month in sorted({d[:7] for d in entry['dates']}.intersection(m.months)):
                loc[month].append((sym,safe_child(root,sym+'.parquet'),entry['sha'],feed))
    for sym,sha in extra['commitments'].items():
        root=safe_child(v.ROOT,'etf-ohlcv-open30-v1',extra['delivery'],'supplement',sym)
        info=storage.read(v.checked(root,'manifest.json',sha))
        if sym not in m.supp or info['cutoff']!=w.END or max(info['days'])>=w.END:
            raise ValueError('Unregistered supplementary ETF')
        for month in sorted({d[:7] for d in info['days']}.intersection(m.months)):
            loc[month].append((sym,safe_child(root,sym+'.parquet'),info['files'][sym+'.parquet'],
                               bars.VENDORS.index('alpaca_archive')))
    return loc

def index_rows(m,index,month,r):
    pos={(r['date'][i],r['asset'][i],int(r['feed_id'][i])):i for i in np.flatnonzero(~r['fund'])}
    t=pq.ParquetFile(index._part('months/'+month+'.parquet'),page_checksum_verification=True).read(use_threads=False)
    groups=defaultdict(list)
    seen=set()
    for row in t.to_pylist():
        k=row['session'],row['asset'],row['vendor']
        if k[0][:7]!=month:
            raise ValueError('Changed stock month')
        if k not in pos:
            continue
        i=pos[k]
        if i in seen or row['first']>=v.clock.KNOWN:
            raise ValueError('Ambiguous stock quote')
        seen.add(i)
        row['ordinal']=int(i)
        groups[row['source_id']].append(row)
    if len(seen)!=len(pos):
        raise ValueError('Unrecovered stock sources: '+str(len(pos)-len(seen)))
    return groups

def restore(m,index,etfs,month,r,threads):
    from .t4_tech_etf_path import read_month
    x=np.full((len(r['day']),390,5),np.nan)
    filled=np.zeros(len(x),bool)
    def place(i,row):
        a=np.frombuffer(row['tape'],dtype='<f8').reshape(-1,5)
        if (row['vendor']!=r['feed_id'][i] or filled[i] or len(a)!=r['valid_minutes'][i]+35
                or row['first']>=v.clock.KNOWN or not np.isfinite(a[:v.clock.KNOWN,4]).any()):
            raise ValueError('Wrong minute source')
        x[i,:len(a)]=a
        filled[i]=True
    groups=index_rows(m,index,month,r)
    def load(fid):
        for i,row in minute._source(fid,index.files[str(fid)],groups[fid],index.hours):
            place(i,row)
    if threads>1:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for _ in pool.map(load,groups):
                pass
    else:
        for fid in groups:
            load(fid)
    lookup={int(i):dict(day=str(r['date'][i]),asset=r['asset'][i]) for i in np.flatnonzero(r['fund'])}
    for row in read_month(lookup,etfs[month],m.calendar,month,Counter()):
        place(row['row'],row)
    if not filled.all():
        raise ValueError('Incomplete quote source')
    return x

def marks(raw,width):
    i=np.arange(len(raw))
    ref_index=27-np.isfinite(raw[:,27::-1,4]).argmax(axis=1)
    ref=raw[i,ref_index,3]
    last=raw[i,width.astype('i4')+34,3].copy()
    return ref,last

def build(tmp,m,index,etfs,month,threads):
    r=m.roster(month)
    raw=restore(m,index,etfs,month,r,threads)
    ref,last=marks(raw,r['valid_minutes'])
    prices=m.fields(month,r,'close_marks')
    if not np.array_equal(ref,r['mark_at_minute_29'],equal_nan=True):
        raise ValueError('Unmatched first mark '+str((~np.isclose(ref,r['mark_at_minute_29'],equal_nan=True)).sum()))
    if not np.array_equal(last,prices,equal_nan=True):
        raise ValueError('Mismatched closing marks '+str((~np.isclose(last,prices,equal_nan=True)).sum()))
    np.save(tmp/'sequence.npy',raw,allow_pickle=False)
    w.seal(tmp,identity(m,month),purpose='rebuildable bounded sequence and label workspace; not a new vendor delivery',
           mapping=storage.digest(r['sample_id'].tolist()),n=len(raw),stock=int((~r['fund']).sum()),
           sessions=len(set(r['date'])),short=int((r['valid_minutes']==data.SHORT).sum()),
           incomplete=int((~np.isfinite(prices)).sum()))

def open_raw(m,month,r,verify=True):
    folder=cache(month)
    rec=w.verify(folder,identity(m,month),all_files=verify)
    if rec['n']!=len(r['day']) or rec['mapping']!=storage.digest(r['sample_id'].tolist()):
        raise ValueError('Substituted sequence rows')
    return np.load(folder/'sequence.npy',mmap_mode='r',allow_pickle=False)

def prepare(parts,threads=1):
    meter=JobMeter()
    m=data.Market()
    if not parts:
        parts=m.months
    if not set(parts)<=set(m.months) or len(set(parts))!=len(parts) or threads not in [1,2,3,4]:
        raise ValueError('Unregistered scope')
    spec=v.register('V3 pinned selected minute projection',['t4_v3_feeds','t4_v3_data','t4_minute_index',
         't4_wide_bars','t4_tech_etf_path'],months=parts,threads=threads,limit='one month of aligned raw windows; no decisions or models')
    with study.track(w.scope(),'fit',spec) as trial,single_writer(v.path('training','locks','quotes')):
        w.emit('quotes_start',attempt=trial.attempt,months=len(parts),threads=threads,resources=w.guard(meter))
        totals=Counter()
        index=minute.MinuteIndex()
        etfs=fund_sources(m)
        for j,month in enumerate(parts):
            now=perf_counter()
            target=cache(month)
            made=storage.publish(target,lambda tmp:build(tmp,m,index,etfs,month,threads))
            proof=w.verify(target,identity(m,month))
            totals.update(rows=proof['n'],stock=proof['stock'],missing_mark=proof['incomplete'],short=proof['short'],
                          bytes=storage.tree_bytes(target) if made else 0,new_parts=int(made))
            status=dict(attempt=trial.attempt,month=month,index=j+1,total=len(parts),counts=totals,resources=w.guard(meter))
            storage.atomic_write(v.path('training','progress','quotes.json'),status)
            if not j or j%10==9 or j+1==len(parts):
                w.emit('quotes',seconds=round(perf_counter()-now,3),**status)
        trial.result=dict(new_fits=0,**status)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('months',nargs='*')
    p.add_argument('--threads',type=int,default=1)
    a=p.parse_args()
    prepare(a.months,a.threads)
