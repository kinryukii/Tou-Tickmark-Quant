"""Dated market and constituent-specific references for open+29 T4 V3."""
from collections import Counter
from datetime import datetime
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from . import t4_v3 as v,t4_wide as w,t4_v3_bank as bank,storage,study,t3_review_bars as bars
from . import t3_history_minutes as history,t4_v3_pressure as pressure
from .layout import safe_child
from .t4_sector import single_writer
from tools import t4_v3_public as public

PRODUCT='released-relative-minutes-v3'

def inventory():
    records=[]
    layout=w.LAYOUT
    for path,s,lo,hi,source,sha,_,_ in bars.extra(layout,'sector'):
        if s in w.SECTORS:
            records.append((s,source,lo,hi,str(path.relative_to(layout.data)),sha))
    base=safe_child(layout.data,'T3','sector-etf-minutes','美股分钟线')
    for source in history.SOURCES:
        for year in range(2019,2026):
            folder=safe_child(base,source,'year='+str(year))
            for p in sorted((*folder.glob('*/*.parquet'),*folder.glob('*/*/*.parquet'))):
                if p.stem not in (*w.SECTORS,*public.SYMBOLS):
                    continue
                path=safe_child(folder,*p.relative_to(folder).parts)
                meta=safe_child(path.parent,path.stem+'.source.json')
                if not meta.is_file():
                    continue
                info=storage.read(meta)
                if (info['asset']!=p.stem or info['source']!=source or
                    info['quarter']!=p.relative_to(folder).parts[0]):
                    raise ValueError('Unmatched sector receipt')
                lo,hi,key=bars.physical(path)
                if key not in ('asset','cusip') or not lo or hi>=w.END:
                    raise ValueError('Invalid sector file')
                records.append((p.stem,source,lo,hi,str(path.relative_to(layout.data)),info['sha256']))
    urls,spec=public.recipes()
    for s,url in urls.items():
        path=public.destination(spec,s)
        if not path.is_dir():
            continue
        meta=storage.read(safe_child(path,'manifest.json'))
        f=safe_child(path,'bars.parquet')
        lo,hi,key=bars.physical(f)
        if (key!='asset' or meta['url']!=url or meta['symbol']!=s or meta['cutoff']!=w.END
            or hi>=w.END or [lo,hi]!=[meta['first'],meta['last']]):
            raise ValueError('Unknown market minute version')
        records.append((s,'syncster',lo,hi,str(f.relative_to(layout.data)),meta['sha256']))
    records.sort(key=lambda r:(r[0],history.SOURCES.index(r[1]),r[2],r[4]))
    if len(set(r[4] for r in records))!=len(records):
        raise ValueError('Duplicated sector minute delivery')
    return records

def root(key):
    return safe_child(v.ROOT,PRODUCT,key)

def scan(m,record):
    symbol,provider,lo,hi,relative,sha=record
    p=v.checked(w.LAYOUT.data,relative,sha)
    start={d:int(datetime.fromisoformat(m.calendar[d][0]).timestamp())*1000000 for d in m.days if lo<=d<=hi}
    length={d:int((datetime.fromisoformat(m.calendar[d][1])-datetime.fromisoformat(m.calendar[d][0])).total_seconds()/60)
            for d in start}
    series={}
    reader=pq.ParquetFile(p)
    symbol_field='asset' if 'asset' in reader.schema.names else 'cusip'
    fields=[symbol_field,'session','ts','open','close','volume']
    for group in reader.iter_batches(batch_size=65536,columns=fields,use_threads=False):
        if pc.unique(pc.cast(group[symbol_field],pa.string())).to_pylist()!=[symbol]:
            raise ValueError('Unexpected fund in reference stream')
        days=pc.cast(group['session'],pa.string())
        dates=pc.dictionary_encode(days)
        code=dates.indices.to_numpy()
        ticks=pc.cast(group['ts'],pa.timestamp('us',tz='UTC'))
        if not pc.all(pc.equal(pc.strftime(ticks,format='%Y-%m-%d'),days)).as_py():
            raise ValueError('Mismatched reference session')
        t=pc.cast(ticks,pa.int64()).to_numpy()
        op,cl,vol=[pc.cast(group[k],pa.float64()).to_numpy(zero_copy_only=False) for k in fields[3:]]
        for j,d in enumerate(dates.dictionary.to_pylist()):
            if d not in start:
                continue
            if d not in series:
                series[d]=history._Day(length[d])
            ix=np.flatnonzero(code==j)
            delta=t[ix]-start[d]
            ok=(delta>=0)&(delta<length[d]*60000000)&(delta%60000000==0)
            a=ix[ok]
            series[d].add(delta[ok]//60000000,op[a],cl[a],vol[a])
    for d,x in series.items():
        if x.conflicted[0] or not x.entry[0]>0:
            continue
        last=x.close[27:27+length[d]-35]
        yield m.time[d],np.where(last>0,last/x.entry[0]-1.,np.nan)

def direct(raw,valid):
    price=raw[:,27:382,3]
    volume=raw[:,27:382,4]
    first=raw[:,0,0]
    use=(volume>0)&(price>0)&(raw[:,0,4,None]>0)&(first[:,None]>0)
    return np.where(use&(np.arange(355)<valid[:,None]),price/first[:,None]-1.,np.nan)

def publish(tmp,m,common,records,names,key,spec,meter):
    count={}
    used=Counter()
    # One symbol at a time, select vendor solely at the first decision with the first 28 completed bars.
    for symbol in names:
        pressure.headroom(meter,1050)
        paths=np.full((len(m.days),355),np.nan,dtype='f')
        source=np.full(len(m.days),-1,dtype='i2')
        if symbol not in m.schema['stock_fund_bits']:
            for i,r in enumerate(records):
                if r[0]!=symbol:
                    continue
                w.guard(meter)
                for d,x in scan(m,r):
                    if source[d]>=0 or not np.isfinite(x[0]):
                        continue
                    source[d]=i
                    paths[d,:len(x)]=x
                    used[r[1]]+=1
        else:
            for j,a in enumerate(common.small):
                ix=np.flatnonzero(a['industry_or_etf']=='etf_'+symbol)
                if not len(ix):
                    continue
                with np.load(common.checked(j,'rows'),allow_pickle=False) as q:
                    day=q['day'][ix]
                    width=q['valid_minutes'][ix]
                if np.any(source[day]!=-1) or len(day)!=len(np.unique(day)):
                    raise ValueError('Repeated ETF reference')
                paths[day]=direct(common.read(j,'sequence')[ix],width)
                source[day]=-2
                common.maps.clear()
        count[symbol]=dict(visible=int(np.isfinite(paths).sum()),days=int(np.isfinite(paths).any(axis=1).sum()))
        np.save(tmp/(symbol+'.npy'),paths,allow_pickle=False)
        np.save(tmp/(symbol+'-input.npy'),source,allow_pickle=False)
    storage.write(tmp/'spec.json',spec)
    w.seal(tmp,key,scope='development',release=v.RELEASE,grid=common.key,days=len(m.days),
           coverage=count,vendors=dict(used),labels=False)

def main():
    meter=v.JobMeter()
    pressure.headroom(meter,1380)
    common=bank.Shared()
    m=common.m
    names=(*w.SECTORS,*public.SYMBOLS,*m.schema['stock_fund_bits'])
    files=inventory()
    spec=v.register('extended price controls, development inputs only',
        ['t4_v3_reference','t3_review_bars','t3_history_minutes','t4_v3_bank'],providers=files,grid=common.key,
        rules='One supplier selected at open+29 using positive open and exact 28th completed close. No splicing. An absent exact published minute stays missing. Original ETF feeds retain strategy breaks.',
        assets=names,producer=storage.file_hash(public.__file__),identity='T4 price relative to same regular session open. Revised history, no original publication proof.')
    key=storage.digest(spec)
    dest=w.LAYOUT.delivery_path(root(key))
    with study.track(w.scope(),'fit',spec) as t,single_writer(v.path('training','locks','reference')):
        w.emit('reference_start',trial=t.attempt,files=len(files),symbols=len(names))
        made=storage.publish(dest,lambda tmp:publish(tmp,m,common,files,names,key,spec,meter))
        rec=w.verify(dest,key)
        ref=dict(key=key,sha=storage.file_hash(dest/'manifest.json'))
        path=v.path('training','reference.json')
        if path.exists() and storage.read(path)!=ref:
            raise ValueError('Do not overwrite frozen price controls')
        if not path.exists():
            storage.atomic_write(path,ref)
        t.result=dict(attempt=t.attempt,**ref,new_fits=0,new_bytes=storage.tree_bytes(dest) if made else 0,
                 days={s:x['days'] for s,x in rec['coverage'].items()},resources=w.guard(meter))
        w.emit('reference_ready',**t.result)

if __name__=='__main__':
    main()
