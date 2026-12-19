"""Publish pre-cutoff monthly order evidence and bounded, mmap-ready model inputs.

Only quantities used by the old comparators persist as a full cost curve. Other sizes
and parent paths are evaluated in bounded blocks and retained as forecasts/settlements.
"""
from collections import Counter,defaultdict,deque
from time import perf_counter
from argparse import ArgumentParser
from decimal import Decimal
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from . import t4_v3 as v,t4_v3_data as data,t4_v3_feeds as feeds,t4_v3_labels as labels,t4_v3_matrix as matrix
from . import t4_wide as w,storage,study,t4_minute_index as minute
from .resources import JobMeter
from .t4_sector import single_writer

CODE=['t4_v3_project','t4_v3_data','t4_v3_feeds','t4_v3_labels','t4_v3_matrix','t4_v3_batch']
W=data.W
def performance():
    import sqlite3,json
    from contextlib import closing
    scope=w.scope()/'research_trials.sqlite3'
    with closing(sqlite3.connect(scope.as_uri()+'?mode=ro',uri=True)) as db:
        picked={}
        for step in range(1,6):
            entries=db.execute("""SELECT a.id,d.id,d.spec,a.result FROM attempts a JOIN designs d ON d.id=a.design_id
                WHERE a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
                AND json_extract(d.spec,'$.protocol.design')=? AND json_extract(d.spec,'$.protocol.round')=?
                AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(a.result,'$.accepted')=1
                AND json_extract(d.spec,'$.plan')=? ORDER BY a.id DESC""",(v.NAME,step,w.END,storage.digest(v.plan())))
            for num,key,src,raw in entries:
                spec=json.loads(src)
                proof=json.loads(raw)
                item=storage.read(v.path('training','perf',str(num)+'.json'))
                runs=item.pop('runs')
                if (proof!=item or key!=proof['id'] or not proof['agree'] or not proof['accepted']
                    or not all(x['answer']==runs[0]['answer'] for x in runs)
                    or [int(x['fast']) for x in runs]!=[0,1,1,0] or proof['rows']<1):
                    raise ValueError('Unaudited performance decision')
                names=[k for k in spec['code'] if k!='t4_v3_bench']
                if any(spec['code'][k]!=a for k,a in w.pipeline._implementation(*names).items()):
                    continue
                if 'kernel' in spec['protocol'] and spec['protocol']['kernel']!=labels.compiler()[1]['files']:
                    continue
                picked[str(step)]=[num,key]
                break
    if len(picked)!=5:
        raise ValueError('Mismatch in optimization certificates: '+str(picked.keys()))
    return picked

def folder(month):
    return v.path('training','cache','open30',month)

def definition(m):
    return v.register('V3 shared execution grid and historical capacity',CODE,
        measured=performance(),binary=labels.compiler()[1]['files'],source=v.RELEASE,
        orders=w.SHARES,months=m.months,opening=v.clock.POLICY,
        legacy='10-share binary at each legacy point; normal and stress 10/1000 same observations',
        history='20 prior calendar sessions, matching vendor, security, session length, membership source and ETF segment',
        missing='unknown prefix encoded -1-fill, no imputation or future incorporation, short sessions masked',
        task='no real account, order proxy only; extra size curves are calculated on demand')

def volumes(x):
    vol=x[:,30:389,4]
    area=np.lib.stride_tricks.sliding_window_view(vol,5,axis=1)
    return area.sum(axis=2)

def history(h,idx,sizes,width):
    # idx points exclusively to eligible prior sessions. Sentinel row 0 is entirely missing.
    hist=np.empty((len(idx),len(sizes),W,5),dtype='f4')
    sch=np.empty((len(idx),len(sizes),W),dtype='i2')
    k=np.arange(W)
    for first in range(0,len(idx),64):
        sl=slice(first,first+64)
        a=h[idx[sl]]*.01
        available=np.isfinite(a)
        count=available.sum(axis=1)
        a[~available]=0.
        denom=np.maximum(count,1)
        avg=a.sum(axis=1)/denom
        positive=avg>0
        for col,q in enumerate(sizes):
            fill=(np.minimum(a,float(q))/float(q)).sum(axis=1)/denom
            ratio=np.zeros_like(fill)
            ratio[positive]=np.logaddexp(0,np.log(float(q))-np.log(avg[positive]))
            dest=hist[sl,col]
            dest[:,:,0]=fill
            dest[:,:,1]=count
            dest[:,:,2]=ratio
            dest[:,:,3]=count==0
            dest[:,:,4]=(count>0)&(~positive)
            valid=k<width[sl,None]
            dest[~valid]=0
            fill[~valid]=-1.
            best=np.maximum.accumulate(fill[:,::-1],axis=1)[:,::-1]
            hits=np.where(valid&(fill==best),k,width[sl,None]-1)
            sch[sl,col]=np.minimum.accumulate(hits[:,::-1],axis=1)[:,::-1]
    return hist,sch

class Past:
    def __init__(self,m):
        self.index=minute.MinuteIndex()
        self.funds=feeds.fund_sources(m)
        self.records=defaultdict(deque)
        self.last=-1

    def warm(self,m,month,r):
        from .t4_tech_etf_path import read_month
        result=[]
        present=set(zip(r['date'],r['asset']))
        q=pq.ParquetFile(self.index._part('months/'+month+'.parquet')).read(use_threads=False)
        by=defaultdict(dict)
        for row in q.to_pylist():
            d,a=row['session'],row['asset']
            if (d,a) in present or row['first']<28:
                continue
            if (d,a) not in by[row['source_id']] or row['stream']!='base':
                by[row['source_id']][d,a]=row
        for fid,entries in by.items():
            for i,row in enumerate(entries.values()):
                row['ordinal']=i
            for i,src in minute._source(fid,self.index.files[str(fid)],list(entries.values()),self.index.hours):
                row=list(entries.values())[i]
                result.append((row['session'],row['asset'],src['vendor'],src['tape'],
                                'xlk' if row['sector']=='XLK' else 'other_stocks',-1))
        missing={}
        for d in m.days:
            if d[:7]!=month:
                continue
            for a,ranges in m.spans.items():
                if (d,a) in present:
                    continue
                for seg,(l,u) in enumerate(ranges):
                    if l<=d<=u:
                        missing[len(missing)]=dict(day=d,asset=a,segment=seg)
        if missing:
            for src in read_month(missing,self.funds[month],m.calendar,month,Counter()):
                row=missing[src['row']]
                d,a=row['day'],row['asset']
                if src['first']<28:
                    # A missing date outside the frozen input roster may not silently be admitted.
                    raise ValueError('Unexpected additional early ETF '+a+' '+d)
                result.append((d,a,src['vendor'],src['tape'],'etf_4_supplement' if a in m.supp else 'etf_27',row['segment']))
        return result

    def rows(self,m,month,r,raw):
        warm=self.warm(m,month,r)
        extra=np.full((len(warm),390,5),np.nan)
        arrivals=[]
        for i,(d,a,feed,tape,src,segment) in enumerate(warm):
            q=np.frombuffer(tape,'<f8').reshape(-1,5)
            extra[i,:len(q)]=q
            arrivals.append((m.time[d],(a,feed,len(q)-35,src,segment),-1-i))
        for i,(d,a,f,n,src,seg) in enumerate(zip(r['day'],r['asset'],r['feed_id'],r['valid_minutes'],r['source'],r['segment'])):
            arrivals.append((int(d),(a,int(f),int(n),src,int(seg)),i))
        current=volumes(raw)
        more=volumes(extra)
        table=[np.full(W,np.nan)]
        counts=np.zeros((len(raw),20),dtype='i4')
        seen={}
        for d,key,i in sorted(arrivals):
            if d<self.last:
                raise ValueError('Reversed market chronology')
            self.last=d
            rec=self.records[key]
            while rec and rec[0][0]<d-20:
                rec.popleft()
            if rec and rec[-1][0]>=d:
                raise ValueError('Duplicate warm history')
            if i>=0:
                for j,(day,vol) in enumerate(rec):
                    loc=id(vol)
                    if loc not in seen:
                        seen[loc]=len(table)
                        table.append(vol)
                    counts[i,j]=seen[loc]
            rec.append((d,(current[i] if i>=0 else more[-i-1]).copy()))
        for key in list(self.records):
            if self.records[key][-1][0]<self.last-20:
                del self.records[key]
        return np.stack(table),counts,len(warm)
def legacy(m,r,raw,half):
    """Legacy binary labels at their original half-hour decisions. Identical feature support."""
    out=np.full((len(raw),12,19),np.nan)
    out[:,:,:13]=half
    keep=np.isfinite(half[:,:,:13]).all(axis=2)
    out[:,:,13][keep]=np.log1p(10.)
    out[:,:,14][keep]=10./np.exp(half[:,:,10][keep])
    clocks=np.arange(30,375,30)
    ref=raw[:,clocks-2,3]
    end=raw[:,clocks+14,3]
    valid=np.isfinite(ref)&np.isfinite(end)&(clocks[None,:]<(r['valid_minutes'][:,None]+35-14))
    windows=clocks[:,None,None]+np.array([0,10])[None,:,None]+np.arange(5)
    vol=raw[:,windows,4]
    valid&=np.isfinite(vol).all(axis=(2,3))
    px=raw[:,windows,0]
    extreme=np.flatnonzero(((px.max(axis=(2,3))>=1.999999999*ref)&valid).any(axis=1))
    valid[extreme]=False
    for i in extreme:
        d=str(r['date'][i])
        out[i,:,15:]=labels.original(raw[i],d,r['asset'][i],m.calendar[d],w.SHARES,legacy=True)[:,15:]
    i,j=np.where(valid)
    if not len(i):
        return out
    maximum=np.zeros(len(raw))
    np.maximum.at(maximum,i,ref[i,j])
    fraction=np.minimum(10_000_000,vol[i,j].astype('i8')*10000)
    before=fraction.cumsum(axis=2)-fraction
    fraction=np.minimum(fraction,np.maximum(0,10_000_000-before))/10_000_000
    qty=fraction.sum(axis=2)
    out[i,j,17:]=qty
    for side,sign in enumerate((1,-1)):
        trade=np.where(fraction>0,px[i,j]*(1+sign*.0005),0.)
        delta=sign*(maximum[i,None,None]-trade*(1+sign*.0001))
        reward=(fraction*delta).sum(axis=2)/maximum[i,None]*1e4
        out[i,j,15+side]=(reward[:,0]-reward[:,1])*(maximum[i]/ref[i,j])+sign*(qty[:,0]-qty[:,1])*((end[i,j]-maximum[i])/ref[i,j]*1e4)
    return out

def save_month(tmp,m,r,raw,month,key,past,meter):
    h,idx,warm=past
    fields=m.fields(month,r,'minutes')
    hist,sch=history(h,idx,w.SHARES,r['valid_minutes'])
    if not np.array_equal(hist[:,0,:,1],fields['prior_count']) or not np.array_equal(hist[:,0,:,4]>0,fields['zero']):
        mis=(hist[:,0,:,1]!=fields['prior_count'])|((hist[:,0,:,4]>0)!=fields['zero'])
        q=np.flatnonzero(mis.any(axis=1))
        raise ValueError('Prior volume evidence mismatch '+str((month,len(q),Counter(r['source'][q]),list(q[:6]))))
    np.save(tmp/'history.npy',hist,allow_pickle=False)
    np.save(tmp/'schedule.npy',sch,allow_pickle=False)
    np.save(tmp/'anchor.npy',fields['anchor'],allow_pickle=False)
    np.save(tmp/'live.npy',fields['live'],allow_pickle=False)
    # The index into prior sessions is needed to recompute smaller quantities without an expanded grid.
    vols=volumes(raw)
    np.savez_compressed(tmp/'windows.npz',vols=h,previous=idx)
    del hist,sch,fields,vols
    leg=legacy(m,r,raw,m.fields(month,r,'half_hour'))
    np.save(tmp/'legacy.npy',leg,allow_pickle=False)
    ref,last=feeds.marks(raw,r['valid_minutes'])
    np.save(tmp/'prices.npy',np.column_stack((ref,last)),allow_pickle=False)
    for i in sorted(set([0,len(raw)-1,*np.flatnonzero(np.isfinite(leg[:,:,0]).any(axis=1))[:2]])):
        d=str(r['date'][i])
        prior=leg[i,np.flatnonzero(np.isfinite(leg[i,:,0]))[0],:2] if np.isfinite(leg[i,:,0]).any() else None
        z=labels.original(raw[i],d,r['asset'][i],m.calendar[d],w.SHARES,prior,True)
        if not np.allclose(leg[i],z,equal_nan=True,atol=1e-9,rtol=1e-11):
            raise ValueError('Legacy comparator changed '+str(np.argwhere(~np.isclose(leg[i],z,equal_nan=True))[:4]))
    del leg
    np.savez(tmp/'rows.npz',**{k:(a.astype('U') if a.dtype.hasobject else a)
          for k,a in r.items() if k in ('sample_id','day','date','rank','asset','row','segment','fund','source',
          'industry_or_etf','member_mask','theme_mask','valid_minutes','daily','feed_id','prior_source','supplementary')})
    out=np.lib.format.open_memmap(tmp/'paths.npy',mode='w+',dtype='<f8',shape=(len(raw),2,2,2,W,2))
    def block(rows):
        return rows,labels.for_rows(m,r,raw,rows)
    def ordered():
        for start in range(0,len(raw),96):
            stop=min(start+96,len(raw))
            free=w.guard(meter)['system_available_physical_bytes']
            if free<1500*2**20:
                # The measured parallel-worker bound includes the interpreter. Serial execution
                # needs only incremental memory, below 8 MiB for each 8-order block.
                for i in range(start,stop,8):
                    w.guard(meter)
                    yield block(np.arange(i,min(stop,i+8)))
            else:
                chunks=[np.arange(i,min(stop,i+32)) for i in range(start,stop,32)]
                yield from matrix.bounded_map(block,chunks,meter,192*2**20)
    try:
        for count,(ids,a) in enumerate(ordered()):
            out[ids]=a
            if not count:
                i=ids[0]
                d=str(r['date'][i])
                oracle=labels.original(raw[i],d,r['asset'][i],m.calendar[d],w.SHARES)
                if not np.array_equal(oracle,a[0],equal_nan=True):
                    raise ValueError('V3 path differs from ledger')
        out.flush()
    finally:
        out._mmap.close()
    del out
    w.seal(tmp,key,rows=len(raw),month=month,warm=warm,inputs=storage.file_hash(feeds.cache(month)/'manifest.json'),
           stock=int((~r['fund']).sum()),daily34=int(np.isfinite(r['daily']).all(axis=1).sum()),
           short=int((r['valid_minutes']==data.SHORT).sum()),trade=int((r['rank']<=150).sum()))

def prepare(end=None):
    m=data.Market()
    spec=definition(m)
    meter=JobMeter()
    if end and end not in m.months:
        raise ValueError('Unregistered month')
    parts=[d for d in m.months if not end or d<=end]
    dest=v.path('training','grid.json')
    with study.track(w.scope(),'fit',dict(spec,until=end)) as trial,single_writer(v.path('training','locks','open30')):
        w.emit('projection_start',attempt=trial.attempt,steps=spec['protocol']['measured'],months=len(parts))
        totals=Counter()
        prev=Past(m)
        hashes={}
        start=perf_counter()
        first=next((k for k,month in enumerate(parts) if not folder(month).exists()),len(parts))
        for j,month in enumerate(parts):
            key=storage.digest([v.RELEASE,month,'V3-grid-1',spec['protocol']['binary']])
            target=folder(month)
            if j>=first-3 and first<len(parts):
                r=m.roster(month)
                raw=feeds.open_raw(m,month,r)
                past=prev.rows(m,month,r,raw)
                if storage.publish(target,lambda tmp:save_month(tmp,m,r,raw,month,key,past,meter)):
                    totals.update(new_bytes=storage.tree_bytes(target),new_months=1)
                del r,raw,past
            info=w.verify(target,key)
            if info['inputs']!=storage.file_hash(feeds.cache(month)/'manifest.json'):
                raise ValueError('Changed quote cache')
            hashes[month]=storage.file_hash(target/'manifest.json')
            totals.update({k:info[k] for k in ('rows','stock','trade','warm','short','daily34')})
            status=dict(attempt=trial.attempt,month=month,index=j+1,total=len(parts),counts=totals,resources=w.guard(meter))
            storage.atomic_write(v.path('training','progress','projection.json'),status)
            if j%10==9 or j in (0,first,len(parts)-1):
                w.emit('projection',**status)
        if not end:
            meta=dict(spec=spec,months=hashes,id=storage.digest(hashes))
            if dest.exists() and storage.read(dest)['months']!=hashes:
                raise ValueError('Conflicting V3 release')
            if not dest.exists():
                storage.atomic_write(dest,meta)
        trial.result=dict(new_fits=0,**status)

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--through')
    prepare(ap.parse_args().through)
