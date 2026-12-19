"""Read compact verified projections by industry and calendar origin. No future fold rows for fitting."""
from collections import OrderedDict
from datetime import datetime,timedelta
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from . import (storage,t4_wide as w,t4_wide_frames as frames,t4_research as research,
               t4_sector_data as sector,t4_intraday_data as orders)
from .layout import safe_child

META=('row','day','width','asset','rank','daily','feed','prior','supplementary')
NORMAL=('history','live','schedule','anchor','paths')
FIRST=30
STEP=20
SHORT=144
WIDTH=324
ALL_FIELDS=(*META,*NORMAL,'prices','legacy')


def fixed(block,n,side):
    """Order features reconstructed in the original, registered column order."""
    count=len(block['day'])
    q=len(w.SHARES)
    x=np.zeros((count,q,n,len(sector.FEATURES)),np.float32)
    elapsed=np.arange(n,dtype=np.float32)
    x[:,:,:,0]=np.log1p(np.asarray(w.SHARES))[None,:,None]
    x[:,:,:,1]=60+elapsed
    x[:,:,:,2]=block['width'][:,None,None]-1-elapsed
    hist=block['history'][:,:,:n]
    x[:,:,:,3:6]=hist[:,:,:,:3]
    x[:,:,:,15]=hist[:,:,:,3]
    x[:,:,:,25]=hist[:,:,:,4]
    live=block['live'][:,:n]
    missing=~np.isfinite(live)
    x[:,:,:,6:15]=np.where(missing,0.,live)[:,None,:,:]
    if side:
        x[:,:,:,6:15:3]*=-1
    x[:,:,:,16:25]=missing[:,None,:,:]
    return x.reshape(-1,n,x.shape[-1])


def realtime(x):
    result=np.concatenate([x[...,:5],x[...,6:15]],axis=-1)
    result[...,5:][x[...,16:25]>0]=np.nan
    return result


def deadline(width):
    return np.repeat(width.astype(np.int32)-1,2)


def grid(schedule,ends):
    # Starts after a missing forecast follow the schedule frozen at the first missing decision.
    col=np.arange(schedule.shape[1])
    if np.any((schedule<col)&(col<=ends[:,None])) or np.any(schedule>ends[:,None]):
        raise ValueError('Noncausal capacity schedule')
    return schedule[np.arange(len(schedule))[:,None],np.minimum(col+1,ends[:,None])]


def paths(a,side,stress=0,n=WIDTH):
    p=a['paths'][:,:,side,stress,:n].reshape(-1,n,2).copy()
    f=p[:,:,1]
    f[f<0]=np.nan
    return p


def paired(p,waits):
    if np.any((waits<0)|(waits>=p.shape[1])):
        raise ValueError('Unbounded teacher')
    return np.concatenate((p,p[np.arange(len(p))[:,None],waits]),axis=2)


def ready_rows(y,ends):
    paired=np.isfinite(y[:,:,:2])&np.isfinite(y[:,:,2:])
    paired&=(np.arange(y.shape[1])<ends[:,None])[:,:,None]
    weights=paired/np.maximum(1,paired.sum(axis=1,keepdims=True))
    return weights,paired.any(axis=2)


def choose(values,schedule,ends,*,waits=False):
    """Equivalent to t4_intraday.choose/teacher_paths, with a stop bound for short sessions."""
    cols=np.arange(values.shape[1])
    missing=~np.isfinite(values)
    choices=np.where(missing| (values>=0) | (cols>=ends[:,None]),cols,values.shape[1])
    if waits:
        first=np.minimum.accumulate(choices[:,::-1],axis=1)[:,::-1]
        idx=np.arange(len(ends))[:,None]
        acts=np.where(missing[idx,first.clip(max=values.shape[1]-1)],schedule[idx,first.clip(max=values.shape[1]-1)],first)
        answer=acts[idx,np.minimum(cols+1,ends[:,None])].astype(np.int16)
        if np.any((answer<=cols)&(cols<ends[:,None])) or np.any(answer>ends[:,None]):
            raise ValueError('Invalid continuation')
        return answer
    first=choices.min(axis=1)
    ix=np.arange(len(first)),first
    gaps=missing[ix]&(first<ends)
    start=np.where(gaps,schedule[ix],first).astype(np.int16)
    # 0 normal model trigger, 1 deadline, 2 historical fallback.
    return start,np.where(gaps,2,first==ends).astype(np.int8),values[:,0],values[ix]


def frames_for(tape_key,partial=None):
    spec,tape,prior,meta=frames.contracts(tape_key)
    key=storage.digest(spec)
    if partial:
        months=tuple(m for m in sorted(tape['months']) if partial[0]<=m<=partial[1])
        if not months:
            raise ValueError('Empty pilot')
        hashes={m:storage.file_hash(w.path('training','projections',key,m,'manifest.json')) for m in months}
    else:
        _,state=frames.source(key)
        hashes=state['months']
        if set(hashes)!=set(tape['months']) or state['tape']!=tape_key:
            raise ValueError('Partial projection')
    return SimpleNamespace(id=key,tape=tape,calendar=meta['calendar'],hashes=hashes,
                           days=tuple(sorted(meta['calendar'])),months=sorted(hashes))


class Bank:
    def __init__(self,ref,sector_id):
        if sector_id not in w.SECTORS:
            raise ValueError('Only a disclosed industry can enter training')
        self.ref,self.sector=ref,sector_id
        self.day0=next(i for i,d in enumerate(ref.days) if d[:7]>=ref.months[0])
        self.stop=max(i for i,d in enumerate(ref.days) if d[:7]<=ref.months[-1])+1
        self.files=[]
        self.meta={}
        self.pieces=[]
        pieces={k:[] for k in META}
        offsets=[0]
        count=0
        self.commits=[]
        self.cache=OrderedDict()
        for m in ref.months:
            folder=w.path('training','projections',ref.id,m)
            if storage.file_hash(safe_child(folder,'manifest.json'))!=ref.hashes[m]:
                raise ValueError('Substituted T4 projection')
            info=w.verify(folder,storage.digest([ref.id,m]),all_files=False)
            fname=sector_id+'.npz'
            presence=info['sectors'].get(sector_id,{}).get('days',0)
            if not presence:
                continue
            f=safe_child(folder,fname)
            if storage.file_hash(f)!=info['files'][fname]:
                raise ValueError('Industry payload hash mismatch')
            with np.load(f,allow_pickle=False) as obj:
                if set(obj.files)!=set(ALL_FIELDS) or len(obj['day'])!=presence:
                    raise ValueError('Sector shard shape changed')
                for k in META:
                    pieces[k].append(obj[k])
            self.files.append((f,m,f.stat().st_size,f.stat().st_mtime_ns))
            self.commits.append(info['files'][fname])
            count+=presence
            offsets.append(count)
        self.offsets=np.array(offsets)
        if not count:
            raise ValueError('No disclosed dates for '+sector_id)
        self.meta={k:np.concatenate(v) for k,v in pieces.items()}
        d=self.meta['day']
        if (np.any(np.diff(d)<0) or d[0]<self.day0 or d[-1]>=self.stop or len(np.unique(self.meta['row']))!=count
                or np.any((self.meta['rank']<1)|(self.meta['rank']>200))):
            raise ValueError('Invalid membership or timestamps')
        self.meta['ticker_id']=np.array([research._asset_id(a) for a in self.meta['asset']],np.int64)
        self.meta['idx']=np.arange(count)
        self.clocks=(np.array([int((datetime.fromisoformat(ref.calendar[d][1])+timedelta(minutes=1)).timestamp()) for d in ref.days],np.int64)*10**9)
        self.origins=(np.array([int((datetime.fromisoformat(ref.calendar[d][0])+timedelta(minutes=30)).timestamp()) for d in ref.days],np.int64)*10**9)
        if np.any(self.clocks[:-1]>=self.origins[1:]) or ref.days[-1]>=w.END:
            raise ValueError('Overlapping decision and maturity clocks')

    def dates(self,a,b):
        return np.arange(*np.searchsorted(self.meta['day'],(a,b)))

    def history(self,origin,length=None):
        if not self.day0<origin<=self.stop:
            raise ValueError('Out-of-range fitting clock')
        d=self.dates(max(self.day0,origin-length) if length else self.day0,origin)
        if len(d) and (self.meta['day'][d[-1]]>=origin or
                self.clocks[self.meta['day'][d[-1]]]>=self.cutoff(origin)):
            raise ValueError('Immature T4 label')
        return d

    def cutoff(self,i):
        return self.origins[i] if i<len(self.ref.days) else sector._ns(w.END+'T00:00:00+00:00')

    def name(self,i):
        return self.ref.days[i] if i<len(self.ref.days) else w.END

    def folds(self,step=STEP,*,first=FIRST):
        return [*range(self.day0+first,self.stop,step),self.stop]

    def subset(self,rows):
        return {k:v[rows] for k,v in self.meta.items()}

    def load(self,rows,fields=NORMAL,*,side=None,stress=None):
        rows=np.asarray(rows,dtype=np.int64)
        if not len(rows) or np.min(rows)<0 or np.max(rows)>=self.offsets[-1] or np.any(np.diff(rows)<0):
            raise ValueError('Bad T4 row order')
        out=self.subset(rows)
        file_ids=np.searchsorted(self.offsets[1:],rows,side='right')
        for g in np.unique(file_ids):
            f,m,size,tick=self.files[g]
            st=f.stat()
            if (size,tick)!=(st.st_size,st.st_mtime_ns):
                raise ValueError('Training inputs were replaced')
            lo,hi=np.searchsorted(file_ids,(g,g+1))
            section=rows[lo:hi]-self.offsets[g]
            with np.load(f,allow_pickle=False) as obj:
                for k in fields:
                    val=obj[k]
                    if k=='paths':
                        if side is not None:
                            val=val[:,:,side:side+1]
                        if stress is not None:
                            val=val[:,:,:,stress:stress+1]
                    if k not in out:
                        out[k]=np.empty((len(rows),*val.shape[1:]),dtype=val.dtype)
                    out[k][lo:hi]=val[section]
                    del val
        return out

    def raw(self,rows):
        tapes=np.full((len(rows),390,5),np.nan)
        file_ids=np.searchsorted(self.offsets[1:],rows,side='right')
        for i in np.unique(file_ids):
            m=self.files[i][1]
            if m not in self.cache:
                f,_=frames.verified_tape(self.ref.tape,m)
                needed=set(self.meta['row'][self.offsets[i]:self.offsets[i+1]].tolist())
                source={}
                for b in pq.ParquetFile(f).iter_batches(batch_size=256,columns=['row','tape'],use_threads=False):
                    for j,r in enumerate(b['row'].to_pylist()):
                        if r in needed:
                            source[r]=np.frombuffer(b['tape'][j].as_py(),dtype='<f8').reshape(-1,5)
                if set(source)!=needed:
                    raise ValueError('Sequence source lost alignment')
                self.cache[m]=source
                if len(self.cache)>4:
                    self.cache.popitem(last=False)
            for j in np.flatnonzero(file_ids==i):
                t=self.cache[m][int(self.meta['row'][rows[j]])]
                tapes[j,:len(t)]=t
        zero=tapes[:,:,4]==0
        tapes[:,:,:4][zero]=tapes[:,:,3][zero,None]
        return tapes


def sequence(tape,anchor,orders_index,minute):
    starts=anchor[orders_index//2,minute].astype(np.int64)
    if np.any(starts<0):
        raise ValueError('Missing sequence')
    return research.sequence.expand_sequence(tape.reshape(-1,5),(orders_index//2)*390+starts)


def make_block(bank,a,n):
    x=np.stack([fixed(a,n,i) for i in (0,1)],axis=1).reshape(-1,n,26)
    sched=np.repeat(a['schedule'][:,:,:n].reshape(-1,n),2,axis=0)
    side=np.tile(np.arange(2,dtype=np.int8),len(sched)//2)
    paired=a['paths'][:,:,:,0,:n].reshape(-1,n,2)
    data=np.zeros((*paired.shape[:2],4))
    data[:,:,0]=paired[:,:,0]
    data[:,:,1]=np.where(paired[:,:,1]>=0,paired[:,:,1],-1-paired[:,:,1])
    data[:,:,2]=paired[:,:,1]>=0
    release=np.repeat(bank.clocks[a['day']],4)
    if np.any(release>=bank.cutoff(int(max(a['day']))+1)):
        raise ValueError('Missing maturity guard')
    return dict(x=x.reshape(-1,26),schedule=sched,side=side,outcomes=data,
                maturity_ns=np.broadcast_to(release[:,None,None],(*sched.shape,2)),
                first_at=bank.ref.calendar[bank.name(int(min(a['day'])))][0])
