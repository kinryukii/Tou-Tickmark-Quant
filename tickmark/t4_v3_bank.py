"""A read-only monthly adapter for original T4 families and the expanded V3 models."""
from datetime import datetime
from types import SimpleNamespace
from collections import OrderedDict,Counter
from functools import lru_cache
from pathlib import Path
import os
import numpy as np
from . import storage,t4_v3 as v,t4_v3_data as data,t4_v3_project as project,t4_v3_feeds as feeds
from . import t4_wide_bank as b,t4_wide as w
from .layout import safe_child

FIELDS=('sample_id','row','day','asset','rank','industry_or_etf','theme_mask','member_mask','segment','fund',
        'valid_minutes','feed_id','prior_source','supplementary','daily','source','pos','month')
SIMPLE=('history','live','anchor','schedule','legacy','paths','prices')
def signature(path):
    s=path.stat()
    return s.st_size,s.st_mtime_ns,s.st_ino

def build_index(m):
    from .t4_sector import single_writer
    from . import study
    proof=storage.read(v.path('training','grid.json'))
    if (proof['spec']['protocol']['measured']!=project.performance() or set(proof['months'])!=set(m.months)
            or proof['id']!=storage.digest(proof['months'])):
        raise ValueError('Unreleased execution grid')
    spec=v.register('V3 released index and resource fingerprint',['t4_v3_bank'],grid=proof['id'],
                    order='historical source row, day and permanent security. Hold all overlap flags.')
    folder=v.path('training','cache','roster')
    meter=v.JobMeter()
    with study.track(w.scope(),'fit',spec) as trial,single_writer(v.path('training','locks','roster')):
        def build(tmp):
            signatures={}
            totals=Counter()
            for j,month in enumerate(m.months):
                where=project.folder(month)
                info=storage.read(v.checked(where,'manifest.json',proof['months'][month]))
                maps={}
                if info['cutoff']!=w.END or info['month']!=month:
                    raise ValueError('Invalid roster provenance')
                for k in (*SIMPLE,'sequence','rows','windows'):
                    f=feeds.cache(month) if k=='sequence' else where
                    rec=storage.read(v.checked(f,'manifest.json',info['inputs'])) if k=='sequence' else info
                    fn=k+('.npz' if k in ('rows','windows') else '.npy')
                    maps[k]=signature(v.checked(f,fn,rec['files'][fn]))
                signatures[month]=maps
                totals.update(rows=info['rows'],eligible=info['trade'])
                if j%30==0:
                    w.emit('verified_inputs',i=j+1,rows=totals['rows'],resources=w.guard(meter))
            storage.write(tmp/'stamps.json',signatures)
            w.seal(tmp,proof['id'],total=totals)
        made=storage.publish(folder,build)
        rec=w.verify(folder,proof['id'])
        trial.result=dict(attempt=trial.attempt,grid=proof['id'],counts=rec['total'],new_fits=0,
                          new_bytes=storage.tree_bytes(folder) if made else 0,resources=w.guard(meter))
        w.emit('index_ready',**trial.result)

def groups(m):
    return [*w.SECTORS,*m.schema['stock_theme_bits'],*['hold_'+a for a in m.schema['stock_fund_bits']],
            *['etf_'+a for a in m.schema['stock_fund_bits']]]

def cohorts(m):
    labels=groups(m)
    if len(labels)!=len(set(labels)) or len(labels)!=74:
        raise ValueError('Unexpected T4 groups')
    for name in labels:
        if not name.startswith('etf_'):
            yield name,name,None
        else:
            for k,(lo,hi) in enumerate(m.spans[name[4:]]):
                if lo<=m.days[-1] and hi>=m.days[0]:
                    yield name+'_'+str(k),name,k
    yield 'per_security','per_security',None

def mask(m,column,name,segment):
    industry=column['industry_or_etf']
    if name=='per_security':
        return ~column['fund']
    if name in w.SECTORS or name in m.plan['input']['sectors']:
        return industry==name
    if name.startswith('hold_'):
        return (column['member_mask']&(1<<m.schema['stock_fund_bits'].index(name[5:])))!=0
    if name.startswith('etf_'):
        return (industry==name)&(column['segment']==segment)
    return (industry=='XLK')&((column['theme_mask']&(1<<m.schema['stock_theme_bits'].index(name)))!=0)

class Shared:
    def __init__(self):
        self.m=data.Market()
        grid=storage.read(v.path('training','grid.json'))
        self.key=grid['id']
        if self.key!=storage.digest(grid['months']) or set(grid['months'])!=set(self.m.months):
            raise ValueError('Unverified V3 input')
        folder=v.path('training','cache','roster')
        proof=w.verify(folder,self.key)
        self.stamps=storage.read(folder/'stamps.json')
        self.names={k:(n,s) for k,n,s in cohorts(self.m)}
        self.choices=grid['spec']['protocol']['measured']
        self.maps=OrderedDict()
        self.small=[]
        for j,month in enumerate(self.m.months):
            p=self.checked(j,'rows')
            with np.load(p,allow_pickle=False) as f:
                values={k:f[k] for k in ('industry_or_etf','fund','theme_mask','member_mask','segment')}
            self.small.append(values)
        if sum(len(x['fund']) for x in self.small)!=proof['total']['rows']:
            raise ValueError('Lost candidates')

    def checked(self,j,name):
        month=self.m.months[j]
        where=feeds.cache(month) if name=='sequence' else project.folder(month)
        file=safe_child(where,name+('.npz' if name in ('rows','windows') else '.npy'))
        if tuple(self.stamps[month][name])!=signature(file):
            raise ValueError('Changed evidence grid '+str(file))
        return file

    def read(self,j,k):
        key=j,k
        if key in self.maps:
            value=self.maps.pop(key)
        else:
            value=np.load(self.checked(j,k),mmap_mode='r',allow_pickle=False)
        self.maps[key]=value
        # Bound *addressed* regions. Do not let a 149-month view pin the working set.
        while len(self.maps)>12 or (len(self.maps)>1 and sum(x.nbytes for x in self.maps.values())>384*2**20):
            self.maps.popitem(last=False)
        return value

    def select(self,name,seg):
        return [np.flatnonzero(mask(self.m,x,name,seg)) for x in self.small]

class Bank(b.Bank):
    def __init__(self,common,label):
        m=common.m
        self.common=common
        self.label=label
        self.sector,self.segment=common.names[label]
        self.ref=SimpleNamespace(days=m.days,calendar=m.calendar,months=m.months,
                                 id=common.key,first_minute=29,hashes=common.stamps)
        self.day0=0
        self.stop=len(m.days)
        if self.segment is not None:
            first,end=m.spans[self.sector[4:]][self.segment]
            self.day0=int(np.searchsorted(m.days,first))
            self.stop=int(np.searchsorted(m.days,end,side='right'))
        self.clocks=np.array([int(datetime.fromisoformat(m.calendar[d][1]).timestamp()+60)*10**9 for d in m.days],'i8')
        self.origins=np.array([int(datetime.fromisoformat(m.calendar[d][0]).timestamp()+29*60)*10**9 for d in m.days],'i8')
        if not np.all(self.clocks[:-1]<self.origins[1:]) or m.days[-1]>=w.END:
            raise ValueError('Unreleased earlier outcome')
        self.commits=[common.key,label]
        columns={k:[] for k in FIELDS}
        for j,ix in enumerate(common.select(self.sector,self.segment)):
            if not len(ix):
                continue
            with np.load(common.checked(j,'rows'),allow_pickle=False) as a:
                ix=ix[np.argsort(a['row'][ix],kind='stable')]
                for k in FIELDS:
                    if k=='pos':
                        value=ix.astype('i4')
                    elif k=='month':
                        value=np.full(len(ix),j,'i2')
                    else:
                        value=a[k][ix]
                    columns[k].append(value)
        self.n=sum(len(x) for x in columns['day'])
        if not self.n:
            self.meta={'day':np.empty(0,dtype='i2')}
            return
        self.full={k:np.concatenate(z) for k,z in columns.items()}
        self.meta={k:self.full[k] for k in ('row','day','rank','asset','daily','supplementary')}
        self.meta.update(width=self.full['valid_minutes'],feed=self.full['feed_id'],prior=self.full['prior_source'],idx=np.arange(self.n))
        unique,rev=np.unique(self.meta['asset'],return_inverse=True)
        self.meta['ticker_id']=np.asarray([b.research._asset_id(a) for a in unique],np.int64)[rev]
        d=self.meta['day']
        if (np.any(np.diff(d)<0) or min(d)<self.day0 or max(d)>=self.stop
            or len(np.unique(self.meta['row']))!=self.n or np.max(self.meta['rank'])>200):
            raise ValueError('Bad source ordering for '+label)
        self.commits.append(storage.digest(self.full['sample_id'].tolist()))

    def parts(self,ids):
        if not len(ids):
            return
        if (ids<0).any() or (ids>=self.n).any():
            raise IndexError('Invalid T4 index')
        months=self.full['month'][ids]
        for j in np.unique(months):
            ix=np.flatnonzero(months==j)
            yield int(j),ix,self.full['pos'][ids[ix]]

    def load(self,rows,fields=b.NORMAL,*,side=None,stress=None):
        rows=np.asarray(rows,dtype='i8')
        result=self.subset(rows)
        for j,ix,pos in self.parts(rows):
            for name in fields:
                if name in self.meta:
                    continue
                if name not in SIMPLE:
                    raise ValueError('Unknown field '+name)
                x=self.common.read(j,name)
                if name=='paths':
                    x=x[:,:,slice(None) if side is None else slice(side,side+1),
                        slice(None) if stress is None else slice(stress,stress+1)]
                if name not in result:
                    result[name]=np.empty((len(rows),*x.shape[1:]),dtype=x.dtype)
                result[name][ix]=x[pos]
        return result

    def raw(self,rows):
        rows=np.asarray(rows,dtype='i8')
        out=np.empty((len(rows),390,5))
        for j,ix,pos in self.parts(rows):
            out[ix]=self.common.read(j,'sequence')[pos]
        zero=out[:,:,4]==0
        out[:,:,:4][zero]=out[:,:,3][zero,None]
        return out

if __name__=='__main__':
    build_index(data.Market())
