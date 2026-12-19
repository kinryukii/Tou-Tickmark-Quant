"""As-of V3 features. Separate order quantity, shared minute and security-day columns."""
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
import pyarrow.parquet as pq

from . import (storage,t4_wide as w,t4_v3 as v,t4_v3_compact as compact,
               t4_v3_costcheck as costcheck,t4_v3_labels as labels,t4_v3_reference as ref)
from .t3_peer_groups import ANCHORS
from .t4_wide_context import VIEWS, PAIRS
from tools import t4_v3_daily as daily

SIZES=compact.SIZES
MAIN=SIZES.index(10)
LOGSIZE=np.log1p(np.asarray(SIZES,dtype='d')).astype('f')
EXTRA=('vwap_gap','range_position','from_open','r1','r3','r10','acceleration',
       'volatility_change','abnormal_volume','sector_relative','spy_relative','qqq_relative','theme_relative')
# The same feature coordinates support two independent response vectors. Negating a column
# and its fitted coefficient for the sell side would leave the same standardized Ridge score.
Q=6
BASE=20
M=Q+BASE+2*len(EXTRA)
LEVEL=tuple(i for i in range(32) if i not in daily.EXTRA)
ADAPTED=tuple(34+(daily.EXTRA+list(LEVEL)).index(i) for i in range(32))
CLOSE=tuple(range(66,98))
AVAILABILITY=98
D=98+8+32+32
OWNERS=tuple(i for i,k in enumerate(w.DAILY) if not k.endswith('_present'))+tuple(range(34,61))
LINKS={**dict(PAIRS),**{i:98+i for i in range(8)},**{j:106+i for i,j in enumerate(ADAPTED)}}
if len(OWNERS)!=48 or len(set(ADAPTED))!=32:
    raise ValueError('Incompatible enhanced feature map')

def columns():
    result={}
    for key,name in zip(('F0','F1','F2','F3','F4'),('minute','base8','peer16','path26','all34')):
        result[key]=tuple(w.DAILY.index(x) for x in VIEWS[name])
    result['F5_close']=CLOSE+tuple(range(138,170))
    result['F5_adapted']=ADAPTED+tuple(range(106,138))
    result['F6']=tuple(range(61))
    result['F11']=result['F6']+tuple(range(98,106))+tuple(LINKS[i] for i in range(34,61))
    result['F12']=result['F11']
    return result

def local(owners):
    if len(set(owners))!=len(owners) or any(x not in OWNERS for x in owners):
        raise ValueError('Selection unit must be the feature and its mask')
    return tuple(sorted([*owners,*(LINKS[x] for x in owners)]))

def design(view,owners=()):
    c=local(owners) if view in ('F7','F8','F9','F10') else columns()[view]
    return np.array([*range(M if view=='F12' else Q+BASE),*(M+i for i in c)],dtype='i4')

def encode(base,close,adapt):
    n=len(base)
    if base.shape!=(n,34) or adapt.shape!=close.shape or adapt.shape!=(n,32):
        raise ValueError('Wrong daily widths')
    a=np.empty((n,D),dtype='d')
    a[:,:34]=base
    a[:,ADAPTED]=adapt
    a[:,CLOSE]=close
    a[:,98:106]=np.isfinite(base[:,:8])
    a[:,106:138]=np.isfinite(adapt)
    a[:,138:170]=np.isfinite(close)
    a[~np.isfinite(a)]=0
    return a

def extended(raw,width,controls):
    """At open+29+j the most recent readable minute starts at open+27+j."""
    x=raw[:,:382]
    op,hi,lo,cl,vol=np.moveaxis(x,-1,0)
    ok=(cl>0)&(vol>0)&np.isfinite(cl)&np.isfinite(vol)
    price=np.where(ok,cl,np.nan)
    first=np.where(ok[:,0]&(op[:,0]>0),op[:,0],np.nan)
    t=np.arange(27,382)
    p=price[:,27:]
    def rolling(a,n):
        c=np.cumsum(np.where(np.isfinite(a),a,0.),axis=1)
        ct=np.cumsum(np.isfinite(a),axis=1)
        return np.where(ct[:,27:]-ct[:,27-n:382-n]==n,c[:,27:]-c[:,27-n:382-n],np.nan)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        vol0=np.where(ok,vol,0.)
        # No carried quotes. Zero-volume minutes do not move the VWAP or extremes.
        usable=np.logical_and.accumulate(ok|((vol==0)&np.isfinite(cl)),axis=1)[:,27:]
        value=np.cumsum(np.where(ok,cl*vol0,0.),axis=1)[:,27:]
        vwap=np.where(usable,value/np.cumsum(vol0,axis=1)[:,27:],np.nan)
        high=np.maximum.accumulate(np.where(ok,hi,-np.inf),axis=1)[:,27:]
        low=np.minimum.accumulate(np.where(ok,lo,np.inf),axis=1)[:,27:]
        location=np.where(usable&(high>low),(p-low)/(high-low),np.nan)
        opened=p/first[:,None]-1.
        r1,r3,r10=[p/price[:,27-j:382-j]-1. for j in (1,3,10)]
        acc=r3-(price[:,24:379]/price[:,21:376]-1.)
        sq=np.empty_like(price)
        sq[:,0]=np.nan
        sq[:,1:]=np.square(price[:,1:]/price[:,:-1]-1.)
        recent=rolling(sq,5)
        diff=np.sqrt(np.maximum(0.,recent/5))-np.sqrt(np.maximum(0.,(rolling(sq,20)-recent)/15))
        v5=rolling(vol,5)
        prior=rolling(vol,20)-v5
        unusual=np.where(prior>0,np.log1p(3*v5/prior)-np.log(2.),np.nan)
        a=np.stack((p/vwap-1.,location,opened,r1,r3,r10,acc,diff,unusual,
                    *(opened-y for y in controls)),axis=-1).astype('f')
    if a.shape!=(len(width),355,len(EXTRA)):
        raise ValueError('Unexpected intraday controls')
    a[(t-27)>=width[:,None]]=np.nan
    a[~np.isfinite(a)]=np.nan
    return a

def minute(live,width,extra):
    n=len(width)
    out=np.empty((n,355,M-Q),'f')
    t=np.arange(355)
    out[:,:,0]=29+t
    out[:,:,1]=width[:,None]-1-t
    for values,start in ((live,2),(extra,BASE)):
        k=values.shape[-1]
        mask=~np.isfinite(values)
        out[:,:,start:start+k]=np.where(mask,0.,values)
        out[:,:,start+k:start+2*k]=mask
    return out

def inputs():
    r=storage.read(v.path('training','reference.json'))
    d=storage.read(v.path('training','state.json'))
    c={str(k):costcheck.verified(k) for k in (11,12)}
    if not all(c.values()):
        raise ValueError('Missing compact grid verification')
    return dict(reference=r,daily=d,optimizations=c,producer=storage.file_hash(daily.__file__),
                grid=storage.read(v.path('training','grid.json'))['id'])

def manifest(root,key,h):
    a=storage.read(v.checked(root,'manifest.json',h))
    if a['id']!=key or a['scope']!='development' or a['cutoff']!=w.END or a['labels'] or a['release']!=v.RELEASE:
        raise ValueError('Incorrect feature release')
    return a

@dataclass
class Block:
    day:np.ndarray
    ids:np.ndarray
    width:np.ndarray
    raw:np.ndarray
    daily:np.ndarray
    minute:np.ndarray
    info:np.ndarray
    schedule:np.ndarray
    fallback:object

    def target(self,pick,scenario=0,sizes=SIZES):
        return compact.selected(self.raw,self.width,sizes,pick,scenario,fallback=self.fallback)

    def samples(self):
        t=compact.anchors(self.day,self.width)
        target=self.target(compact.positions(t,self.width))
        cost=target[:,:,:,:-1:3,0]
        future=target[:,:,:,2:-1:3,0]
        usable=np.isfinite(cost)&np.isfinite(future)&(t[:,None,None,:]>=0)
        if not np.array_equal(usable[:,:,0],usable[:,:,1]):
            raise ValueError('Direction-dependent missing proof requires independent support')
        mask=usable[:,:,0]
        i,q,j=np.where(mask)
        u=t[i,j]
        z=np.empty((len(i),M),'f')
        z[:,0]=LOGSIZE[q]
        z[:,1:Q]=self.info[i,q,u]
        z[:,Q:]=self.minute[i,u]
        y=future[i,q,:,j]-cost[i,q,:,j]
        weight=1./mask.sum(axis=2)[i,q]
        return z,y,weight,i,q,u

class Source:
    def __init__(self,common,bound):
        self.common=common
        self.m=common.m
        self.bound=bound
        d,r=bound['daily'],bound['reference']
        self.dr=daily.root(d['key'])
        self.rr=ref.root(r['key'])
        self.dm=manifest(self.dr,d['key'],d['hash'])
        self.rm=manifest(self.rr,r['key'],r['sha'])
        if (self.rm['grid']!=common.key or common.key!=bound['grid'] or self.dm['extra']!=daily.EXTRA
            or self.rm['days']!=len(self.m.days) or max(self.m.days)>=w.END):
            raise ValueError('Incompatible V3 sources')
        self.references={}
        self.months=OrderedDict()
        self.themes=[ANCHORS[k] for k in self.m.schema['stock_theme_bits']]

    def prices(self,symbol):
        if symbol not in self.references:
            name=symbol+'.npy'
            p=v.checked(self.rr,name,self.rm['files'][name])
            a=np.load(p,mmap_mode='r',allow_pickle=False)
            if a.shape!=(len(self.m.days),355):
                raise ValueError('Bad benchmark grid')
            self.references[symbol]=a
        return self.references[symbol]

    def controls(self,bk,ids):
        day=bk.full['day'][ids]
        sector=bk.full['industry_or_etf'][ids]
        fund=bk.full['fund'][ids]
        bits=bk.full['theme_mask'][ids]
        parent=np.full((len(ids),355),np.nan,'f')
        for k in w.SECTORS:
            use=(sector==k)|(fund&(k=='XLK'))
            if use.any():
                parent[use]=self.prices(k)[day[use]]
        theme=np.zeros_like(parent)
        count=np.zeros_like(parent,'i2')
        for j,symbol in enumerate(self.themes):
            ix=np.flatnonzero((bits&(1<<j))!=0)
            if len(ix):
                a=self.prices(symbol)[day[ix]]
                valid=np.isfinite(a)
                theme[ix]+=np.where(valid,a,0.)
                count[ix]+=valid
        theme=np.divide(theme,count,out=np.full_like(theme,np.nan),where=count>0)
        return parent,self.prices('SPY')[day],self.prices('QQQ')[day],theme

    def month(self,j):
        if j in self.months:
            self.months.move_to_end(j)
            return self.months[j]
        name=self.m.months[j]+'.parquet'
        path=v.checked(self.dr,name,self.dm['files'][name])
        table=pq.read_table(path,columns=['sample_id','day','close32','total32','changes'],use_threads=False)
        def array(k,size):
            return table[k].combine_chunks().values.to_numpy().reshape(-1,size)
        adj=array('total32',32).copy()
        adj[:,daily.LEVEL]=array('changes',3)
        with np.load(self.common.checked(j,'windows'),allow_pickle=False) as f:
            vol,prev=f['vols'],f['previous']
        a=table['sample_id'].to_numpy()
        ix=np.argsort(a)
        if np.any(a[ix][1:]==a[ix][:-1]):
            raise ValueError('Nonunique daily keys')
        result=(a[ix],ix,table['day'].to_numpy(),array('close32',32),adj,vol,prev)
        self.months[j]=result
        while len(self.months)>2:
            self.months.popitem(last=False)
        return result

    def block(self,bk,ids):
        ids=np.asarray(ids,dtype='i8')
        if not len(ids) or bk.common is not self.common:
            raise ValueError('Invalid feature batch')
        width=bk.meta['width'][ids]
        day=bk.meta['day'][ids]
        raw=bk.raw(ids)
        live=bk.load(ids,fields=('live',))['live']
        n=len(ids)
        d=np.empty((n,D),'d')
        info=np.empty((n,len(SIZES),355,5),'f')
        schedule=np.empty((n,len(SIZES),355),'i2')
        for j,ix,pos in bk.parts(ids):
            a,order,days,close,adj,vol,prev=self.month(j)
            key=bk.full['sample_id'][ids[ix]]
            index=np.searchsorted(a,key)
            if np.any(index>=len(a)) or not np.array_equal(a[index],key):
                raise ValueError('Unmatched daily feature key')
            rows=order[index]
            if not np.array_equal(days[rows],day[ix]):
                raise ValueError('Mismatched session')
            d[ix]=encode(bk.meta['daily'][ids[ix]],close[rows],adj[rows])
            info[ix],schedule[ix]=compact.history(vol,prev[pos],SIZES,width[ix])
        def fallback(i,q):
            date=self.m.days[day[i]]
            return labels.original(raw[i],date,bk.meta['asset'][ids[i]],self.m.calendar[date],q)
        x=minute(live,width,extended(raw,width,self.controls(bk,ids)))
        return Block(day,ids,width,raw,d,x,info,schedule,fallback)
