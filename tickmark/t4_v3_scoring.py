"""T4.2 development comparisons on the same security-day, authorized quantity and side."""
import numpy as np
from . import (t4_v3 as v,t4_v3_reduce as reduce,t4_v3_tail as tail,t4_v3_joint as joint,t4_v3_adjust as adj,
               t4_v3_resample as draw,t4_v3_paired as paired,t4_v3_diagnostics as diag)
RULE=v.STUDY['assessment']
FLAGS=('issued','trigger','deadline','fallback','other','absent')
SCOPE='Within each size x side, cost saved and fill change use the same security-days, two single-parent references and both normal and stress, including fallbacks. Also show only the direct and deadline subset and all supported plans in separate denominators. Worst 5% of absolute costs is equal mass per date. Extreme slippage is a sensitivity check.'
INFERENCE='Synchronized 2,000 block draws on the complete development calendar. Block lengths 5/10/20, primary 10. Cost improvement and fill change are positive in the favorable direction. At least 200 plans and 60 dates per arm. At least 1,000 common valid draws. Maximum absolute centered studentized deviation across all eligible competitors, directions, sizes, references, outcomes and cohorts. Report no S grade before the complete family is available.'
STABILITY='For the stability diagnostic require at least two years and two trailing 252-session windows with 200 orders on 60 dates. Windows end every 63 sessions counting backward from the last eligible decision. Over half of supported years and windows must meet the point gate. Report all windows. No stability requirement changes the preregistered point gate.'

def select(stats):
    count,days,mean=paired.means(stats)[:3]
    return np.column_stack((count,days,mean))
def point(x):
    ok=np.isfinite(x).all(axis=-1)
    ok&=(x[...,0]>=RULE['min_plans'])&(x[...,1]>=RULE['min_dates'])
    cost=(x[...,[2,3,6,7]]>=RULE['bps']).all(axis=-1)
    fill=(x[...,[4,5,8,9]]>=-RULE['max_fill_loss']).all(axis=-1)
    return ok,ok&cost&fill

def recurring(z):
    ok,pass_gate=point(z)
    n=ok.sum(axis=0)
    good=pass_gate.sum(axis=0)
    return np.column_stack((n,good,(n>=2)&(2*good>n)))

class Panel:
    """One side and order size. Only three cost columns retained per order after daily reduction."""
    def __init__(self,calendar,day,k,fast):
        self.fast=fast
        self.calendar=np.asarray(calendar,dtype='i4')
        self.day=np.asarray(day,dtype='i4')
        self.k=k
        if (not k or not len(calendar) or self.calendar.max()>=int(v.w.END[:4]) or self.day.ndim!=1
            or (len(day) and (min(day)<0 or max(day)>=len(calendar) or (self.day[1:]<self.day[:-1]).any()))):
            raise ValueError('Invalid day alignment')
        self.cursor=0
        self.values=np.empty((k,3,len(day)),dtype='d')
        self.table=np.zeros((len(calendar),k,9))
        self.flags=np.zeros((k,len(FLAGS)),dtype='i8')
        shape=(k,3,10)
        self.full=np.zeros((4,*shape))
        self.source=np.zeros((k,10))
        self.common=np.zeros((k,10))
    @staticmethod
    def update(dest,table):
        n,t,_,_,z=paired.means(table)
        dest[:,0]+=n
        dest[:,1]+=t
        dest[:,2:]+=z.sum(axis=0)
    def add(self,day,a,base,flags):
        """Every call must contain complete dates. No denomination is inferred from model availability."""
        n=len(day)
        if not n:return
        s=slice(self.cursor,self.cursor+n)
        if (not np.array_equal(day,self.day[s]) or s.stop<len(self.day) and self.day[s.stop]==day[-1]
                or a.shape!=(n,self.k,3,10) or flags.shape!=(n,self.k)
                or flags.dtype.kind not in 'iu' or flags.min()<1 or flags.max()>5):
            raise ValueError('Broken order block')
        self.cursor=s.stop
        self.values[:,:,s]=a[...,0].transpose(1,2,0)
        d0=int(day[0])
        end=int(day[-1])+1
        local=day-d0
        daily,raw,relatives=reduce.reduce(local,a,base,flags,end-d0,self.fast)
        self.full[0]+=daily.sum(axis=0)
        self.full[1]+=raw.sum(axis=0)
        self.full[2]+=(daily>0).sum(axis=0)
        self.full[3]+=np.divide(raw,daily,out=np.zeros_like(raw),where=daily>0).sum(axis=0)
        self.flags[:,0]+=(flags!=5).sum(axis=0)
        for j in range(1,6):
            self.flags[:,j]+=(flags==j).sum(axis=0)
        self.table[d0:end]=relatives[0]
        self.update(self.common,relatives[1])
        self.update(self.source,relatives[2])
    def finish(self,proof,meter):
        if self.cursor!=len(self.day) or (self.flags[:,1:].sum(axis=1)!=len(self.day)).any():
            raise ValueError('Incomplete scoring book')
        years=np.unique(self.calendar)
        out=dict(years=years,flags=self.flags,total=np.array(self.cursor,dtype='i8'),known=self.full[0],
             abs_orders=diag.divide(self.full[1],self.full[0]),known_dates=self.full[2],
             abs_days=diag.divide(self.full[3],self.full[2]),paired=select(self.table))
        for name,m in [('model_only',self.source),('within_suite',self.common)]:
            out[name]=np.column_stack((m[:,:2],diag.divide(m[:,2:],m[:,1,None])))
        out['annual']=np.stack([select(self.table[self.calendar==y]) for y in years])
        end=int(self.day[-1])+1 if len(self.day) else 0
        first=int(self.day[0]) if len(self.day) else 0
        stops=list(reversed(range(end,first+251,-63)))
        out['window_end']=np.asarray(stops,dtype='i4')
        out['rolling']=np.stack([select(self.table[t-252:t]) for t in stops]) if stops else np.zeros((0,self.k,10))
        out['stable_year']=recurring(out['annual'])
        out['stable_window']=recurring(out['rolling'])
        out['tail']=np.stack([tail.tails(self.day,self.values[:,z,:].T,proof['tailcheck']['accepted']) for z in range(3)],axis=1)
        eligible,_=point(out['paired'])
        for length in RULE['blocks']:
            nvalid=np.zeros(self.k,dtype='i4')
            se=np.full((self.k,8),np.nan)
            maximum=np.zeros(draw.B)
            index=np.flatnonzero(eligible)
            for i in range(0,len(index),24):
                v.w.guard(meter)
                ix=index[i:i+24]
                weights=draw.table(len(self.calendar),length)
                mu,samples=joint.bootstrap(self.table[:,ix],weights,proof['jointcheck']['accepted'])
                np.testing.assert_allclose(mu,out['paired'][ix,2:],atol=1e-10,rtol=1e-10)
                nvalid[ix],se[ix],m=adj.bounds(mu,samples,out['paired'][ix,0],out['paired'][ix,1],proof['adjustcheck']['accepted'])
                np.maximum(maximum,m,out=maximum)
            out['valid_'+str(length)]=nvalid
            out['se_'+str(length)]=se
            out['max_'+str(length)]=maximum
        return out
