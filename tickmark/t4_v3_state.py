"""F13 child release state, known by the T4 decision, and delayed training labels."""
from dataclasses import dataclass
import numpy as np
from . import (t4_v3_features as f,t4_v3_batch as batch,t4_v3_child as child,t4_v3_feeds as feeds,
               t4_v3_paths as paths,t4_v3_qty as qty,t4_v3_matrix as matrix)

STATIC=('original','released','confirmed','working','outstanding','remaining_fraction',
        'confirmed_vwap_bp','has_fill','time_budget')
VARIABLE=('since_fill','since_release','waiting_bp','known_mark')
STATE=(*STATIC,*VARIABLE)
BASE=f.M+len(STATE)
DAILY=np.array(f.columns()['F12'])
P=BASE+len(DAILY)
SHAPE=(1+P+2,)*2
ARMS=('F12_batch','F13')
VIEW={'F12_batch':np.r_[0:f.M,BASE:P],'F13':np.arange(P)}

def market(b):
    ref,last=feeds.marks(b.raw,b.width)
    if not np.all(np.isfinite(ref)&(ref>0)):
        raise ValueError('Unknown first decision mark')
    # No interpolation or future quote. The latest available minute at t=0 is index 27.
    current=b.raw[:,27:382,3]
    known=np.isfinite(current)&(np.arange(355)<b.width[:,None])
    bp=np.where(known,(current/ref[:,None]-1.)*10000.,0.)
    return ref,last,bp,known

def fixed(r,ref):
    if (np.any(r.prior[:,2]>r.release) or np.any(r.prior[:,3]!=0)
            or np.any(r.child+r.prior[:,0]/1e6>r.parent+1e-9)):
        raise ValueError('Release requires expired prior children and confirmed proof')
    done=r.prior[:,0]/1e6
    rem=r.parent-done
    seen=done>0
    price=np.divide(r.prior[:,1],done,out=np.zeros(len(done)),where=seen)
    paid=np.where(seen,(price/ref[r.row]-1.)*1e4,0.)
    return np.column_stack((r.parent,r.child,done,np.zeros(len(done)),rem,rem/r.parent,paid,seen,
                            r.width-1-r.release))

def varying(r,static,bp,known,index,t):
    row=r.row[index]
    return np.column_stack((np.where(static[index,7]>0,t-r.prior[index,2],0.),t-r.release[index],
                             bp[row,t]*static[index,5],known[row,t]))

def labels(raw,row,t,amount,ref,end):
    # Cost per submitted child share, on the same initial reference and close as its parent.
    lots,notional,_,gap=child.fill5(raw,row,t,amount,0)
    _,_,slip,fee=batch.SCENARIOS[0]
    filled=lots/1e6
    price=notional/(ref[row]*amount)
    delta=(notional-filled*ref[row])/(ref[row]*amount)*1e4
    opportunity=(end[row]-ref[row])*(1.-filled/amount)/ref[row]*1e4
    result=np.column_stack([sign*delta+price*slip+price*(1+sign*slip/1e4)*fee+sign*opportunity
                            for sign in (1,-1)])
    result[gap]=np.nan
    return result

def collect(b,cap,marks):
    """Supervision from a fixed release exercise independent of model forecasts. Mature rows only."""
    ref,last,bp,known=marks
    samples=[]
    # If two policies are identical on all possible states, count them only once.
    def teacher(r):
        return np.minimum(r.release+((b.day[r.row].astype('i4')+7*r.plan+3*r.k)%11),r.width-1)
    def trace(r,_):
        # Rotation covers the whole admissible decision clock, plus immediate and wait10.
        span=r.width-1-r.release
        t=r.release[:,None]+np.column_stack((np.zeros(len(span),'i4'),np.minimum(10,span),
                 (b.day[r.row].astype('i4')*37+r.plan*19+r.k*7)%np.maximum(1,span)))
        ok=t<r.width[:,None]-1
        ok[:,2]&=(t[:,2]!=t[:,0])&(t[:,2]!=t[:,1])
        i,k=np.where(ok)
        if not len(i):
            return
        now=t[i,k]
        wait=np.minimum(now+10,r.width[i]-1)
        row=r.row[i]
        amount=r.child[i]
        y=labels(b.raw,row,wait,amount,ref,last)-labels(b.raw,row,now,amount,ref,last)
        keep=np.isfinite(y).all(axis=1)
        if not keep.any():
            return
        i,row,amount,now,y=[a[keep] for a in (i,row,amount,now,y)]
        st=fixed(r,ref)
        j=cap.index(r.row,r.child)
        x=np.column_stack((qty.LOG[amount],cap.info[j[i],now],b.minute[row,now],st[i],
                           varying(r,st,bp,known,i,now)))
        # Normalize observed anchors within each child. Full parent importance proportional to authorized shares.
        weight=(amount/r.parent[i])/np.bincount(i,minlength=len(span))[i]
        samples.append((row,x,y,weight,r.plan[i]))
    paths.simulate(b.raw,b.width,0,teacher,trace=trace)
    if not samples:
        return None
    row,x,y,weight,plan=[np.concatenate(part) for part in zip(*samples,strict=True)]
    order=np.argsort(row,kind='stable')
    key=row*len(paths.UNIQUE)+plan
    # Reauthorizations cannot overweight a parent. A supported parent contributes one vote.
    den=np.bincount(key,weights=weight)
    weight/=den[key]
    if not np.isfinite(x).all() or not np.all(weight>0):
        raise ValueError('Invalid F13 training sample')
    return row[order],x[order],y[order],weight[order],int(np.count_nonzero(den))

def moments(b,example,fast=True):
    if example is None:
        return np.zeros(SHAPE)
    row,x,y,wt,_=example
    daily=np.ascontiguousarray(b.daily[:,DAILY])
    if not fast:
        return matrix.weighted(np.column_stack((x,daily[row])),y,wt)
    starts=np.r_[0,np.flatnonzero(row[1:]!=row[:-1])+1]
    d=daily[row[starts]]
    a=np.empty((len(row),BASE+3))
    a[:,0]=1.
    a[:,1:-2]=x
    a[:,-2:]=y
    a*=np.sqrt(wt)[:,None]
    reduced=a.T@a
    a*=a[:,:1].copy()
    sums=np.add.reduceat(a,starts,axis=0)
    cross=sums.T@d
    result=np.empty(SHAPE)
    left=np.r_[0:BASE+1,P+1:P+3]
    result[np.ix_(left,left)]=reduced
    result[left,BASE+1:-2]=cross
    result[BASE+1:-2,left]=cross.T
    result[BASE+1:-2,BASE+1:-2]=d.T@(d*sums[:,:1])
    return result

def fit(g):
    coefs=np.zeros((len(ARMS),2,P+1))
    for j,k in enumerate(ARMS):
        use=VIEW[k]
        terms=matrix.fit(matrix.select(g,use,2),1.,2)
        coefs[j][:,0]=terms[0]
        coefs[j][:,1+use]=terms[1:].T
    if not np.isfinite(coefs).all():
        raise ValueError('Nonfinite F13 fit')
    return coefs
