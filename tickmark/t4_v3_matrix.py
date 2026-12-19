"""Prior-only Ridge statistics on shared nested designs, and a bounded worker policy."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import t4_v3 as v

def weighted(x,y,weights):
    if len(x)!=len(y) or len(weights)!=len(y) or not np.isfinite(y).all() or np.any(weights<=0):
        raise ValueError('Unpaired design')
    y=np.asarray(y,dtype='d').reshape(len(x),-1)
    a=np.empty((len(y),x.shape[1]+1+y.shape[1]),dtype='d')
    a[:,0]=1.
    a[:,1:1+x.shape[1]]=x
    a[:,1+x.shape[1]:]=y
    a*=np.sqrt(weights)[:,None]
    if not np.isfinite(a).all():
        raise ValueError('Training must encode missing predictors')
    return a.T@a

def select(gram,ix,outputs=1):
    cols=np.r_[0,np.asarray(ix,dtype='i4')+1,np.arange(len(gram)-outputs,len(gram))]
    return gram[np.ix_(cols,cols)]

def fit(gram,penalty=1.,outputs=1):
    """Return raw-unit intercept and coefficients. Continuous zero variance maps to a constant."""
    n=gram[0,0]
    if n<=0:
        raise ValueError('Empty fit')
    mu=gram[0,1:]/n
    centered=gram[1:,1:]-np.outer(gram[0,1:],mu)
    var=np.diag(centered)[:-outputs]/n
    flat=var<=1e-10*(1.+mu[:-outputs]**2)
    scale=np.sqrt(np.where(flat,1.,var))
    z=centered[:-outputs,:-outputs]/np.outer(scale,scale)
    z[flat,:]=0
    z[:,flat]=0
    z.flat[::len(z)+1]+=penalty
    rhs=centered[:-outputs,-outputs:]/scale[:,None]
    rhs[flat]=0
    coef=np.linalg.solve(z,rhs)/scale[:,None]
    return np.vstack((mu[-outputs:]-mu[:-outputs]@coef,coef))

def nested(x,y,weight,views,*,reuse=True):
    if reuse:
        g=weighted(x,y,weight)
        return [select(g,i) for i in views]
    return [weighted(np.ascontiguousarray(x[:,i]),y,weight) for i in views]

def capacity(available,peak,*,max_workers=3):
    headroom=max(1024*2**20,v.w.MIN_FREE*2)
    room=min(available-headroom,3*2**30-256*2**20)
    return max(0,min(max_workers,int(room//max(1,peak*1.25))))

def bounded_map(function,items,meter,peak,*,workers=3):
    """Finite dispatch groups. Recheck physical headroom before each dispatch."""
    it=iter(items)
    import itertools
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            snap=meter.snapshot()
            n=capacity(snap['system_available_physical_bytes'],peak,max_workers=workers)
            if not n:
                raise MemoryError('Insufficient spare memory for even one complete worker block')
            batch=list(itertools.islice(it,n))
            if not batch:
                return
            yield from pool.map(function,batch)
