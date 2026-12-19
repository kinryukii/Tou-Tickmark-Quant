"""T4.1 pre-release design. No signal after open+29, selection flag or fill in the predictor."""
import numpy as np
from . import t4_v3 as v,t4_v3_features as f,t4_v3_state as state,t4_v3_paths as paths,t4_v3_costpaths as cost
K=cost.K
N=len(cost.POLICIES)
SIZE=np.array([v.SHARES.index(int(q)) for q in paths.PARENTS],dtype='i4')
FRAC=paths.PARTS/paths.PARENTS[:,None]
MODE=np.array([next(i%6 for i,e in enumerate(paths.ORDER) if e==k) for k in range(K)])
CONFIG=np.column_stack((np.log1p(paths.PARENTS.astype('d')),np.eye(8)[SIZE,1:],FRAC[:,:2],
            (paths.PARTS>0).sum(axis=1),np.eye(6)[MODE,1:],paths.DYNAMIC.astype(float)))
BASE=1+len(state.DAILY)+(f.M-f.Q)
P=BASE+CONFIG.shape[1]+5
# Split targets by evidence requirement. Execution components may be known with an unavailable close.
EX=(1,2,3,4,5,7,8,9)
END=(6,)
ORDER=(*EX,*END)
HEADS=tuple(cost.METRICS[i] for i in ORDER)
H=len(ORDER)

def components(b):
    shared=np.column_stack((np.ones(len(b.ids)),b.daily[:,state.DAILY],b.minute[:,0,:]))
    term=np.empty((len(b.ids),K,P-BASE),'d')
    term[:,:,:5]=b.info[:,SIZE,0]
    term[:,:,5:]=CONFIG
    if (shared.shape!=(len(b.ids),BASE) or not np.isfinite(shared).all() or not np.isfinite(term).all()):
        raise ValueError('Nonfinite pre-approval design')
    return shared,term
def dense(shared,term):
    return np.column_stack((np.repeat(shared,K,axis=0),term.reshape(-1,P-BASE)))
def moments(shared,term,mask,y,fast=True):
    if (y.shape[:2]!=mask.shape or mask.shape!=term.shape[:2] or mask.dtype!=bool):
        raise ValueError('Unaligned target validity')
    active=y[mask]
    if not np.isfinite(active).all():
        raise ValueError('Unproved target')
    if not fast:
        x=dense(shared,term)[mask.ravel()]
        return x.T@x,x.T@active
    m=mask.sum(axis=1)
    design=term[mask]
    z=shared
    xz=np.einsum('nk,nkp->np',mask,term,optimize=False)
    right=np.where(mask[:,:,None],y,0.).sum(axis=1)
    a=np.empty((P,P))
    a[:BASE,:BASE]=z.T@(z*m[:,None])
    a[:BASE,BASE:]=z.T@xz
    a[BASE:,:BASE]=a[:BASE,BASE:].T
    a[BASE:,BASE:]=design.T@design
    rhs=np.vstack((z.T@right,design.T@active))
    return a,rhs

def blocks(values):
    for select in (EX,END):
        y=values[:,:,select]
        yield np.isfinite(y).all(axis=2),y

def solve(a,b):
    from . import t4_v3_matrix as ridge
    m=b.shape[1]
    g=np.zeros((P+m,P+m))
    g[:P,:P]=a
    g[:P,P:]=b
    g[P:,:P]=b.T
    return ridge.fit(g,1.,m)
