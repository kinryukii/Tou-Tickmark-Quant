"""Carry a left child's exact moments from the just-confirmed winning partition."""
from contextlib import contextmanager
from functools import lru_cache
from time import perf_counter,process_time
import numpy as np
from . import t4_v3_fast30 as base,t4_v3_fast7 as helper,t4_wide_accel as accel,t4_wide as w
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest')
GOAL='Combine the winning left branch sum and second moment and pass them into its child. Retain the original reverse-right parent criterion when required. The complete child still sees every original sample in the same order.'
ORIGINAL=base.compose

def compose():
    s=ORIGINAL().decode()
    def edit(old,new):
        nonlocal s
        if s.count(old)!=1:
            raise ValueError('Changed parent traversal')
        s=s.replace(old,new)
    edit('int node(int *s, int n, int level, int known, double impurity) {',
         'int node(int *s, int n, int level, int known, double impurity, bool ready=false, double sum=0., double squares=0.) {')
    edit('''        double sum=0., squares=0.;
        for (int i=0; i<n; ++i) {''','''        if (!ready) for (int i=0; i<n; ++i) {''')
    edit('''        const double left=left_sum(s,k,n,sum);
        double xx=0.;
        for (int i=0;i<k;++i) xx+=sq(y[s[i]]);''','''        double direct=0.,xx=0.;
        for (int i=0;i<k;++i) {
            const double a=y[s[i]];
            direct+=a;
            xx+=sq(a);
        }
        const double left=k<=n-k ? direct : left_sum(s,k,n,sum);''')
    edit('out.left=node(s,k,level+1,known+found,loss_l);',
         'out.left=node(s,k,level+1,known+found,loss_l,true,direct,xx);')
    return s.encode()

def binary(compile=False):
    with temporary(base,'compose',compose):
        return base.binary(compile)

@lru_cache(maxsize=1)
def library():
    with temporary(helper,'binary',binary):
        return base.parent.parent.loader()

@contextmanager
def enable(k,audit=False):
    with temporary(helper,'library',library),helper.enable(k,audit) as stats:
        yield stats

def check():
    from sklearn.tree import _tree
    binary(True)
    rng=np.random.default_rng(1512)
    before,after=base.library(),library()
    if before._handle==after._handle:
        raise ValueError('No candidate library')
    ntrees=0
    times=[0.,0.]
    cpu=[0.,0.]
    for n in (3,31,32,63,97,383,384,4095,4096,18111,65536):
        x=rng.normal(size=(14,n)).astype('f')
        x[0]=rng.integers(0,2,n)
        x[1]=x[0]+1.
        x[2,::2]=0.
        x[5]=np.arange(n)%355
        x[9]=0.
        for j in range(4):
            if j==3:
                x[6,n//2]+=1.
            y=(rng.normal(size=n)+x[0] if j<2 else rng.integers(0,2,size=n).astype('d') if j==2 else np.ones(n))
            for seed in (0,1,912,44977,1741,987,519,77126,94441971,581,58,593):
                def run(lib,i):
                    nodes=np.zeros(127,dtype=_tree.NODE_DTYPE)
                    val=np.zeros(127)
                    depth=np.zeros(1,'i')
                    p,t=process_time(),perf_counter()
                    count=lib.t4_build(x.ravel(),y,n,14,seed,nodes,val,depth)
                    times[i]+=perf_counter()-t
                    cpu[i]+=process_time()-p
                    if not 1<=count<=127:
                        raise ValueError('Invalid tree')
                    return nodes[:count].tobytes(),val[:count].tobytes(),int(depth[0])
                first=run(before,0)
                if first!=run(after,1):
                    raise ValueError('Not identical')
                ntrees+=1
    w.emit('tree_totals',trees=ntrees,elapsed=times,cpu=cpu)
if __name__=='__main__':
    check()
