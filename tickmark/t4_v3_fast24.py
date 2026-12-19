"""A finite weighted depth-five builder for the two V3 residual day forests."""
from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import version
from time import perf_counter,process_time
import ctypes as ct
import numpy as np
from . import (t4_v3_fast23 as parent,t4_v3_fast7 as helper,t4_tech_r20 as tree,t4_wide_accel as accel,
               t4_v3_learning as learn,t4_wide as w)
from .t4_research_ten_hooks import temporary

GOAL='Preserve the sklearn 1.9 finite weighted random split traversal and sample sums, depth five, all 96 columns, all observations and both independent direction weights.'
def compose():
    s=parent.compose().decode()
    def edit(a,b,n=1):
        nonlocal s
        if s.count(a)!=n:
            raise ValueError('Unrecognized traversal '+a)
        s=s.replace(a,b)
    edit('int features[64]{}, fixed[64]{};', 'int features[96]{}, fixed[96]{}; const double *weights=nullptr; double global=0.;')
    begin=s.index('    double left_sum(')
    end=s.index('    int node(',begin)
    s=s[:begin]+'''    double left_sum(const int *s,int k,int n,double total,double &lw) const {
        if (k<=n-k) {
            double left=0.; lw=0.;
            for (int j=0;j<k;++j) {
                int i=s[j];
                left+=weights[i]*y[i];
                lw+=weights[i];
            }
            return left;
        }
        for (int j=n;j>k;) {
            int i=s[--j];
            total-=weights[i]*y[i];
            lw-=weights[i];
        }
        return total;
    }

'''+s[end:]
    edit('double sum=0., squares=0.;','double sum=0., squares=0., mass=0.;')
    edit('''            sum+=z;
            squares+=z*z;''','''            const double wt=weights[s[i]];
            const double temp=wt*z;
            sum+=temp;
            squares+=temp*z;
            mass+=wt;''')
    edit('double mean=sum/n;', 'double mean=sum/mass; if(!level) global=mass;')
    edit('impurity=squares/n-', 'impurity=squares/mass-')
    edit('impurity,n,double(n),0,{}', 'impurity,n,mass,0,{}')
    edit('if (level==6 || n<32', 'if (level==5 || n<2')
    edit('if (k<16 || n-k<16) continue;', 'if (k<1 || n-k<1) continue;')
    edit('const double left=left_sum(s,k,n,sum);','double lw=mass; const double left=left_sum(s,k,n,sum,lw); const double rw=mass-lw;',2)
    edit('sq(left)/k + sq(sum-left)/(n-k)','sq(left)/lw + sq(sum-left)/rw')
    edit('xx+=sq(y[s[i]])','xx+=weights[s[i]]*y[s[i]]*y[s[i]]')
    edit('xx/k-mean_square(left/k)','xx/lw-mean_square(left/lw)')
    edit('(squares-xx)/(n-k)-mean_square((sum-left)/(n-k))','(squares-xx)/rw-mean_square((sum-left)/rw)')
    edit('(double(n)/rows)*(impurity-(double(n-k)/n*loss_r)-(double(k)/n*loss_l))','(mass/global)*(impurity-(rw/mass*loss_r)-(lw/mass*loss_l))')
    edit('int t4_build(const float *x, const double *y, int n, int d, uint32_t seed,','int t4_weighted(const float *x, const double *y, const double *weights, int n, int d, uint32_t seed,')
    edit('d<=0 || d>64','d!=96 || !weights')
    edit('b.ids.resize(n);','b.weights=weights; b.ids.resize(n);')
    return s.encode()

def binary(compile=False):
    with temporary(helper,'OPTIONS',accel.OPTIONS),temporary(helper,'compose',compose):
        return parent.builder(compile)

@lru_cache(maxsize=1)
def library():
    native=tree.load()
    lib=ct.CDLL(str(binary()[0]))
    types=native.t4_build.argtypes
    lib.t4_weighted.argtypes=[types[0],types[1],*types[1:]]
    lib.t4_weighted.restype=ct.c_int
    return lib

@contextmanager
def enable(*,audit=False):
    from sklearn.tree import _classes,_tree,_splitter,_criterion
    if version('scikit-learn')!='1.9.0':
        raise ValueError('Unexpected tree format')
    standard=_classes.DepthFirstTreeBuilder
    lib=library()
    counter=dict(trees=0,fallback=0,nodes=0,rows=0)
    class Weighted:
        def __init__(self,*args):
            self.args=args
        def build(self,target,x,y,weight,missing):
            split,*limits=self.args
            params=split.__reduce__()[1] if type(split) is _splitter.RandomSplitter else None
            n,d=x.shape
            valid=(params and len(params)==6 and type(params[0]) is _criterion.MSE and
                   params[1:4]==(96,1,0.) and params[5] is None and limits==[2,1,0.,5,0.] and
                   missing is None and 0<n<=65536 and d==96 and x.dtype==np.float32 and x.flags.f_contiguous and
                   y.shape==(n,1) and y.dtype==np.float64 and weight is not None and
                   weight.shape==(n,) and weight.dtype==np.float64 and weight.min()>0 and np.isfinite(weight).all())
            if not valid:
                counter['fallback']+=1
                return standard(*self.args).build(target,x,y,weight,missing)
            rng=params[4]
            saved=rng.get_state() if audit else None
            seed=int(rng.randint(0,2147483647))
            nodes=np.zeros(127,dtype=_tree.NODE_DTYPE)
            values=np.zeros(127,'d')
            depth=np.zeros(1,'i')
            size=lib.t4_weighted(x.ravel(order='F'),y.ravel(),weight.ravel(),n,d,seed,nodes,values,depth)
            if not 1<=size<=63 or depth[0]>5:
                raise ValueError('Invalid weighted tree')
            state=dict(max_depth=int(depth[0]),node_count=size,nodes=nodes[:size],values=values[:size,None,None])
            if audit:
                rng.set_state(saved)
                standard(*self.args).build(target,x,y,weight,missing)
                tree.match(target.__getstate__(),state)
            target.__setstate__(state)
            counter['trees']+=1
            counter['nodes']+=size
            counter['rows']+=n
    base=learn.nonlinear
    def fit(z,y,wt):
        if not np.isfinite(z).all() or not np.isfinite(y).all():
            raise ValueError('Unencoded weighted day data')
        return base(np.asfortranarray(z),y,wt)
    with temporary(_classes,'DepthFirstTreeBuilder',Weighted),temporary(learn,'nonlinear',fit):
        yield counter

def check():
    rng=np.random.default_rng(1741)
    from sklearn.ensemble import ExtraTreesRegressor
    with enable(audit=True) as counts:
        for n in (2,7,61,257,2048,6250,20111):
            x=np.asfortranarray(rng.normal(size=(n,96)),dtype='f')
            x[:,0:8]=3.
            x[:,50:]=np.round(x[:,50:])
            x[:,82:]=x[:,82:]>0
            y=rng.normal(size=n)
            wt=rng.choice([1.,7.,13.,13.-1e-14,13.+1e-14],n)
            if n%2==0:
                wt*=rng.uniform(.69,1.,n)
            ExtraTreesRegressor(n_estimators=3,max_depth=5,random_state=1741,n_jobs=1).fit(x,y,sample_weight=wt)
    if counts['fallback'] or counts['trees']!=21:
        raise ValueError(str(counts))
    w.emit('weighted_tree_parity',**counts)

if __name__=='__main__':
    binary(True)
    check()
