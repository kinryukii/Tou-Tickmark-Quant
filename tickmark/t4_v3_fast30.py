"""Store root candidate row order only. No target, impurity, split selection or child is shared."""
from contextlib import contextmanager
from functools import lru_cache
from time import perf_counter,process_time
import numpy as np
from . import t4_v3_fast26 as parent,t4_v3_fast7 as helper,t4_wide_accel as accel,t4_wide as w
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest')
GOAL='Reuse only seed-specific root partitions for byte-identical X. Keep original left and reverse-right summations per response, RNG state, feature permutation, children and winning tie order. Limit saved indices to 16 MiB.'
DEFS=r"""
struct PartitionLog {
    struct Point {int col,k,offset;double split;};
    uint32_t seed,after;
    int last,found,total,final,columns[16],constants[16];
    Point tests[16];
};
struct RootHistory {
    static constexpr int budget=8*1024*1024;
    int used=0,items=0;
    uint64_t hits=0;
    std::vector<uint16_t> slots;
    PartitionLog records[32];
    void reset(){used=items=0;}
    PartitionLog* find(uint32_t seed) {
        for(int j=0;j<items;++j)if(records[j].seed==seed)return records+j;
        return nullptr;
    }
    PartitionLog* start(uint32_t seed,int n,int d) {
        if(items>=32 || used+n+d*(n/2)>budget)return nullptr;
        if(slots.empty())slots.resize(budget);
        PartitionLog& r=records[items];
        r.seed=seed;r.total=0;
        return &r;
    }
    void keep(PartitionLog* r,int col,int k,double cut,const int* s,int n){
        r->tests[r->total++]={col,k,used,cut};
        uint16_t* dst=slots.data()+used;
        int m=std::min(k,n-k);
        if(k<=n-k){
            for(int i=0;i<m;++i)dst[i]=uint16_t(s[i]);
        }else{
            for(int i=0;i<m;++i)dst[i]=uint16_t(s[n-1-i]);
        }
        used+=m;
    }
    void save(PartitionLog* r,int* s,int n,int d,int* features,int* fixed,int last,int found,uint32_t after){
        std::copy_n(features,d,r->columns);
        std::copy_n(fixed,d,r->constants);
        r->last=last;r->found=found;r->after=after;r->final=used;
        for(int i=0;i<n;++i)slots[used+i]=uint16_t(s[i]);
        used+=n;++items;
    }
    void restore(PartitionLog* r,int* s,int n,int d,int* features,int* fixed,int& last,int& found,
               uint32_t& rng,const double* y,double sum,Cut& best){
        ++hits;
        for(int i=0;i<r->total;++i){
            const auto& p=r->tests[i];
            const uint16_t* v=slots.data()+p.offset;
            const int k=p.k;
            double left;
            if(k<=n-k){
                left=0.;
                for(int j=0;j<k;++j)left+=y[v[j]];
            }else{
                left=sum;
                for(int j=0;j<n-k;++j)left-=y[v[j]];
            }
            const double merit=sq(left)/k+sq(sum-left)/(n-k);
            if(merit>best.merit)best={p.col,k,p.split,merit};
        }
        std::copy_n(r->columns,d,features);
        std::copy_n(r->constants,d,fixed);
        last=r->last;found=r->found;rng=r->after;
        for(int j=0;j<n;++j)s[j]=int(slots[r->final+j]);
    }
};
thread_local RootHistory history;
"""

def compose():
    s=parent.compose().decode()
    def edit(old,new):
        nonlocal s
        if s.count(old)!=1:
            raise ValueError('Unexpected tree layout '+old)
        s=s.replace(old,new)
    edit('struct Root {',DEFS+'\nstruct Root {')
    edit('        copy.assign(x,x+size);','        history.reset();\n        copy.assign(x,x+size);')
    edit('        Cut best;','''        Cut best;
        const bool eligible=(!level && n==rows && !known && n>=4096 && cols<=16);
        auto *reuse=eligible?history.find(rng):nullptr;
        if(reuse){
            history.restore(reuse,s,n,cols,features,fixed,last,found,rng,y,sum,best);
        }else{
        auto *save=eligible?history.start(rng,n,cols):nullptr;''')
    edit('            const double left=left_sum(s,k,n,sum);',
         '''            if(save)history.keep(save,col,k,cut,s,n);
            const double left=left_sum(s,k,n,sum);''')
    edit('        if (best.col<0) return self;','''        if(save)history.save(save,s,n,cols,features,fixed,last,found,rng);
        }
        if (best.col<0) return self;''')
    return (s+'\nextern "C" __declspec(dllexport) unsigned long long t4_root_hits(){return history.hits;}\n').encode()

def binary(compile=False):
    with temporary(helper,'OPTIONS',accel.OPTIONS),temporary(helper,'compose',compose):
        return parent.parent.builder(compile)

@lru_cache(maxsize=1)
def library():
    with temporary(helper,'binary',binary):
        return parent.parent.loader()

@contextmanager
def enable(k,audit=False):
    with temporary(helper,'library',library),helper.enable(k,audit) as stats:
        yield stats

def check():
    from sklearn.tree import _tree
    import ctypes as ct
    binary(True)
    base=parent.library()
    fast=library()
    fast.t4_root_hits.restype=ct.c_uint64
    rng=np.random.default_rng(223)
    samples=[]
    for n in (73,4095,4096,9471,32768,65536):
        x=rng.normal(size=(14,n)).astype('f')
        x[0]=rng.integers(0,2,n)
        x[1]=9.
        x[2]=np.arange(n)%355
        x[4,::3]=-0.
        x[4,1::3]=0.
        for step in range(5):
            if step==4:
                x=x.copy()
                x[3,n//2]+=1.
            y=rng.normal(size=n)+x[7] if step!=2 else rng.integers(0,2,n).astype('d')
            samples.append((x.ravel(),y,n))
    def evaluate(lib):
        out=[]
        p,t=process_time(),perf_counter()
        for x,y,n in samples:
            for seed in (0,1741,7,123,8125,534137,716,9111,43024,45451,12845,14123,819,512,728,43,39,34,533,21,412385,14,155,9876,829,82,31,955,343,84938,18,25):
                nodes=np.zeros(127,dtype=_tree.NODE_DTYPE)
                v=np.zeros(127)
                depth=np.zeros(1,'i')
                count=lib.t4_build(x,y,n,14,seed,nodes,v,depth)
                if not 1<=count<=127:
                    raise ValueError('Incorrect tree count')
                out.append((nodes[:count].tobytes(),v[:count].tobytes(),int(depth[0])))
        return out,process_time()-p,perf_counter()-t
    ref=None
    for lib in (base,fast,fast,base):
        before=fast.t4_root_hits()
        items,cpu,seconds=evaluate(lib)
        if ref is None:
            ref=items
        hits=int(fast.t4_root_hits()-before)
        if items!=ref or (lib is fast and not hits):
            raise ValueError('Root split state mismatch or missing exercise')
        w.emit('root_test',accelerated=lib is fast,trees=len(items),hits=hits,cpu=cpu,elapsed=seconds)

if __name__=='__main__':
    check()
