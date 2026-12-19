"""Share standardized values across fitted arms one block at a time, within a side."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_wide_classic as group,storage
from .t4_research_ten_hooks import temporary

PHASES=('paired',)
GOAL='Score the five fitted arms on one immutable input block before leaving that block. Memoize the common basis and repeated raw terms only inside it. Keep at most 20 MiB of final predictions within a single side. The original predict, schedule, choices and training logic are used without arithmetic changes.'
LIMIT=20*1024*1024

@contextmanager
def scope(models,counts):
    model=group.pair
    fixed=group.b.fixed
    ref=model._Prediction.predict
    standard=model._Basis.standardized
    evaluate=model._Terms.evaluate
    root=None
    arms=()
    pending={}
    used=0
    @wraps(fixed)
    def start(a,width,side):
        nonlocal root,arms,used
        pending.clear()
        root=None
        arms=()
        used=0
        data=fixed(a,width,side)
        if (type(data) is np.ndarray and data.ndim==3 and data.shape[2]==26
            and data.dtype==np.float32 and data.flags.c_contiguous and side in (0,1)):
            fits=tuple(models[side].get(name) for name in group.PAIRED)
            if (all(type(m) is model._Prediction and type(m.basis) is model._Basis
                    and all(type(t) is model._Terms for t in m.terms)
                    and m.basis is fits[0].basis for m in fits) and len({id(m) for m in fits})==len(fits)):
                arms=fits
                root=data.view()
                root.flags.writeable=False
                return root
        return data

    def predict(self,x,sectors):
        nonlocal used
        if not (root is not None and any(self is m for m in arms)
            and type(x) is np.ndarray and x.ndim==2 and x.shape[1]==26 and x.dtype==root.dtype
            and x.flags.c_contiguous and not x.flags.writeable and 0<len(x)<=32*root.shape[1]
            and np.shares_memory(root,x) and type(sectors) is np.ndarray
            and sectors.shape==(len(x),) and sectors.dtype==np.int8
            and 0<=sectors[0]<=len(model.ETFS) and np.all(sectors==sectors[0])):
            return ref(self,x,sectors)
        key=x.ctypes.data,len(x),int(sectors[0])
        if self is not arms[0]:
            hit=pending.pop((id(self),key),None)
            if hit is not None:
                used-=hit.nbytes
                counts['rows']+=len(x)
                return hit
            return ref(self,x,sectors)
        if used+(len(arms)-1)*len(x)*16>LIMIT or any((id(m),key) in pending for m in arms[1:]):
            return ref(self,x,sectors)
        # Every arm runs the same finite mask on the exact same input. Standardized
        # values and terms are read-only in the pinned implementation.
        z=None
        terms={}
        def once(b,a):
            nonlocal z
            if b is not self.basis:
                return standard(b,a)
            if z is None:
                z=standard(b,a)
            return z
        def value(t,b,a):
            if b is not self.basis or z is None or a is not z:
                return evaluate(t,b,a)
            if id(t) not in terms:
                terms[id(t)]=evaluate(t,b,a)
            return terms[id(t)]
        with temporary(model._Basis,'standardized',once),temporary(model._Terms,'evaluate',value):
            first=ref(self,x,sectors)
            for m in arms[1:]:
                pred=ref(m,x,sectors)
                pending[id(m),key]=pred
                used+=pred.nbytes
        return first
    with temporary(group.b,'fixed',start),temporary(model._Prediction,'predict',predict):
        yield

@contextmanager
def enable(k):
    if (k not in PHASES or storage.file_hash(group.__file__)!='94eb4103c82fff8fb19b1e49de1a37f14d185106934ece4ee09dd85e770ad9cc'
        or storage.file_hash(group.pair.__file__)!='fbcfb09749f5744540defefd1bf8900839be3b3ca8851bc9505c40b01c10f920'):
        raise ValueError('Check immutable input, estimator, or prediction order')
    counts=dict(rows=0)
    old=group.paired_predict
    @wraps(old)
    def run(engine,models,out):
        with scope(models,counts):
            return old(engine,models,out)
    with temporary(group,'paired_predict',run):
        yield counts
