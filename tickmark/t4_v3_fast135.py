"""Share raw MARS terms across predictions on one immutable, side-specific input."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_wide_classic as group,storage
from .t4_research_ten_hooks import temporary

PHASES=('paired',)
GOAL='Within one prediction call and one side, reuse exact raw MARS vectors for identical fitted terms applied to the very same read-only input slice. Leave row masks, scaling, training, sector effects, clipping, scheduling and actions in the original estimators. Bound vectors at 12 MiB.'
LIMIT=12*1024*1024

@contextmanager
def scope(models,counts):
    old=group.b.fixed
    model=group.pair
    base=model._Prediction.predict
    value=model._Terms.evaluate
    x=None
    pos=None
    used=0
    cache={}
    eligible={}
    for side in models:
        for arm in ('mars','mars_sector_bias','mars_sector'):
            fit=side.get(arm)
            if type(fit) is model._Prediction and type(fit.basis) is model._Basis and not fit.paths:
                eligible[id(fit)]=fit
    def fixed(*a,**kw):
        nonlocal x,used
        cache.clear()
        x=None
        used=0
        data=old(*a,**kw)
        if (type(data) is np.ndarray and data.ndim==3 and data.shape[2]==26
            and data.dtype==np.float32 and data.flags.c_contiguous):
            x=data.view()
            x.flags.writeable=False
            return x
        return data
    def predict(self,features,sectors):
        nonlocal pos
        last=pos
        pos=None
        if (x is not None and eligible.get(id(self)) is self and type(features) is np.ndarray
            and features.ndim==2 and features.shape[1]==26 and features.flags.c_contiguous
            and features.dtype==x.dtype and not features.flags.writeable and np.shares_memory(x,features)):
            pos=(features.ctypes.data,len(features))
        try:
            return base(self,features,sectors)
        finally:
            pos=last
    def evaluate(self,basis,z):
        nonlocal used
        if pos is None:
            return value(self,basis,z)
        key=(id(self),id(basis),pos)
        if key in cache:
            counts['rows']+=len(z)
            return cache[key]
        result=value(self,basis,z)
        if (type(result) is np.ndarray and result.shape==(len(z),) and result.dtype==np.float64
            and result.flags.owndata and used+result.nbytes<=LIMIT):
            cache[key]=result
            used+=result.nbytes
        return result
    with temporary(group.b,'fixed',fixed),temporary(model._Prediction,'predict',predict),temporary(model._Terms,'evaluate',evaluate):
        yield

@contextmanager
def enable(k):
    if (k not in PHASES or storage.file_hash(group.__file__)!='94eb4103c82fff8fb19b1e49de1a37f14d185106934ece4ee09dd85e770ad9cc'
        or storage.file_hash(group.pair.__file__)!='fbcfb09749f5744540defefd1bf8900839be3b3ca8851bc9505c40b01c10f920'):
        raise ValueError('Check fixed input and raw MARS term ownership')
    counts=dict(rows=0)
    old=group.paired_predict
    @wraps(old)
    def run(engine,models,out):
        with scope(models,counts):
            return old(engine,models,out)
    with temporary(group,'paired_predict',run):
        yield counts
