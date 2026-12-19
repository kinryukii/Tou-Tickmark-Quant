"""Score the two first-round teacher components once per identical batch."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_wide_four as four
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest')
GOAL='Reuse the same fitted ridge and histogram predictions for the first-round mixture only. Bound memory per forecast. Check full feature and asset bytes, dtype, shape, strides and model object. Never share scores between training stages, sides, cohorts or dates.'
LIMIT=22*1024*1024
PAIR=('r1_ridge','r1_hist_gbdt')
BLEND='r1_fusion'

def key(x,assets):
    if (type(x) is not np.ndarray or type(assets) is not np.ndarray or x.ndim!=2 or not 0<len(x)<=32768
        or x.shape[1]!=14 or x.dtype!=np.float32 or assets.shape!=(len(x),) or assets.dtype.kind not in 'iu'
        or not x.flags.carray or not assets.flags.carray):
        return None
    return (x.shape,x.strides,assets.dtype.str,assets.strides,x.tobytes(),assets.tobytes())

def shadow(models,count):
    original=models.get(BLEND)
    if (type(original) is not tuple or len(original)!=2 or
        any(models.get(name) is not obj or obj is None for name,obj in zip(PAIR,original,strict=True))):
        return models
    left=LIMIT
    store=[]
    class Base:
        def __init__(self,model,idx,read):
            self.model=model
            self.slot=idx
            self.read=read
            self.index=0
        def predict(self,x,assets):
            nonlocal left
            i=self.index
            self.index+=1
            token=key(x,assets)
            if token is None:
                count['other']+=1
                return self.model.predict(x,assets)
            if self.read:
                if i<len(store) and store[i][0]==token and store[i][1+self.slot] is not None:
                    count['reused']+=len(x)
                    return store[i][1+self.slot].copy()
                count['other']+=1
                return self.model.predict(x,assets)
            result=self.model.predict(x,assets)
            if type(result) is not np.ndarray or result.dtype!=np.float64 or result.shape!=(len(x),4):
                return result
            if i==len(store) and self.slot==0:
                request=x.nbytes+assets.nbytes+2*result.nbytes
                if request>left:
                    return result
                left-=request
                store.append([token,None,None])
            if i<len(store) and store[i][0]==token:
                store[i][1+self.slot]=result.copy()
            return result
    out=models.copy()
    for i,name in enumerate(PAIR):
        out[name]=Base(original[i],i,False)
    out[BLEND]=tuple(Base(obj,i,True) for i,obj in enumerate(original))
    return out

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Wrong forecast')
    old=four.forecast
    counts=dict(reused=0,other=0)
    @wraps(old)
    def forecast(rule,a,tape,side,models,keys,earlier):
        if (earlier and not rule['paired'] and not rule['sequence'] and BLEND in keys
            and all(name in keys for name in PAIR)):
            models=shadow(models,counts)
        return old(rule,a,tape,side,models,keys,earlier)
    with temporary(four,'forecast',forecast):
        yield counts
