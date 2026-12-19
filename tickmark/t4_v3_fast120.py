"""Reuse exact ticker group indices across consecutive mixed-regression targets."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_research_models as model,storage
from .t4_tech_scores import Proxy
from .t4_research_ten_hooks import temporary

PHASES=('smooth',)
GOAL='Within one mixed-regression fit, retain only the last ticker vector and its ordered unique and inverse map. Within one forecast reuse positions for the same sorted ticker keys and assets. Never cache responses, predictions, coefficients or different masks. Keep NumPy grouping and summation order.'
def nearby(x):
    return (type(x) is np.ndarray and x.ndim==1 and x.dtype.kind in 'iu'
            and 0<len(x)<=32768)
def equal(a,b):
    return a.dtype==b.dtype and np.array_equal(a,b)

@contextmanager
def enable(k):
    if (k not in PHASES or storage.file_hash(model.__file__)!='0247afd1c718f8392e7037c4a706ba872800fc50cfb92ac9dcfc87a9ca5098bc'):
        raise ValueError('Recheck mixed regression index ownership')
    old=model._mixed_fit
    predict=model._Mixed.predict
    counts=dict(fit_rows=0,forecast_rows=0)
    @wraps(old)
    def fit(batches):
        api=model.np
        last=None
        def unique(x,*a,**kw):
            nonlocal last
            if a or kw!={'return_inverse':True} or not nearby(x):
                return api.unique(x,*a,**kw)
            if last is not None and equal(x,last[0]):
                counts['fit_rows']+=len(x)
                return last[1]
            result=api.unique(x,return_inverse=True)
            last=x.copy(),result
            return result
        with temporary(model,'np',Proxy(api,unique=unique)):
            return old(batches)
    @wraps(predict)
    def forecast(self,features,assets):
        if not nearby(assets):
            return predict(self,features,assets)
        api=model.np
        last=None
        def lookup(keys,values,*a,**kw):
            nonlocal last
            if a or kw or values is not assets or not nearby(keys):
                return api.searchsorted(keys,values,*a,**kw)
            if last is not None and equal(keys,last[0]):
                counts['forecast_rows']+=len(assets)
                return last[1]
            result=api.searchsorted(keys,values)
            last=keys.copy(),result
            return result
        with temporary(model,'np',Proxy(api,searchsorted=lookup)):
            return predict(self,features,assets)
    with temporary(model,'_mixed_fit',fit),temporary(model._Mixed,'predict',forecast):
        yield counts
