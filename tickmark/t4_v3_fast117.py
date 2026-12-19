"""Skip two boolean gathers and a scatter for forecast blocks that are already finite."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import storage,t4_research_models as tab
from .t4_research_ten_hooks import temporary

PHASES=('smooth',)
GOAL='For fully finite 14-column predictions, keep contiguous feature and asset views and clip the returned four-head matrix directly. Leave missing data, tail estimators, training and teacher policies on the registered path.'

@contextmanager
def enable(k):
    if (k not in PHASES or storage.file_hash(tab.__file__)!='0247afd1c718f8392e7037c4a706ba872800fc50cfb92ac9dcfc87a9ca5098bc'
        or len(tab.TARGETS)!=4 or len(tab.REALTIME_FEATURES)!=14):
        raise ValueError('Unexpected feature layout')
    counts=dict(rows=0,other=0)
    original=tab.TabularModel.predict
    @wraps(original)
    def predict(self,x,assets):
        if (self.tail is None and type(self.mean) in (tab._Ridge,tab._Mixed) and type(x) is np.ndarray and
            x.ndim==2 and 128<=len(x)<=32768 and x.shape[1]==14 and x.dtype==np.float32
            and x.flags.c_contiguous and x.flags.aligned and type(assets) is np.ndarray
            and assets.shape==(len(x),) and assets.dtype.kind in 'iu' and assets.flags.c_contiguous
            and np.isfinite(x).all()):
            y=self.mean.predict(x,assets) if type(self.mean) is tab._Mixed else self.mean.predict(x)
            if (type(y) is np.ndarray and y.shape==(len(x),4) and y.dtype==np.float64
                and y.flags.carray and y.flags.owndata and not np.shares_memory(x,y)):
                counts['rows']+=len(x)
                # The original implementation clips these columns independently.
                for col in (1,3):
                    np.clip(y[:,col],0.,1.,out=y[:,col])
                return y
        counts['other']+=1
        return original(self,x,assets)
    with temporary(tab.TabularModel,'predict',predict):
        yield counts
