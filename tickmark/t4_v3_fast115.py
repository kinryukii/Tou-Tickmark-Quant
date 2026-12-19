"""Keep one identical centered and scaled matrix for adjacent ridge targets."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_research_models as model,storage
from .t4_research_ten_hooks import temporary

PHASES=('smooth','denseforest','forest')
GOAL='Share a single centered and scaled design across consecutive byte-identical pairs of ridge center and scale. Preserve head order, the original independent GEMV and intercept, and each model mapping. Discard all arrays before the next prediction.'
SOURCE='0247afd1c718f8392e7037c4a706ba872800fc50cfb92ac9dcfc87a9ca5098bc'

@contextmanager
def enable(k):
    if k not in PHASES or storage.file_hash(model.__file__)!=SOURCE:
        raise ValueError('Unexpected ridge code')
    old=model._Ridge.predict
    counts=dict(predictions=0,skipped_cells=0,fallback=0)
    @wraps(old)
    def predict(self,features):
        if (type(self.mapping) is not model._Features or self.mapping.kind not in ('ridge','gam','str','str_ablation')
            or type(features) is not np.ndarray or features.ndim!=2 or features.dtype not in (np.float32,np.float64)
            or not 1<=len(features)<=32768 or len(self.heads)!=4 or
            not all(type(x) is np.ndarray and x.dtype==np.float64 and x.ndim==1 and x.flags.c_contiguous and x.flags.aligned
                    and 1<=len(x)<=512 for m,s,_,v in self.heads for x in (m,s,v))):
            counts['fallback']+=1
            return old(self,features)
        data=self.mapping(features)
        key=None
        values=[]
        normalized=None
        for m,s,base,v in self.heads:
            new=(m.tobytes(),s.tobytes())
            if new!=key:
                normalized=None
                normalized=data-m
                np.divide(normalized,s,out=normalized)
                key=new
            else:
                counts['skipped_cells']+=data.size
            values.append(base+normalized@v)
        counts['predictions']+=1
        return np.column_stack(values)
    with temporary(model._Ridge,'predict',predict):
        yield counts
