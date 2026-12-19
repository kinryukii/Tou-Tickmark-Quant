"""Normalize owned smooth designs in place on a shared four-output scaler."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_v3_fast115 as scaled,storage
from .t4_research_ten_hooks import temporary

PHASES=('smooth',)
GOAL='Center and scale a new prediction matrix in place only when all four smooth targets have byte-identical centers and scales. Never modify the input features, training design, model parameters or target order.'
model=scaled.model

@contextmanager
def enable(k):
    if (k not in PHASES or storage.file_hash(scaled.__file__)!='f69f5facd953500eb09652d58cc0e8e5b7c2f8c9a7f5925fb331c56aac1e2844'
        or storage.file_hash(model.__file__)!=scaled.SOURCE):
        raise ValueError('Recheck prediction scalers')
    before=model._Ridge.predict
    counts=dict(blocks=0,cells=0,other=0)
    @wraps(before)
    def shared(self,features):
        if (type(features) is np.ndarray and features.ndim==2 and 128<=len(features)<=32768
            and features.dtype==np.float32 and type(self.mapping) is model._Features
            and self.mapping.kind in ('ridge','str','str_ablation','gam') and len(self.heads)==4
            and all(type(x) is np.ndarray and x.ndim==1 and 0<len(x)<=512 and x.dtype==np.float64
                    for m,s,_,v in self.heads for x in (m,s,v))):
            m,s,_,_=self.heads[0]
            center,scale=m.tobytes(),s.tobytes()
            if all(a.tobytes()==center and b.tobytes()==scale for a,b,_,_ in self.heads[1:]):
                data=self.mapping(features)
                if (type(data) is np.ndarray and data.dtype==np.float64 and data.shape==(len(features),len(m))
                    and s.shape==m.shape and data.flags.carray and data.flags.owndata
                    and not np.shares_memory(data,features)):
                    np.subtract(data,m,out=data)
                    np.divide(data,s,out=data)
                    counts['blocks']+=1
                    counts['cells']+=data.size
                    return np.column_stack([intercept+data@v for _,_,intercept,v in self.heads])
                del data
        counts['other']+=1
        return before(self,features)
    with temporary(model._Ridge,'predict',shared):
        yield counts
