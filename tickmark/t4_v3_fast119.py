"""Use the owned projection itself for the last distinct set of smooth regressions."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import storage,t4_v3_fast115 as scaled
from .t4_research_ten_hooks import temporary

model=scaled.model
PHASES=('smooth',)
GOAL='Group four independent forecasts by byte-identical center and scale, including nonadjacent heads. Subtract and divide on the owned design for the final group only. Keep each original full-size GEMV, intercept and output position. Do not touch user inputs, model weights or fitting.'
@contextmanager
def enable(k):
    if (k not in PHASES or storage.file_hash(scaled.__file__)!='f69f5facd953500eb09652d58cc0e8e5b7c2f8c9a7f5925fb331c56aac1e2844'
        or storage.file_hash(model.__file__)!=scaled.SOURCE):
        raise ValueError('Recheck regression forecast')
    before=model._Ridge.predict
    counts=dict(blocks=0,cells=0,nonadjacent=0,other=0)
    @wraps(before)
    def predict(self,features):
        if (type(features) is np.ndarray and features.ndim==2 and features.shape[1]==14
            and 256<=len(features)<=32768 and features.dtype==np.float32
            and features.flags.c_contiguous and type(self.mapping) is model._Features
            and self.mapping.kind in ('ridge','gam','str','str_ablation') and len(self.heads)==4
            and all(type(z) is np.ndarray and z.ndim==1 and z.dtype==np.float64 and z.flags.c_contiguous
                    and 1<=len(z)<=112 for m,s,_,v in self.heads for z in (m,s,v))):
            data=self.mapping(features)
            if (type(data) is np.ndarray and data.shape[0]==len(features) and data.ndim==2
                and data.dtype==np.float64 and data.flags.carray and data.flags.owndata
                and not np.shares_memory(data,features)
                and all(m.shape==s.shape==v.shape==(data.shape[1],) for m,s,_,v in self.heads)):
                groups={}
                for i,(m,s,_,_) in enumerate(self.heads):
                    groups.setdefault((m.tobytes(),s.tobytes()),[]).append(i)
                result=[None]*4
                for j,indices in enumerate(groups.values(),1):
                    m,s,_,_=self.heads[indices[0]]
                    if j==len(groups):
                        a=np.subtract(data,m,out=data)
                    else:
                        a=data-m
                    np.divide(a,s,out=a)
                    for i in indices:
                        _,_,intercept,v=self.heads[i]
                        result[i]=intercept+a@v
                    del a
                    counts['nonadjacent']+=int(indices[-1]-indices[0]+1!=len(indices))
                counts['blocks']+=1
                counts['cells']+=data.size
                return np.column_stack(result)
            del data
        counts['other']+=1
        return before(self,features)
    with temporary(model._Ridge,'predict',predict):
        yield counts
