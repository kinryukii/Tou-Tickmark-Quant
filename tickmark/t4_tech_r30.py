"""Share standardized forecast features without changing any matrix-vector products."""
from contextlib import contextmanager
import numpy as np
from . import t4_research_models as tab
from .t4_research_ten_hooks import temporary

PHASES=('smooth',)
PURPOSE='Normalize one forecast block in a reusable buffer per distinct fitted scaler. Keep one original matrix-vector product per target and preserve the ordering of the four outputs.'


def forecast(model,features):
    mapped=model.mapping(features)
    work=np.empty_like(mapped,dtype=np.float64,order='K')
    groups={}
    for j,(mean,scale,intercept,coefficients) in enumerate(model.heads):
        # Signed zeros, low bits, differing eligibility and scale are all significant.
        index=(mean.dtype.str,scale.dtype.str,mean.tobytes(),scale.tobytes())
        groups.setdefault(index,[]).append(j)
    result=[None]*len(model.heads)
    for ids in groups.values():
        mean,scale,_,_=model.heads[ids[0]]
        np.subtract(mapped,mean,out=work)
        np.divide(work,scale,out=work)
        for j in ids:
            _,_,intercept,coefficients=model.heads[j]
            result[j]=intercept+work @ coefficients
    return np.column_stack(result)


@contextmanager
def enabled(use):
    if not use:
        yield
        return
    with temporary(tab._Ridge,'predict',forecast):
        yield
