"""Direct cubic basis for the registered GAM, using the public BSpline evaluator."""
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from . import t4_research_models as tab
from .t4_research_ten_hooks import temporary

PHASES=('smooth',)
PURPOSE='Evaluate the first eight B-spline basis columns together in row blocks, avoiding a sparse matrix, a dense copy per feature and horizontal stacking.'


@lru_cache(maxsize=1)
def _basis(knots,degree):
    from scipy.interpolate import BSpline
    lo,hi=knots[0],knots[-1]
    t=np.r_[[lo]*degree,knots,[hi]*degree]
    width=len(t)-degree-1
    return BSpline(t,np.eye(width,width-1),degree,extrapolate=False),width-1


def direct(previous):
    def expand(mapping,features):
        if mapping.kind!='gam' or not len(features) or features.ndim!=2:
            return previous(mapping,features)
        knots=tab.SPLINE_KNOTS
        spline,width=_basis(tuple(knots),tab.SPLINE_DEGREE)
        rows,columns=features.shape
        out=np.empty((rows,columns*width),dtype=np.float64)
        for first in range(0,rows,1024):
            block=features[first:first+1024]
            z=(block-mapping.mean)/mapping.scale
            if not np.isfinite(z).all():
                return previous(mapping,features)
            np.clip(z,knots[0],knots[-1],out=z)
            out[first:first+len(z)]=spline(z).reshape(len(z),-1)
        return out
    return expand


@contextmanager
def enabled(use):
    if not use:
        yield
        return
    with temporary(tab._Features,'__call__',direct(tab._Features.__call__)):
        yield
