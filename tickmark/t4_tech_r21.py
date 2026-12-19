"""Fast full-rank inverse and direct transfer of previously computed factors to the exact pruning rule."""
from contextlib import contextmanager
import numpy as np
from . import t4_tech_geometry as geo,t4_timing_models as timing,t4_sector_models as models
from .t4_research_ten_hooks import temporary

PHASES=('backward',)
PURPOSE='Use the all-positive full-rank inverse path only above the original cutoff. Delegate the screen and subset choices to the registered functions, passing their stored eigenpairs directly.'
BASE=geo.inverse


def inverse(eigen,vectors):
    # The Hermitian singular values are positive here, including every selected term.
    # Preserve argsort tie order and the C-order matrix product. Signed/rank-deficient
    # and batched decompositions retain the exact previous path.
    if eigen.ndim!=1 or not (eigen[0]>1.e-10*eigen[-1]):
        return BASE(eigen,vectors)
    order=eigen.argsort()[::-1]
    u=vectors.take(order,axis=1)
    return u @ ((1./eigen[order])[:,None]*u.T)


class Decomposed:
    """A single indexed Gram block whose numpy eigh has already been evaluated."""
    __slots__=('factors',)
    def __init__(self,factors):
        self.factors=factors

    def __getitem__(self,indices):
        return self

    def __array_function__(self,func,types,args,kwargs):
        if func is np.linalg.eigh and not kwargs and len(args)==1 and args[0] is self:
            return self.factors
        return NotImplemented


def prune(state,active,*,geometry=None,screens=None):
    if len(active)>2 and isinstance(geometry,geo.Geometry) and screens is not None:
        key=tuple(active)
        if key not in screens:
            factors=geometry.spectral.pop(key,None)
            if factors is not None:
                if geometry.gram is not state.gram:
                    raise ValueError('Stale matrices')
                screens[key]=timing._pruning_screen(Decomposed(factors),active)
    return geo.PRUNE(state,active,geometry=geometry,screens=screens)


@contextmanager
def enabled(use):
    if not use:
        yield
        return
    if models._MarsGeometry is not geo.Geometry or timing._prune_mars is not geo.prune or geo.inverse is not BASE:
        raise ValueError('The paired geometry step is required')
    with temporary(geo,'inverse',inverse),temporary(timing,'_prune_mars',prune):
        yield
