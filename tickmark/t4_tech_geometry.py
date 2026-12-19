"""Refine small symmetric Gram solves within the same T4 spline fit. No model or tolerance changes."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_timing_models as tm,t4_sector_models as sm
from .t4_research_ten_hooks import temporary
from .t4_tech_scores import Proxy

PHASES=('backward',)
PURPOSE='Reuse the same symmetric eigensystem for fitting and pruning. Keep all response heads and the original cutoff.'
BASE=sm._MarsGeometry
PRUNE=tm._prune_mars


def inverse(eigen,vectors):
    # Reproduce the signed Hermitian SVD and the exact layout used by np.linalg.pinv.
    # Keep the original ordering even for ties and tiny negative eigenvalues.
    absolute=np.abs(eigen)
    order=np.argsort(absolute)[...,::-1]
    if eigen.ndim==1:
        signs=np.sign(eigen)[order]
        values=absolute[order]
        u=vectors.take(order,axis=1)
    else:
        row=np.arange(len(order))[:,None]
        signs=np.sign(eigen)[row,order]
        values=absolute[row,order]
        u=np.take_along_axis(vectors,order[:,None,:],axis=-1)
    keep=values>1.e-10*values[...,:1]
    np.divide(1,values,where=keep,out=values)
    values[~keep]=0
    return (u*signs[...,None,:]) @ (values[...,None]*u.swapaxes(-1,-2))


class Geometry(BASE):
    def __init__(self,gram):
        super().__init__(gram)
        object.__setattr__(self,'spectral',{})

    def inverse(self,order):
        key=tuple(order)
        result=self._inverses.get(key)
        if result is None:
            cols=np.asarray(order,dtype=np.intp)
            eigen,vectors=np.linalg.eigh(self.gram[cols[:,None],cols])
            result=self._inverses[key]=inverse(eigen,vectors)
            if len(key)>2:
                self.spectral[key]=(eigen,vectors)
        return result

    def prime_subsets(self,orders):
        missing=[k for order in orders if (k:=tuple(order)) not in self._inverses]
        if len(missing)<2:
            return
        cols=np.asarray(missing,dtype=np.intp)
        blocks=self.gram[cols[:,:,None],cols[:,None,:]]
        eigen,vectors=np.linalg.eigh(blocks)
        inverses=inverse(eigen,vectors)
        self._inverses.update(zip(missing,inverses,strict=True))
        if cols.shape[1]>2:
            self.spectral.update(zip(missing,zip(eigen,vectors,strict=True),strict=True))


@wraps(PRUNE)
def prune(state,active,*,geometry=None,screens=None):
    if len(active)>2 and isinstance(geometry,Geometry) and screens is not None:
        key=tuple(active)
        if key not in screens and key in geometry.spectral:
            if geometry.gram is not state.gram:
                raise ValueError('Stale matrices')
            factors=geometry.spectral.pop(key)
            # The canonical screening routine still controls thresholds, singular cases and ties.
            # Substitute only its single eigh call for these ordered columns of this exact Gram.
            with temporary(tm,'np',Proxy(np,linalg=Proxy(np.linalg,eigh=lambda block:factors))):
                screens[key]=tm._pruning_screen(state.gram,active)
    return PRUNE(state,active,geometry=geometry,screens=screens)


@contextmanager
def enabled(use):
    if not use:
        yield
        return
    if sm._MarsGeometry is not BASE or tm._prune_mars is not PRUNE:
        raise ValueError('Unexpected geometry binding')
    with temporary(sm,'_MarsGeometry',Geometry),temporary(tm,'_prune_mars',prune):
        yield
