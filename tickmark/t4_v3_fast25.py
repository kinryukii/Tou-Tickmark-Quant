"""Consume the existing MARS spectrum directly and avoid rescoring a proved winner."""
from contextlib import contextmanager
import numpy as np
from . import (t4_tech_geometry as geo,t4_timing_models as tm,t4_sector_models as sm,
               t4_tech_r27 as blocks,t4_tech_r21 as screen)
from .t4_research_ten_hooks import temporary

PHASES=('backward',)
GOAL='Use the stored eigenpairs once without another array protocol roundtrip, preserve pruning screens and summation order, and return a single surviving subset without computing and discarding its coefficients a second time.'

@contextmanager
def enable(k):
    if k not in PHASES or tm._prune_mars is not screen.prune or sm._MarsGeometry is not geo.Geometry:
        raise ValueError('Expected the checked pruning chain')
    old=tm._prune_mars
    stats=dict(screened=0,unique=0,proved=0,other=0)
    eps=128*np.finfo(float).eps
    def prune(state,active,*,geometry=None,screens=None):
        n=len(active)
        if n==2:
            return [active[0]]
        if screens is None or type(geometry) is not geo.Geometry or state.gram is not geometry.gram:
            stats['other']+=1
            return old(state,active,geometry=geometry,screens=screens)
        key=tuple(active)
        if key not in screens:
            factors=geometry.spectral.pop(key,None)
            if factors is None:
                return old(state,active,geometry=geometry,screens=screens)
            e,u=factors
            stats['screened']+=1
            screens[key]=None if e[0]<=1.e-7*e[-1] else (
                np.asarray(active),e,u,np.square(u)@(1/e),eps*e[-1]/e[0])
        obj=screens[key]
        if obj is not None:
            cols,e,u,diag,scale=obj
            rhs=state.cross[cols,2]
            beta=u@((u.T@rhs)/e)
            inc=(np.square(beta)/diag)[1:]
            limit=inc.min()+scale*(abs(state.square)+np.abs(rhs*beta).sum())
            candidates=np.flatnonzero(inc<=limit)+1
            if len(candidates)==1:
                j=int(candidates[0])
                stats['unique']+=1
                return active[:j]+active[j+1:]
        else:
            candidates=range(1,n)
        orders=[active[:j]+active[j+1:] for j in candidates]
        if n>4:
            blocks.Group(state,geometry,None).prime_subsets(orders)
        else:
            geometry.prime_subsets(orders)
        if len(orders)==1:
            stats['proved']+=1
            return orders[0]
        return min(orders,key=lambda subset:sm._fit_subset(state,subset,geometry=geometry)[0])
    with temporary(tm,'_prune_mars',prune):
        yield stats
