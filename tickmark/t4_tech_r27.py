"""Vectorize the comparisons inside one MARS pruning step. Preserve the first-minimum rule."""
from contextlib import contextmanager
from functools import wraps
from types import ModuleType
import numpy as np
from . import (t4_tech_geometry as geo,t4_tech_r21 as earlier,
               t4_timing_models as timing,t4_sector_models as models)
from .t4_research_ten_hooks import temporary

import ctypes as ct
from pathlib import Path
from functools import lru_cache
from . import t4_wide_accel as accel

SOURCE=Path(__file__).with_suffix('.cpp')
SOURCE_HASH='fa7e15975ab7e4eb2ec6d41bc8b4f6d9075f80030146c232b3b6268d1debffce'
BINARY_HASH='41a0e5bf8eadccc1aee93d97b87495364806d18d19a359190dcd427106c9a38d'
BASIC=geo.inverse


@lru_cache(maxsize=1)
def kernel():
    from numpy._core._multiarray_umath import __cpu_features__
    if not __cpu_features__.get('AVX2') or accel.storage.file_hash(SOURCE)!=SOURCE_HASH:
        raise ValueError('Revalidate the MARS implementation')
    with temporary(accel,'SOURCE',SOURCE):
        folder,key=accel.binary()
    manifest=accel.w.verify(folder,key)
    if manifest.get('source')!=SOURCE_HASH or manifest['files']['wide.dll']!=BINARY_HASH:
        raise ValueError('MARS implementation changed')
    f=ct.CDLL(str(folder/'wide.dll')).t4_factors
    src=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS, ALIGNED')
    ids=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS, ALIGNED')
    dst=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS, ALIGNED, WRITEABLE')
    f.argtypes=[src,src,ids,ct.c_int,ct.c_int,dst,dst]
    f.restype=ct.c_int
    return f


def factors(eigen,vectors):
    if (eigen.ndim not in (1,2) or eigen.dtype!=np.float64 or vectors.dtype!=np.float64 or
        not eigen.flags.c_contiguous or not vectors.flags.c_contiguous or
        not eigen.flags.aligned or not vectors.flags.aligned or
        vectors.shape!=(*eigen.shape,eigen.shape[-1])):
        return BASIC(eigen,vectors)
    n=eigen.shape[-1]
    b=len(eigen) if eigen.ndim==2 else 1
    if not 1<=n<=32 or not 1<=b<=32:
        return BASIC(eigen,vectors)
    order=np.ascontiguousarray(np.abs(eigen).argsort()[...,::-1],dtype=np.int64)
    left=np.empty_like(vectors)
    right=np.empty_like(vectors)
    status=kernel()(eigen,vectors,order,b,n,left,right)
    if status==1:
        return BASIC(eigen,vectors)
    if status:
        raise ValueError('Invalid factor layout')
    return left@right.swapaxes(-1,-2)


PHASES=('backward',)
PURPOSE='Score all uncached, equal-size alternatives in the current pruning call as one block. Same solve, exact dot products, same tie order and no state shared across calls.'
BASE=geo.PRUNE


def indices(*args):
    """The square Gram lookup uses the same one-dimensional intp array twice."""
    if len(args)==2:
        a,b=args
        if a is b and type(a) is np.ndarray and a.ndim==1 and a.dtype==np.intp:
            return a[:,None],a[None,:]
    return np.ix_(*args)


class Group:
    __slots__=('state','geometry','audit')

    def __init__(self,state,geometry,audit):
        self.state=state
        self.geometry=geometry
        self.audit=audit

    def inverse(self,order):
        return self.geometry.inverse(order)

    def prime_subsets(self,orders):
        # This is the local alternatives list constructed by the original pruning
        # function. The training history, active list and shared columns are never mutated.
        state,geometry=self.state,self.geometry
        d=len(orders)
        if d<4:
            return geometry.prime_subsets(orders)
        keys=list(map(tuple,orders))
        if any(key in geometry._inverses for key in keys):
            if self.audit is not None:
                self.audit['cached']+=d
            return geometry.prime_subsets(orders)
        cols=np.asarray(orders,dtype=np.intp)
        blocks=state.gram[cols[:,:,None],cols[:,None,:]]
        eigen,vectors=np.linalg.eigh(blocks)
        inv=factors(eigen,vectors)
        if self.audit is not None and inv.tobytes()!=geo.inverse(eigen,vectors).tobytes():
            raise ValueError('Inverse changed within the original subset order')
        geometry._inverses.update(zip(keys,inv,strict=True))
        if cols.shape[1]>2:
            geometry.spectral.update(zip(keys,zip(eigen,vectors,strict=True),strict=True))
        rhs=state.cross[cols,2]
        coeff=(inv@rhs[:,:,None])[:,:,0]
        # vecdot uses the same real dot as cross @ coefficients. An einsum
        # reduction can produce a different last bit on these short vectors.
        sse=state.square-np.vecdot(rhs,coeff)
        if not np.isfinite(sse).all():
            return
        sse[sse<=0.]=0.
        best=int(sse.argmin())
        if self.audit is not None:
            original=[models._fit_subset(state,order,geometry=geometry) for order in orders]
            values=np.asarray([v for v,_ in original])
            if (sse.tobytes()!=values.tobytes() or best!=min(range(d),key=lambda i:original[i][0])
                or any(m.coefficients.tobytes()!=coeff[i].tobytes() for i,(_,m) in enumerate(original))):
                raise ValueError('Different pruning error, order or coefficients')
            self.audit['groups']+=1
            self.audit['alternatives']+=d
        # The original code performs its scalar fit on the retained candidate.
        # All alternatives have already been evaluated above, in the original order.
        orders[:]=[orders[best]]


@contextmanager
def enabled(use,*,audit=False):
    if not use:
        yield
        return
    if (timing.np is not np or geo.PRUNE is not BASE or timing._prune_mars is not earlier.prune
        or geo.inverse is not earlier.inverse or not hasattr(np,'vecdot')):
        raise ValueError('The confirmed pruning implementation is required')
    stats=dict(groups=0,alternatives=0,cached=0) if audit else None
    @wraps(BASE)
    def grouped(state,active,*,geometry=None,screens=None):
        if len(active)>4 and isinstance(geometry,geo.Geometry) and state.gram is geometry.gram:
            geometry=Group(state,geometry,stats)
        return BASE(state,active,geometry=geometry,screens=screens)
    # Keep this indexing change local to the original timing routines.
    local=ModuleType('numpy')
    local.__dict__.update(vars(timing.np))
    local.ix_=indices
    with temporary(geo,'PRUNE',grouped),temporary(timing,'np',local):
        yield stats

def verify(keys,subject):
    from . import t4_tech_compute as compute,t4_tech_runtime_fold as fold,t4_wide as w,study
    from .resources import JobMeter
    from tempfile import TemporaryDirectory
    from threadpoolctl import threadpool_limits
    meter=JobMeter()
    phase='backward'
    parts=compute.components([18,21,24,27],phase)
    with threadpool_limits(limits=1),compute.source(keys,subject,phase,meter) as (template,engine,meta,outputs):
        spec=compute.design(template,subject,phase,parts,True,keys)
        spec['protocol']=dict(compute.RULE,stage='audit T4 backward pruning candidates and coefficient bytes',
            proof='Recalculate each batched alternative individually. Match every inverse, residual sum of squares, coefficient bit, first winning index, training count and complete output hash.')
        treatment=parts.pop(27)
        with (study.track(w.scope(),'fit',spec) as trial,compute.apply(parts),treatment.enabled(True,audit=True) as stats,
              TemporaryDirectory(dir=w.path('training','progress'),prefix='.t4-pruning-audit-') as where):
            w.emit('prune_audit',attempt=trial.attempt,subject=subject,method=phase)
            result=fold.perform(engine,meta,outputs,trial,where)
            if not stats['alternatives']:
                raise ValueError('No actual pruning work verified')
            trial.result=dict(result,audit=stats)
            w.emit('prune_proof',attempt=trial.attempt,subject=subject,method=phase,values=result['proof']['values'],
                proof=result['proof']['hash'],**stats)


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('keys',nargs=4)
    p.add_argument('subject')
    a=p.parse_args()
    if accel.storage.file_hash(SOURCE)!=SOURCE_HASH:
        raise ValueError('Revalidate source')
    with temporary(accel,'SOURCE',SOURCE):
        accel.compile_if_needed()
    verify(a.keys,a.subject)
