"""Fused 30-bar normalization. No cross-call cache, no rows outside requested causal windows."""
import ctypes as ct
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import t4_research_sequence as seq,t4_tech_runtime as old,t4_wide_accel as accel
from .t4_research_ten_hooks import temporary

PHASES=('sequence','densesequence','pairedseq','densepairedseq')
PURPOSE='Compute log-volume once per requested bar, normalize each distinct price window once, write outputs in the original order without a temporary 3D double matrix.'
SOURCE=Path(__file__).with_suffix('.cpp')
SOURCE_HASH='8c6de4002eddda0813bb3e43f3ba48897670335b443c129e1e96e63ce3325e3e'
BINARY_HASH='f2d544b9253e1785f581d15d9f8b7b3b36d17823f876be64775f41cad8380384'


@lru_cache(maxsize=1)
def kernel():
    from numpy._core._multiarray_umath import __cpu_features__
    if not __cpu_features__.get('AVX2') or accel.storage.file_hash(SOURCE)!=SOURCE_HASH:
        raise ValueError('Revalidate the AVX2 window implementation')
    with temporary(accel,'SOURCE',SOURCE):
        folder,key=accel.binary()
    receipt=accel.w.verify(folder,key)
    if receipt.get('source')!=SOURCE_HASH or receipt['files']['wide.dll']!=BINARY_HASH:
        raise ValueError('Window implementation changed')
    dll=ct.CDLL(str(folder/'wide.dll'))
    arg=lambda dtype,n:np.ctypeslib.ndpointer(dtype,ndim=n,flags='C_CONTIGUOUS, ALIGNED')
    i=arg(np.int64,1)
    out=np.ctypeslib.ndpointer(np.float32,ndim=3,flags='C_CONTIGUOUS, ALIGNED, WRITEABLE')
    func=dll.t4_windows
    func.argtypes=[arg(np.float64,2),ct.c_int64,i,i,arg(np.float64,1),ct.c_int,i,ct.c_int,ct.c_int,out]
    func.restype=ct.c_int
    return func


def union(starts):
    gap=np.diff(starts)
    offsets=np.empty(len(starts),np.int64)
    offsets[0]=0
    np.cumsum(np.minimum(gap,30),out=offsets[1:])
    n=int(offsets[-1])+30
    if not np.any(gap>30):
        return offsets,slice(int(starts[0]),int(starts[0])+n)
    # Between two disjoint windows jump directly to the next requested bar.
    rows=np.ones(n,dtype=np.int64)
    rows[0]=starts[0]
    rows[offsets[1:]]+=np.maximum(0,gap-30)
    np.cumsum(rows,out=rows)
    return offsets,rows


def expand(raw,anchors):
    raw=np.asarray(raw)
    anchors=np.asarray(anchors,dtype=np.int64)
    if (raw.dtype!=np.float64 or raw.ndim!=2 or raw.shape[1]!=5 or
        not raw.flags.c_contiguous or not raw.flags.aligned or anchors.ndim!=1
        or not 64<=len(anchors)<=8192 or anchors.min()<0 or anchors.max()>len(raw)-30):
        return old.expand(raw,anchors)
    starts,inverse=np.unique(anchors,return_inverse=True)
    offsets,rows=union(starts)
    volume=np.log1p(raw[rows,4])
    volume/=10.
    result=np.empty((len(anchors),30,5),np.float32)
    status=kernel()(raw,len(raw),starts,offsets,volume,len(volume),inverse,len(starts),len(anchors),result)
    if status==1:
        return old.expand(raw,anchors)
    if status:
        raise ValueError('Bad window bounds, code '+str(status))
    return result


@contextmanager
def enabled(use):
    if not use:
        yield
        return
    if seq.expand_sequence is not old.expand or seq.WINDOW!=30 or len(seq.CHANNELS)!=5:
        raise ValueError('Recheck the base sequence profile')
    with temporary(seq,'expand_sequence',expand):
        yield


if __name__=='__main__':
    if accel.storage.file_hash(SOURCE)!=SOURCE_HASH:
        raise ValueError('Revalidate source')
    with temporary(accel,'SOURCE',SOURCE):
        accel.compile_if_needed()
    kernel()
