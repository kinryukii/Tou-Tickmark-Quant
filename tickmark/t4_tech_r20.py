"""A checked finite, dense, single-output split kernel inside the original sklearn forest fit."""
from contextlib import contextmanager
import ctypes as ct
from functools import wraps
from importlib.metadata import version
from pathlib import Path
import numpy as np
from . import t4_wide_accel as accel,t4_research_fast_fit as fast,t4_research_models as reference
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest')
PURPOSE='Scan finite contiguous feature columns with AVX2 and preserve exact two-ended split permutations, split thresholds and order of all target sums.'
SOURCE=Path(__file__).with_suffix('.cpp')
SOURCE_HASH='10190d00959a6bfe3f53082c40d5e172c344fb3df406532928cf50f5013810c6'
BINARY_HASH='6ab4f395e0aebdc6e2b8eda16aef4a052f2677cb5602c9a1f66c906b679e5be1'
FIELDS=('left_child','right_child','feature','threshold','impurity','n_node_samples','weighted_n_node_samples','missing_go_to_left')


def load():
    from sklearn.tree import _tree
    from numpy._core._multiarray_umath import __cpu_features__
    if not __cpu_features__.get('AVX2') or not __cpu_features__.get('POPCNT') or version('scikit-learn')!='1.9.0':
        raise RuntimeError('Only the checked CPU and library are supported')
    if accel.storage.file_hash(SOURCE)!=SOURCE_HASH:
        raise ValueError('Unrecognized native source')
    expected=np.dtype(dict(names=FIELDS,formats=['<i8','<i8','<i8','<f8','<f8','<i8','<f8','u1'],
                       offsets=list(range(0,64,8)),itemsize=64))
    if _tree.NODE_DTYPE!=expected:
        raise RuntimeError('Unrecognized tree node layout')
    with temporary(accel,'SOURCE',SOURCE):
        folder,key=accel.binary()
    manifest=accel.w.verify(folder,key)
    if manifest['files']['wide.dll']!=BINARY_HASH or manifest['source']!=SOURCE_HASH:
        raise ValueError('Uncertified binary')
    lib=ct.CDLL(str(folder/'wide.dll'))
    inp=lambda dtype:np.ctypeslib.ndpointer(dtype,ndim=1,flags='C_CONTIGUOUS, ALIGNED')
    out=lambda dtype,n:np.ctypeslib.ndpointer(dtype,ndim=1,shape=(n,),flags='C_CONTIGUOUS, ALIGNED, WRITEABLE')
    lib.t4_build.argtypes=[inp('f'),inp('d'),ct.c_int,ct.c_int,ct.c_uint32,out(expected,127),out('d',127),out('i',1)]
    lib.t4_build.restype=ct.c_int
    lib.t4_partition.argtypes=[inp('i'),inp('f'),ct.c_int,ct.c_double]
    lib.t4_partition.restype=ct.c_int
    return lib


def match(original,native):
    for k in ('max_depth','node_count'):
        if original[k]!=native[k]:
            raise ValueError('Tree '+k+' changed')
    for key in FIELDS:
        if original['nodes'][key].tobytes()!=native['nodes'][key].tobytes():
            raise ValueError('Tree field mismatch: '+key)
    if original['values'].tobytes()!=native['values'].tobytes():
        raise ValueError('Different tree values')


def factory(standard,lib,stats,audit):
    from sklearn.tree import _tree,_splitter,_criterion
    class Builder:
        def __init__(self,split,minimum,leaf,weight,depth,change):
            self.arguments=split,minimum,leaf,weight,depth,change

        def build(self,tree,x,y,weight,missing):
            split,*limits=self.arguments
            n,d=x.shape
            params=split.__reduce__()[1] if type(split) is _splitter.RandomSplitter else None
            if not (params and len(params)==6 and type(params[0]) is _criterion.MSE
                    and params[1:4]==(d,16,0.) and params[5] is None and limits==[32,16,0.,6,0.]
                    and weight is None and missing is None and x.dtype==np.float32 and x.flags.f_contiguous
                    and y.shape==(n,1) and y.dtype==np.float64 and 1<=n<=65536 and 1<=d<=64):
                stats['fallback']+=1
                return standard(*self.arguments).build(tree,x,y,weight,missing)
            random=params[4]
            saved=random.get_state() if audit else None
            seed=int(random.randint(0,2147483647))
            nodes=np.zeros(127,dtype=_tree.NODE_DTYPE)
            values=np.empty(127,np.float64)
            depth=np.zeros(1,np.int32)
            used=lib.t4_build(x.ravel(order='F'),y.ravel(),n,d,seed,nodes,values,depth)
            if not 1<=used<=127 or not 0<=depth[0]<=6:
                raise ValueError('Invalid native tree')
            state=dict(max_depth=int(depth[0]),node_count=used,nodes=nodes[:used],values=values[:used,None,None])
            if audit:
                random.set_state(saved)
                standard(*self.arguments).build(tree,x,y,weight,missing)
                match(tree.__getstate__(),state)
            tree.__setstate__(state)
            stats['trees']+=1
            stats['nodes']+=used
    return Builder


@contextmanager
def enabled(use,*,audit=False):
    if not use:
        yield
        return
    from sklearn.tree import _classes
    from sklearn.ensemble import ExtraTreesRegressor
    lib=load()
    stats=dict(trees=0,nodes=0,fallback=0)
    base=fast._fit_extra
    standard=ExtraTreesRegressor(**reference.EXTRA_TREES).get_params()
    build=factory(_classes.DepthFirstTreeBuilder,lib,stats,audit)
    @wraps(base)
    def fit(model,x,y,jobs):
        if (type(model) is not ExtraTreesRegressor or model.get_params()!=standard or jobs!=1
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
            stats['fallback']+=1
            return base(model,x,y,jobs)
        with temporary(_classes,'DepthFirstTreeBuilder',build):
            return base(model,x,y,jobs)
    with temporary(fast,'_fit_extra',fit):
        yield stats
