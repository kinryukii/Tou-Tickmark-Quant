"""Avoid a second weighted Gram product for matching cost and fill row weights."""
from contextlib import contextmanager
import numpy as np
from . import t4_sector_models as pair
from .t4_research_ten_hooks import temporary

PHASES=('paired',)
PURPOSE='Use one weighted Gram for a block only if all cost and fill weights match bitwise. Preserve distinct path statistics, clipping and both independent fits.'


def stats(batches,basis):
    width=basis.linear_width+(basis.linear_width-1)*len(pair.KNOTS)*2
    out=[pair._Stats(np.zeros((width,width)),np.zeros((width,3))) for _ in pair.HEADS]
    for x,y,weights,_ in pair._batches(batches):
        design=basis.full(basis.standardized(x))
        delta=pair.advantages(y)
        same=weights.shape[1]==2 and np.array_equal(weights[:,0].view(np.uint64),weights[:,1].view(np.uint64))
        for head,state in enumerate(out):
            w=weights[:,head]
            if head==0 or not same:
                gram=design.T @ (design*w[:,None])
            state.gram+=gram
            paths=np.column_stack((y[:,head],y[:,head+2],delta[:,head]))
            paths=np.where(w[:,None]>0,paths,0.)
            state.cross+=design.T @ (paths*w[:,None])
            state.square+=w @ np.square(paths[:,2])
        del gram,design
    missing=[name for name,item in zip(pair.HEADS,out) if item.gram[0,0]==0]
    if missing:
        raise pair.MissingTargets(missing)
    return out


@contextmanager
def enabled(use):
    if not use:
        yield
        return
    with temporary(pair,'_stats',stats):
        yield
