"""T4.1 development outcomes. Reconstruct signed costs for every unselected and selected candidate."""
import numpy as np
from . import (t4_v3_batch as batch,t4_v3_paths as paths,t4_v3_qty as qty,
               t4_v3_feeds as feeds,t4_v3_state as state,t4_v3_exercise as exercise)

FIXED=('immediate','wait10','capacity')
POLICIES=(*FIXED,*state.ARMS)
METRICS=batch.METRICS
K=len(paths.UNIQUE)
def align(bk,b,oof):
    if oof is None:
        return
    for name in ('row','day','rank','width'):
        if not np.array_equal(bk.meta[name][b.ids],oof[name]):
            raise ValueError('Wrong released-order alignment')
    exercise.check(oof,b.width)

def observed(src,bk,b,oof,*,fast=True):
    """Rows by unique parent plan. Release outcomes are labels only, never features."""
    align(bk,b,oof)
    ref,last=feeds.marks(b.raw,b.width)
    cap=qty.Capacity(src,bk,b)
    def capacity(r):
        ids=cap.index(r.row,r.child)
        return cap.schedule[ids,r.release]
    def wait(r):
        return np.minimum(r.release+10,r.width-1)
    for j,policy in enumerate(POLICIES):
        if j>=len(FIXED) and oof is None:
            break
        shared={}
        for z in range(3):
            lag=paths.coupled(z)
            for side in range(2):
                key=(lag,side if j>=len(FIXED) else -1)
                if fast and key in shared:
                    a=shared[key]
                else:
                    if j<len(FIXED):
                        choose=(None,wait,capacity)[j]
                        a=paths.simulate(b.raw,b.width,lag,choose)
                    else:
                        a=exercise.replay(b.raw,b.width,oof,j-len(FIXED),side,lag)
                    if fast:
                        shared[key]=a
                # Signed fee, slippage and opportunity are recomputed for each cost scenario.
                values=paths.metrics(a,ref,last,side,z)
                yield j,z,side,values
