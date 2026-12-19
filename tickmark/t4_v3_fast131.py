"""Score every paired deletion with the existing exact batched subset solver."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import (t4_sector_models as models,t4_tech_geometry as geo,
               t4_v3_fast85 as subset,storage)
from .t4_research_ten_hooks import temporary

GOAL='Retain every deletion, no screening. Solve the ordered alternatives with the checked signed inverse and score them together. Keep the first minimum and reuse its inverse in the next step. Cache only within one paired head.'
PHASES=('paired',)
SOURCES=((subset,'dc90baecd9b1b29da499094795cfc6e3a228ad44040a4aa4c43cfb71c7cfafb5'),
         (subset.pruning,'6d20ddfccbf6e0fec5f0d481e905ff71fa08278e684f37f09a2c2e572c036a8e'),
         (geo,'6a0316b0bed93fd11f65ed494045027a46b5901770b0a1a1fe301b3997100320'),
         (models,'fbcfb09749f5744540defefd1bf8900839be3b3ca8851bc9505c40b01c10f920'))
def binary(compile=False):
    if any(storage.file_hash(m.__file__)!=key for m,key in SOURCES):
        raise ValueError('Review changed subset implementation')
    return subset.binary(compile)

@contextmanager
def enable(k):
    if k not in PHASES or np.__version__!='2.4.4':
        raise ValueError('Unexpected model implementation')
    binary()
    initial=models._mars
    counts=dict(candidates=0,selected=0,other=0)
    @wraps(initial)
    def mars(state,first_hinge,*,prune=None,geometry=None,max_pairs=models.MAX_PAIRS):
        if (prune is not None or geometry is not None or state.gram.dtype!=np.float64 or
            state.cross.dtype!=np.float64 or not 1<=max_pairs<=8):
            counts['other']+=1
            return initial(state,first_hinge,prune=prune,geometry=geometry,max_pairs=max_pairs)
        local=geo.Geometry(state.gram)
        block=subset.pruning.Group(state,local,None)
        def choose(active_state,active):
            if active_state is not state:
                raise ValueError('Changed moment state')
            orders=[active[:j]+active[j+1:] for j in range(1,len(active))]
            if len(orders)>1:
                counts['candidates']+=len(orders)
                block.prime_subsets(orders)
                if len(orders)==1:
                    counts['selected']+=1
            if len(orders)==1:
                return orders[0]
            return min(orders,key=lambda ids:models._fit_subset(state,ids,geometry=local)[0])
        return initial(state,first_hinge,prune=choose,geometry=local,max_pairs=max_pairs)
    with subset.enable('backward'),temporary(models,'_mars',mars):
        yield counts
