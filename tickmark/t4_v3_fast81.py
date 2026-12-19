"""A zero moment vector cannot acquire a positive MARS gain. Constant fits only need an intercept."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_timing_models as timing,t4_sector_models as models
from .t4_research_ten_hooks import temporary

GOAL='Skip the greedy reflected hinge search only for a proved zero response, including zero fill differences. Evaluate fitted constant heads directly, using the identical 1-column BLAS product.'
PHASES=('backward',)

@contextmanager
def enable(phase):
    if phase not in PHASES:
        raise ValueError('Unexpected model')
    original=models._mars
    prev=timing._Head.predict
    counts=dict(intercept=0,constant=0,rows=0)
    @wraps(original)
    def mars(state,first_hinge,*,prune=None,geometry=None,max_pairs=models.MAX_PAIRS):
        if (geometry is not None and state.gram is geometry.gram and state.square==0.
            and not np.any(state.cross[:,2])):
            counts['intercept']+=1
            return models._fit_subset(state,[0],geometry=geometry)[1]
        return original(state,first_hinge,prune=prune,geometry=geometry,max_pairs=max_pairs)
    @wraps(prev)
    def predict(head,x):
        if (len(head.term.columns)==1 and head.term.columns[0]==0 and head.term.coefficients.shape==(1,)
            and head.term.coefficients.dtype==np.float64):
            counts['constant']+=1
            counts['rows']+=len(x)
            return np.ones((len(x),1))@head.term.coefficients
        return prev(head,x)
    with temporary(models,'_mars',mars),temporary(timing._Head,'predict',predict):
        yield counts
