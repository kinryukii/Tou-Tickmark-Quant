"""Make a dense feature column contiguous for repeated single-feature scans by ExtraTrees."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_research_fast_fit as fast
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest')
PURPOSE='One column-major buffer for the unchanged finite float32 shard. Preserve row order and all 32 ExtraTrees.'


def columnwise(fit):
    @wraps(fit)
    def train(model,x,y,jobs):
        if x.dtype==np.float32 and x.ndim==2 and len(x)>=2:
            x=np.asfortranarray(x)
        return fit(model,x,y,jobs)
    return train


@contextmanager
def enabled(use):
    if not use:
        yield
        return
    with temporary(fast,'_fit_extra',columnwise(fast._fit_extra)):
        yield
