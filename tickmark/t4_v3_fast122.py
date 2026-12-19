"""Direct contiguous Gram views for window arms with a verified leading layout."""
from contextlib import contextmanager
import numpy as np
from . import t4_windowed_models as win
from .t4_tech_scores import Proxy
from .t4_research_ten_hooks import temporary

PHASES=('window',)
GOAL='Use leading Gram views instead of materializing square index grids for contiguous registered layouts. Leave the shortened noncontiguous basis and all per-order masks on the frozen path.'

@contextmanager
def enable(k):
    if k not in PHASES or win.np is not np:
        raise ValueError('Unexpected window backend')
    layouts={id(t):(t,(slice(None,len(t)),)*2) for _,t in win._LAYOUTS if
             t.ndim==1 and t.dtype==np.intp and np.array_equal(t,np.arange(len(t)))}
    count=dict(views=0,cells=0,other=0)
    def indices(*axes):
        if len(axes)==2 and axes[0] is axes[1]:
            z=layouts.get(id(axes[0]))
            if z is not None and z[0] is axes[0]:
                count['views']+=1
                count['cells']+=len(axes[0])**2
                return z[1]
        count['other']+=1
        return np.ix_(*axes)
    with temporary(win,'np',Proxy(np,ix_=indices)):
        yield count
