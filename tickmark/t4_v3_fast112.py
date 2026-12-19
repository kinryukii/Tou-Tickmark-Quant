"""Avoid repeated finite-row gathers for already-admissible smooth-model batches."""
from contextlib import contextmanager
import numpy as np
from . import t4_wide_four as four,t4_research_models as model
from .t4_research_ten_hooks import temporary

PHASES=('smooth',)
GOAL='Check the input slices once per direction and stage. Reuse only the same read-only finite feature views and the matching contiguous outcome/asset slices. Delegate filtered, strided, or oversize inputs to the original validator.'

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Expected smooth')
    source=model._batches
    train=four.fit_round
    status=dict(validated=0,views=0,other=0)
    def round_fit(*args,**kwargs):
        seen={}
        def blocks(batches):
            for x,y,assets in batches():
                x,y,assets=np.asarray(x),np.asarray(y),np.asarray(assets)
                n=len(x)
                if (0<n<=model.CHUNK_ROWS and x.shape==(n,len(model.REALTIME_FEATURES))
                        and y.shape==(n,len(model.TARGETS)) and assets.shape==(n,)
                        and np.issubdtype(assets.dtype,np.integer) and x.dtype==np.float32
                        and all(z.flags.c_contiguous and z.flags.aligned for z in (x,y,assets))):
                    key=(x.ctypes.data,n)
                    if key not in seen and np.isfinite(x).all():
                        locked=x.view()
                        locked.flags.writeable=False
                        seen[key]=locked
                        status['validated']+=n
                    if key in seen:
                        status['views']+=n
                        yield seen[key],y,assets
                        continue
                status['other']+=1
                yield from source(lambda:((x,y,assets),))
        with temporary(model,'_batches',blocks):
            return train(*args,**kwargs)
    with temporary(four,'fit_round',round_fit):
        yield status
