"""One bounded work area for temporary cubic GAM input blocks in smooth models."""
from contextlib import contextmanager
from functools import wraps
import sys
import weakref
import numpy as np
from . import t4_v3_fast111 as cubic,t4_wide_four as four,storage
from .t4_tech_scores import Proxy
from .t4_research_ten_hooks import temporary

PHASES=('smooth',)
GOAL='Reuse at most 28 MiB for the private dense spline design across training and prediction batches. Leave scaling, all regression arithmetic, saved coefficients and original cubic projection unchanged. A live prior block forces a separate allocation.'
N=32768
D=112

@contextmanager
def enable(k):
    if (k not in PHASES or cubic.np is not np or
        storage.file_hash(cubic.__file__)!='17c5d794bd37b9985c9fced041984527433671660a1c25a897e238765a583b41' or
        storage.file_hash(cubic.tab.__file__)!='0247afd1c718f8392e7037c4a706ba872800fc50cfb92ac9dcfc87a9ca5098bc' or
        storage.file_hash(four.__file__)!='d07dbb4d37ff029c957cbf8c7feb91e5339ba0a69c8a876e50b4054b4f466de8'):
        raise ValueError('Recheck temporary design ownership')
    counts=dict(first=0,reused=0,other=0)
    space=lease=None
    def reserve(shape,*a,**kw):
        nonlocal space,lease
        if (not a and not kw and type(shape) is tuple and len(shape)==2 and shape[1]==D and 0<shape[0]<=N
            and (lease is None or lease() is None)
            and (space is None or sys.getrefcount(space)==2)):
            if space is None:
                space=np.empty((N,D))
                counts['first']+=1
            else:
                counts['reused']+=shape[0]*D
            result=space[:shape[0]]
            lease=weakref.ref(result)
            return result
        counts['other']+=1
        return np.empty(shape,*a,**kw)
    proxy=Proxy(np,empty=reserve)
    def scope(old):
        @wraps(old)
        def run(*args,**kw):
            with temporary(cubic,'np',proxy):
                return old(*args,**kw)
        return run
    R=cubic.tab._Ridge
    with temporary(four,'fit_round',scope(four.fit_round)),temporary(R,'predict',scope(R.predict)):
        yield counts
