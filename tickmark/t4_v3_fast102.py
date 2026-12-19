"""Reuse only the loaded BLAS inventory on the frozen R2 CPU prediction path."""
from contextlib import contextmanager
from functools import wraps
import sys
from threadpoolctl import ThreadpoolController
from . import t4_candidate_sequence as seq,t4_wide_candidates as family
from .t4_research_ten_hooks import temporary

PHASES=('candidates',)
GOAL='Avoid rediscovering every Windows DLL for each 8192-row forecast chunk. Use an inventory local to one CPU prediction, refresh after module loads, preserve each BLAS set and restore.'

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Expected the R2 candidate suite')
    original=family.predict
    base=seq.threadpool_limits
    counts=dict(scans=0,reused=0)
    @wraps(original)
    def predict(*args,**kwargs):
        old=-1
        pool=None
        def limits(*,limits,user_api):
            nonlocal pool,old
            if user_api!='blas' or limits!=seq._TCN['cpu_threads']:
                return base(limits=limits,user_api=user_api)
            if pool is None or old!=len(sys.modules):
                pool=ThreadpoolController()
                old=len(sys.modules)
                counts['scans']+=1
            else:
                counts['reused']+=1
            return pool.limit(limits=limits,user_api=user_api)
        with temporary(seq,'threadpool_limits',limits):
            return original(*args,**kwargs)
    with temporary(family,'predict',predict):
        yield counts
