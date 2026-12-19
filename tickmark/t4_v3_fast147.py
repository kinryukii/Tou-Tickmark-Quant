"""Bind the checked child kernel only after the histogram root is installed."""
from contextlib import ExitStack,contextmanager
from functools import wraps
from . import storage,t4_v3_fast145 as child,t4_wide_two as two
from .t4_research_ten_hooks import temporary

PHASES=('intraday','pilot15')
GOAL='Bind the exact child histogram at first estimator use. Avoid dependency on JSON key order, avoid double wrapping on a live update, and count actual children. Preserve all histograms and predictions.'

def binary(compile=False):
    if (storage.file_hash(child.__file__)!='89aa7af795db016ae8878013ae89e142e6fdbbafa5747efba11f065e79eb1397' or
        storage.file_hash(two.__file__)!='521c8701875a12276a278e83caf63c143e204e64af799f7c5746bd0d07aeff23'):
        raise ValueError('Check child binding and estimator scope')
    return child.binary(compile)

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Unknown two-stage family')
    binary()
    old=two.intra._estimators
    counts={'children':0,'cells':0}
    bound=None
    with ExitStack() as stack:
        @wraps(old)
        def pair(*args,**kw):
            nonlocal bound
            if bound is None:
                op=child.root.grower.HistogramBuilder.compute_histograms_brute
                if getattr(op,'__module__',None)==child.root.__name__ and not hasattr(op,'__wrapped__'):
                    bound=stack.enter_context(child.enable('intraday'))
            try:
                return old(*args,**kw)
            finally:
                if bound is not None:
                    counts.update(bound)
        stack.enter_context(temporary(two.intra,'_estimators',pair))
        yield counts
