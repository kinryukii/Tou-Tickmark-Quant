"""Unweighted numerical bins: sort values directly, reuse exact percentile ranks by length."""
from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import version
import numpy as np
from sklearn.ensemble._hist_gradient_boosting import binning
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest','intraday')
GOAL='Avoid argsort and a second sort on finite, unweighted numeric columns. Reuse NumPy averaged-inverse-CDF rank pairs only, without changing feature support or tree seeds.'

@lru_cache(maxsize=64)
def ranks(n,bins):
    pct=np.linspace(0.,100.,bins+1)[1:-1]
    positions=np.percentile(np.arange(n,dtype='d'),pct,method='averaged_inverted_cdf',overwrite_input=True)
    idx=positions.astype(np.intp)
    return idx,np.flatnonzero(positions!=idx)

def fast_bins(x,m):
    a=np.sort(x)
    switch=np.flatnonzero(a[:-1]!=a[1:])
    if len(switch)==0:
        return np.asarray([])
    if len(switch)<m:
        cuts=.5*(a[switch]+a[switch+1])
    else:
        idx,mean=ranks(len(a),m)
        cuts=a[idx]
        if len(mean):
            lo,hi=cuts[mean],a[idx[mean]+1]
            # NumPy _lerp uses the upper neighbor for interpolation with t >= .5.
            cuts[mean]=hi-(hi-lo)*.5
    if np.any(cuts[1:]==cuts[:-1]):
        cuts=np.unique(cuts)
    return np.clip(cuts,None,binning.ALMOST_INF,out=cuts)

@contextmanager
def enable(k):
    if k not in PHASES or version('scikit-learn')!='1.9.0' or np.__version__!='2.4.4':
        raise ValueError('Different numerical binning implementation')
    original=binning._find_binning_thresholds
    stats=dict(columns=0,rows=0,fallback=0)
    def find(col_data,max_bins,sample_weight=None):
        if (sample_weight is not None or not isinstance(col_data,np.ndarray) or col_data.dtype!=np.float64
            or col_data.ndim!=1 or not 256<=len(col_data)<=65536 or not np.isfinite(col_data).all()):
            stats['fallback']+=1
            return original(col_data,max_bins,sample_weight)
        stats['columns']+=1
        stats['rows']+=len(col_data)
        return fast_bins(col_data,max_bins)
    with temporary(binning,'_find_binning_thresholds',find):
        yield stats
