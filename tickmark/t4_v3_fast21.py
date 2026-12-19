"""Batch weighted numeric histogram percentiles; retain sklearn tie and rounding rules."""
from contextlib import contextmanager
from importlib.metadata import version
import numpy as np
from sklearn.ensemble._hist_gradient_boosting import binning
from .t4_research_ten_hooks import temporary

PHASES=('conditional','context','intraday','denseforest','forest','candidates','window')
GOAL='Sort each numeric column and accumulate weights once for all percentiles. Preserve both quicksort orders, epsilon ties, clipping and unique thresholds exactly.'

def compute(x,w,max_bins):
    # The first sort is the threshold finder. The second is the weighted percentile
    # implementation, which may permute tied observations, including distinct weights.
    idx=np.argsort(x)
    ordered=x[idx]
    uniq=np.unique(ordered)
    if len(uniq)<2:
        return np.array([])
    if len(uniq)<=max_bins:
        cuts=np.lib.stride_tricks.sliding_window_view(uniq,2).mean(axis=1)
    else:
        order=ordered.reshape(-1,1).argsort(axis=0,stable=False).ravel()
        cdf=np.cumsum(w[idx][order],dtype=np.float64)
        ticks=np.linspace(0.,100.,max_bins+1)[1:-1]/100.*cdf[-1]
        zero=ticks==0
        ticks[zero]=np.nextafter(ticks[zero],ticks[zero]+1.)
        pos=np.minimum(np.searchsorted(cdf,ticks),len(order)-1)
        following=np.minimum(pos+1,len(order)-1)
        below=ordered[order[pos]]
        cuts=np.where(cdf[pos]-ticks>np.finfo('d').eps,below,
                      (below+ordered[order[following]])/2.)
    values=np.unique(cuts)
    if len(values)!=len(cuts):
        cuts=values
    return np.clip(cuts,None,binning.ALMOST_INF,out=cuts)

@contextmanager
def enable(k,active=None):
    if k not in PHASES or version('scikit-learn')!='1.9.0' or np.__version__!='2.4.4':
        raise ValueError('Different percentile implementation')
    original=binning._find_binning_thresholds
    counter=dict(columns=0,rows=0,fallback=0)
    def find(col_data,max_bins,sample_weight=None):
        if (sample_weight is None or not isinstance(col_data,np.ndarray) or col_data.dtype!=np.float64
           or col_data.ndim!=1 or not isinstance(sample_weight,np.ndarray) or sample_weight.dtype!=np.float64
           or sample_weight.shape!=col_data.shape or (active is not None and not active())):
            counter['fallback']+=1
            return original(col_data,max_bins,sample_weight)
        ok=~np.isnan(col_data)&(sample_weight!=0)
        x,w=col_data[ok],sample_weight[ok]
        if not len(x) or not np.isfinite(x).all() or not np.isfinite(w).all() or (w<0).any():
            counter['fallback']+=1
            return original(col_data,max_bins,sample_weight)
        counter['columns']+=1
        counter['rows']+=len(x)
        return compute(x,w,max_bins)
    with temporary(binning,'_find_binning_thresholds',find):
        yield counter
