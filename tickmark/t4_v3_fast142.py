"""Reuse verified historical feature bins inside one pair of stage estimators."""
from contextlib import contextmanager
from functools import wraps
from sklearn.ensemble import HistGradientBoostingRegressor as H
import numpy as np
import sklearn
from . import t4_wide_two as two,t4_tech_bins as bins
from .t4_research_ten_hooks import temporary

PHASES=('intraday','pilot15')
GOAL='Build the first 5 historical histogram columns once inside each pair. Check exact identities including sub-sampling seed before concatenating the remaining 9 columns. No change to training support, fitting order or model settings.'

def reuse(original,counts):
    saved={}
    def build(tree,X,sample_weight,is_training_data):
        if (type(tree) is not H or not is_training_data or sample_weight is not None
            or tree._preprocessor is not None or tree.is_categorical_ is not None
            or tree.early_stopping or type(X) is not np.ndarray or X.ndim!=2
            or X.dtype!=np.float64 or not 128<=len(X)<=650000 or X.shape[1] not in (5,14)):
            counts['other']+=1
            return original(tree,X,sample_weight,is_training_data)
        m=tree._bin_mapper
        if (m.is_categorical is not None or m.known_categories is not None
            or not isinstance(m.random_state,(int,np.integer))):
            counts['other']+=1
            return original(tree,X,sample_weight,is_training_data)
        sig=(m.n_bins,m.subsample,m.random_state,tuple(bins.fingerprint(x) for x in X[:,:5].T))
        if X.shape[1]==5:
            b=original(tree,X,None,True)
            if b.flags.f_contiguous and b.dtype==np.uint8:
                saved.update(sig=sig,mapper=m,columns=b.copy(order='F'))
            return b
        if saved.get('sig')!=sig:
            counts['other']+=1
            return original(tree,X,None,True)
        first=saved['mapper']
        new=original(tree,X[:,5:],None,True)
        if (new.shape!=(len(X),9) or new.dtype!=np.uint8 or
            m.missing_values_bin_idx_!=first.missing_values_bin_idx_):
            raise ValueError('Changed histogram encoding')
        m.is_categorical_=np.concatenate((first.is_categorical_,m.is_categorical_))
        m.n_bins_non_missing_=np.concatenate((first.n_bins_non_missing_,m.n_bins_non_missing_))
        m.bin_thresholds_=[x.copy() for x in first.bin_thresholds_]+list(m.bin_thresholds_)
        if hasattr(m,'n_features_in_'):m.n_features_in_=14
        data=np.empty(X.shape,dtype='u1',order='F')
        data[:,:5]=saved['columns']
        data[:,5:]=new
        saved.clear()
        counts['shared']+=len(X)*5
        return data
    return build

@contextmanager
def enable(k):
    if k not in PHASES or sklearn.__version__!='1.9.0':
        raise ValueError('Recheck numeric mapper')
    counts=dict(shared=0,other=0)
    old=two.intra._estimators
    @wraps(old)
    def pair(data,target,split):
        with temporary(H,'_bin_data',reuse(H._bin_data,counts)):
            return old(data,target,split)
    with temporary(two.intra,'_estimators',pair):
        yield counts
