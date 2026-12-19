"""T4 V3. Reuse the numerical projection across LightGBM-style squared, blend and tail heads."""
from contextlib import contextmanager
from collections import OrderedDict
from copy import deepcopy
from importlib.metadata import version
import numpy as np
from . import t4_wide_accel as accel,t4_wide_four as four
from .t4_research_ten_hooks import temporary

GOAL='Same 14 numeric columns and identical source rows across forest and tail losses. Reuse only exact bin identities inside one direction, stage and training origin. Cap bin storage at 12 MiB.'
PHASES=('denseforest','forest')
def cache_bins(native,memo,stats):
    def mapped(self,X,sample_weight,is_training_data):
        if (not is_training_data or sample_weight is not None or self._preprocessor is not None or
            self.is_categorical_ is not None or X.ndim!=2 or X.shape[1]!=14 or X.shape[0]>65536 or self.early_stopping):
            return native(self,X,sample_weight,is_training_data)
        mapper=self._bin_mapper
        key=(accel.fingerprint(X),mapper.random_state,mapper.subsample,mapper.n_bins,mapper.is_categorical is None)
        if key in memo:
            saved,binned=memo[key]
            stats['hits']+=1
            memo.move_to_end(key)
            self._bin_mapper=deepcopy(saved)
            return binned.copy(order='F')
        data=native(self,X,sample_weight,is_training_data)
        stats['misses']+=1
        memo[key]=(deepcopy(self._bin_mapper),data.copy(order='F'))
        while sum(m.nbytes for _,m in memo.values())>12*1024**2 or len(memo)>18:
            memo.popitem(last=False)
        return data
    return mapped

@contextmanager
def enable(k):
    if k not in PHASES or version('scikit-learn')!='1.9.0':
        raise ValueError('Incompatible histogram implementation')
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    stats=dict(hits=0,misses=0)
    old=four.fit_round
    def train(*args,**kwargs):
        with temporary(H,'_bin_data',cache_bins(H._bin_data,OrderedDict(),stats)):
            return old(*args,**kwargs)
    with temporary(four,'fit_round',train):
        yield stats
