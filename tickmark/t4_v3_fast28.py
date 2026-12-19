"""Share identical numeric feature bins across intraday views, never responses or fitted trees."""
from contextlib import contextmanager
from importlib.metadata import version
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as Hist
from sklearn.ensemble._hist_gradient_boosting import binning
from . import t4_v3_fast22 as parent,t4_tech_bins as bins,t4_intraday as intra
from .t4_research_ten_hooks import temporary

PHASES=('intraday','pilot15')
GOAL='Within one engine, reuse unweighted thresholds and mapped vectors for identical training columns (including shape, ordering, mapper seed and sample parameters). Preserve all Ridge and boosting fits, labels and teachers. No forecast matrix cache. Use certified numeric ranks on the larger intraday subsample as well.'
@contextmanager
def enable(k):
    if k not in PHASES or version('scikit-learn')!='1.9.0' or np.__version__!='2.4.4':
        raise ValueError('Unknown histogram version')
    original=Hist._bin_data
    find=binning._find_binning_thresholds
    count=dict(shared=0,binned=0,sorted=0,fallback=0)
    memo={}
    group=None
    def sorted_bins(col_data,max_bins,sample_weight=None):
        if (sample_weight is None and isinstance(col_data,np.ndarray) and col_data.dtype==np.float64
                and col_data.ndim==1 and 256<=len(col_data)<=250000 and np.isfinite(col_data).all()):
            count['sorted']+=1
            return parent.fast_bins(col_data,max_bins)
        return find(col_data,max_bins,sample_weight)
    def share(self,X,sample_weight,is_training_data):
        nonlocal group
        m=self._bin_mapper
        n,d=X.shape
        if (sample_weight is not None or not is_training_data or type(self) is not Hist or self.early_stopping
            or d not in (5,14) or n*d>10000000 or m.is_categorical is not None or
            m.known_categories is not None or not isinstance(m.random_state,(int,np.integer))
            or self._preprocessor is not None or self.is_categorical_ is not None):
            count['fallback']+=1
            return original(self,X,sample_weight,is_training_data)
        key=(n,m.random_state,m.n_bins,m.subsample)
        if group!=key or len(memo)>32:
            memo.clear()
            group=key
        keys=[bins.fingerprint(col) for col in X.T]
        missing=[i for i,x in enumerate(keys) if x not in memo]
        count['shared']+=d-len(missing)
        if missing:
            subset=X if len(missing)==d else X[:,missing]
            values=original(self,subset,None,True)
            count['binned']+=len(missing)
            for j,i in enumerate(missing):
                memo[keys[i]]=(values[:,j].copy(),m.bin_thresholds_[j].copy(),m.n_bins_non_missing_[j],
                        m.missing_values_bin_idx_,hasattr(m,'n_features_in_'))
            if len(missing)==d:
                return values
        columns=[memo[x] for x in keys]
        m.is_categorical_=np.zeros(d,dtype='u1')
        m.bin_thresholds_=[v[1].copy() for v in columns]
        m.n_bins_non_missing_=np.array([v[2] for v in columns])
        m.missing_values_bin_idx_=columns[0][3]
        if columns[0][4]:m.n_features_in_=d
        out=np.empty((n,d),dtype='u1',order='F')
        for j,c in enumerate(columns):out[:,j]=c[0]
        return out
    with temporary(Hist,'_bin_data',share),temporary(binning,'_find_binning_thresholds',sorted_bins):
        yield count

def test():
    rng=np.random.default_rng(1741)
    for n in (119,3200,201700):
        x=rng.normal(size=(n,14)).astype('f')
        x[:,0]=1
        x[:,1]=np.round(x[:,1])
        x[:,4]=x[:,3]
        y=rng.normal(size=n)
        z=x.copy()
        z[:,5::3]*=-1
        cases=(x[:,:5],x,z[:,:5],z)
        cfg=dict(intra.GBDT,max_iter=3)
        ref=[Hist(**cfg).fit(a,y) for a in cases]
        with enable('intraday') as count:
            for m,a in zip(ref,cases,strict=True):
                b=Hist(**cfg).fit(a,y)
                am,bm=m._bin_mapper,b._bin_mapper
                for u,v in zip(am.bin_thresholds_,bm.bin_thresholds_,strict=True):
                    np.testing.assert_array_equal(u,v)
                np.testing.assert_array_equal(am.transform(a),bm.transform(a))
                np.testing.assert_array_equal(m.predict(a),b.predict(a))
            if not count['shared']:
                raise ValueError('Did not use shared intraday features')
            print(n,count)
if __name__=='__main__':
    test()
