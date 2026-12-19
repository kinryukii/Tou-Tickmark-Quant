"""Synthetic checks for the five opt-in T4 execution kernels."""
import unittest
from unittest.mock import patch
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from tickmark import t4_wide_accel as speed, t4_wide_five as bench
from tickmark import t4_wide_four as four, t4_wide_final as final


class WideSpeed(unittest.TestCase):
    def test_subsample_and_strided_numeric_view(self):
        rng=np.random.default_rng(89)
        x=rng.normal(size=(200017,7)).astype(np.float32)[:,:5]
        x[:,3]=5.
        y=x[:,0].astype(np.float64)-.2*x[:,1]
        with threadpool_limits(1):
            ref=HistGradientBoostingRegressor(**final.parent.intra.GBDT).fit(x,y)
            candidate=speed.numeric_tree(x,y)
            self.assertNotIn('_preprocess_X',vars(candidate))
            self.assertNotIn('_bin_data',vars(candidate))
            for a,b in zip(ref._bin_mapper.bin_thresholds_,candidate._bin_mapper.bin_thresholds_,strict=True):
                np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(ref.predict(x[::11]),candidate.predict(x[::11]))

    def test_heads_check_features_targets_and_release_cache(self):
        calls=[]
        def training(kind,x,y,**opts):
            calls.append(np.isfinite(y).any(axis=0).tolist())
            return [None if not np.isfinite(y[:,j]).any() else (len(x),object()) for j in range(4)]
        def build():
            x=np.arange(280,dtype='f4').reshape(-1,14)
            y=np.arange(80,dtype='f8').reshape(-1,4)
            fn=speed.fast._fit_chunk
            first=fn('hist_gbdt',x,y)
            y[7,2]=np.nan
            second=fn('hist_gbdt',x,y)
            self.assertIs(first[1],second[1])
            self.assertIsNot(first[2],second[2])
            duplicate=fn('hist_gbdt',x.copy(),y.copy())
            self.assertIs(duplicate[2],second[2])
            x[2,4]=0
            third=fn('hist_gbdt',x,y)
            self.assertIsNot(third[0],second[0])
            return first[0]
        with patch.object(speed.fast,'_fit_chunk',training):
            func=speed.shared_heads(build)
            self.assertIsNot(func(),func())
            self.assertIs(speed.fast._fit_chunk,training)
        self.assertEqual(calls,[[True]*4,[False,False,True,False],[True]*4]*2)

    def test_native_thresholds_sparse_leaves_and_simd_tails(self):
        if not (speed.binary()[0]/'wide.dll').is_file():
            self.skipTest('Native AVX2 library not built')
        rng=np.random.default_rng(107)
        x=rng.normal(size=(1991,14)).astype('f4')
        x[:,5]=-1.
        with threadpool_limits(1):
            four.kernels()
            for y in (np.ones(len(x)),rng.normal(size=len(x))):
                for choice,cls,params in ((3,HistGradientBoostingRegressor,four.tab.HIST_GBDT),
                                        (4,ExtraTreesRegressor,four.tab.EXTRA_TREES)):
                    m=cls(**params).fit(x,y)
                    h=four.tab._TreeHeads((((len(x),m),),))
                    edge=x[:513].copy()
                    if choice==4:
                        for row,tree in zip(edge,m.estimators_):
                            f=tree.tree_.feature[0]
                            if f>=0:
                                row[f]=np.float32(tree.tree_.threshold[0])
                    original=four.tab._TreeHeads.predict
                    target=[original(h,edge[:n]) for n in (1,3,4,7,8,255,256,513)]
                    with speed.enabled([choice]):
                        four.kernels()
                        self.assertIsNot(original,four.tab._TreeHeads.predict)
                        for n,want in zip((1,3,4,7,8,255,256,513),target,strict=True):
                            np.testing.assert_array_equal(h.predict(edge[:n]),want)
                    self.assertIs(original,four.tab._TreeHeads.predict)

    def test_fusion_does_not_reuse_changed_inputs(self):
        class Model:
            def __init__(self):
                self.calls=0
            def predict(self,x,assets):
                self.calls+=1
                return np.column_stack((x[:,0],np.ones(len(x)),assets,np.ones(len(x))))
        x=np.ones((17,14),'f4')
        ids=np.zeros(len(x),'i8')
        a,b=Model(),Model()
        models={'r1_ridge':a,'r1_hist_gbdt':b,'r1_fusion':(a,b)}
        def forecast(rule,data,tape,side,models,keys,earlier):
            return tuple(four.signal(models[k],xx,tickers,None,False)
                      for k,(xx,tickers) in zip(keys,data,strict=True))
        f=speed.fusion_once(forecast)
        for delta in (0,1):
            args=({},[(x,ids),(x,ids+delta)],None,0,models,('r1_hist_gbdt','r1_fusion'),True)
            wanted=forecast(*args)
            b.calls=0
            actual=f(*args)
            self.assertEqual(b.calls,1+delta)
            np.testing.assert_array_equal(actual,wanted)

    def test_invalid_receipt_and_tampered_plan(self):
        with self.assertRaises(ValueError):
            bench.where('../outside')
        with self.assertRaises(ValueError):
            bench.decisions({},[1]*10)
        with self.assertRaises(ValueError):
            with speed.enabled([6]):
                self.fail('unknown round accepted')
        orig=final.fit_all
        with self.assertRaises(RuntimeError):
            with speed.enabled([1]):
                self.assertIs(final.fit_all,speed.fit_all)
                raise RuntimeError('restore')
        self.assertIs(final.fit_all,orig)


if __name__=='__main__':
    unittest.main()
