import unittest
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as Tree
from threadpoolctl import threadpool_limits
from tickmark import t4_v3_fast146 as opt,t4_v3_fast93 as root,t4_v3_fast94 as child

class OrdinaryForest(unittest.TestCase):
    def test_bytewise_predictions(self):
        rng=np.random.default_rng(146)
        x=rng.normal(size=(12491,14)).astype('f')
        x[::7,4]=np.nan
        x[:,6]=np.round(x[:,1])
        x[:,9]=1
        y=(rng.normal(size=len(x))+.07*x[:,1]-.23*x[:,8])
        def run():
            return Tree(max_iter=11,max_leaf_nodes=13,min_samples_leaf=30,
                        early_stopping=False,random_state=41).fit(x,y)
        with threadpool_limits(limits=1),root.enable('forest'),child.enable('forest'):
            a=run()
            original=opt.ranks.binning._map_to_bins
            with opt.enable('forest') as counts:
                b=run()
                self.assertEqual(counts['cells'],x.size)
            self.assertIs(opt.ranks.binning._map_to_bins,original)
            self.assertEqual(a.predict(x).tobytes(),b.predict(x).tobytes())
            for pa,pb in zip(a._predictors,b._predictors,strict=True):
                for k in pa[0].nodes.dtype.names:
                    self.assertEqual(pa[0].nodes[k].tobytes(),pb[0].nodes[k].tobytes(),k)

    def test_excludes_dense(self):
        with self.assertRaises(ValueError),opt.enable('denseforest'):
            pass
