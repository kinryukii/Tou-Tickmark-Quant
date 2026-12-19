import unittest
from contextlib import ExitStack
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from tickmark import t4_v3_fast108 as step,t4_v3_fast93 as root

class Order(unittest.TestCase):
    def test_both_orders(self):
        rng=np.random.default_rng(108)
        x=rng.normal(size=(18007,14)).astype('f')
        x[::70,1]=np.nan
        y=x[:,0]*2.+rng.normal(size=len(x))
        def fit(data,kwargs):
            h=HistGradientBoostingRegressor(max_iter=4,max_leaf_nodes=7,
                early_stopping=False,random_state=108,**kwargs).fit(data,y)
            return h.predict(data).tobytes(),[m.nodes.tobytes() for q in h._predictors for m in q]
        for data,params in ((x[:,:5],{}),(x,dict(loss='quantile',quantile=.9))):
            base=fit(data,params)
            for modules in ((root,step),(step,root)):
                with ExitStack() as ctx:
                    counts={m:ctx.enter_context(m.enable('candidates')) for m in modules}
                    self.assertEqual(base,fit(data,params))
                    if not params:
                        self.assertGreater(counts[root]['roots'],0)
                        self.assertGreater(counts[step]['children'],0)
