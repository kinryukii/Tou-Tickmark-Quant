import unittest
import numpy as np
from tickmark import t4_v3_fast103 as fast

class NumericTrees(unittest.TestCase):
    def test_raw_trees(self):
        rng=np.random.default_rng(845)
        X=rng.standard_normal((601,14))
        target=X[:,1]*X[:,4]-X[:,7]
        hits=dict(blocks=0,rows=0,fallback=0)
        for loss,kw in [('squared_error',{}),('quantile',dict(quantile=.90)),('squared_error',dict(min_samples_leaf=1000))]:
            h=fast.H(loss=loss,random_state=12,max_iter=21,max_leaf_nodes=15,**kw).fit(X,target)
            inputs=[X[:8],X[:24],X[::2],X.astype('f'),np.asfortranarray(X),np.vstack([X]*11),X.copy()]
            inputs[-1][9,0]=np.nan
            for p, in h._predictors:
                raw=p.nodes[0]
                if not raw['is_leaf']:
                    inputs[1][0,raw['feature_idx']]=raw['num_threshold']
            ref=[h.predict(x).tobytes() for x in inputs]
            with fast.active(hits):
                self.assertEqual(ref,[h.predict(x).tobytes() for x in inputs])
        self.assertEqual(hits['fallback'],6)
        self.assertEqual(hits['blocks'],15)
