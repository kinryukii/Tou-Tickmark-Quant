import unittest
import numpy as np
from tickmark import t4_v3_fast143 as candidate

class IntradayTrees(unittest.TestCase):
    def test_full_and_partial_blocks(self):
        rng=np.random.default_rng(143)
        for d in (5,14):
            X=rng.normal(size=(750,d))
            y=X[:,0]*X[:,2]-X[:,4]
            h=candidate.numeric.H(max_iter=9,max_leaf_nodes=5,random_state=13).fit(X,y)
            signals=rng.normal(size=(192*2*candidate.two.b.WIDTH,d))
            signals[-42,1]=np.nan
            inputs=(signals[:3],signals[:65535],signals[:65536],signals[:65539],
                    np.asfortranarray(signals[:67123]),signals)
            ref=[h.predict(x).tobytes() for x in inputs]
            with candidate.temporary(candidate.two,'predict',lambda:[h.predict(x).tobytes() for x in inputs]):
                with candidate.enable('intraday') as counts:
                    self.assertEqual(ref,candidate.two.predict())
            self.assertEqual(counts['split'],3)
            self.assertGreater(counts['rows'],250000)
            self.assertGreaterEqual(counts['fallback'],2)
    def test_out_of_scope(self):
        with self.assertRaises(ValueError),candidate.enable('candidates'):
            pass
