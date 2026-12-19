import unittest
from contextlib import ExitStack
import numpy as np
from tickmark import t4_v3_fast114 as basis,t4_v3_fast115 as scale,t4_v3_fast117 as fast

class Finite(unittest.TestCase):
    def test_all_smooth_methods(self):
        rng=np.random.default_rng(117)
        X=rng.normal(size=(1783,14)).astype('f')
        Y=rng.normal(size=(len(X),4))*3
        Y[::6,3]=np.nan
        A=rng.integers(0,6,len(X),dtype='i')
        A.flags.writeable=False
        X.flags.writeable=False
        def batches():
            yield X,Y,A
        with ExitStack() as stack:
            for stage in (basis,scale):
                stack.enter_context(stage.enable('smooth'))
            for method in ('ridge','str','str_ablation','gam','mixed_ridge'):
                model=fast.tab.fit_tabular(method,batches)
                bad=X.copy()
                bad[::7]=np.nan
                inputs=[X,X[:5],X[:128],bad,X.astype('d'),X[::2]]
                expected=[model.predict(x,A[:len(x)]).tobytes() for x in inputs]
                with fast.enable('smooth') as counts:
                    self.assertEqual(expected,[model.predict(x,A[:len(x)]).tobytes() for x in inputs])
                self.assertEqual(counts,dict(rows=1911,other=4),method)
    def test_reject_other_families(self):
        with self.assertRaises(ValueError),fast.enable('denseforest'):
            pass
