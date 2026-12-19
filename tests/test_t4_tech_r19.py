"""Structural equality, not just prediction closeness, for single-feature scans."""
import unittest
import numpy as np
from tickmark import t4_tech_r19 as layout,t4_research_fast_fit as fast,t4_research_models as base


class ScanTest(unittest.TestCase):
    def test_packed_and_unchanged(self):
        x=np.arange(200,dtype=np.float32).reshape(25,8)
        y=x[:,1].copy()
        out=layout.columnwise(lambda m,a,b,j:(a,b,j))(None,x,y,1)
        self.assertTrue(out[0].flags.f_contiguous)
        np.testing.assert_array_equal(out[0].view(np.uint32),x.view(np.uint32))
        self.assertIs(out[1],y)
        self.assertIs(layout.columnwise(lambda m,a,b,j:a)(None,out[0],y,1),out[0])
        self.assertTrue(x.flags.c_contiguous)

    def test_forests(self):
        rng=np.random.default_rng(74)
        x=rng.normal(size=(3073,len(base.REALTIME_FEATURES))).astype('f')
        x[:,0]=7
        x[:,1]=np.floor(x[:,1])
        y=rng.normal(size=(len(x),4))
        y[:,1]=y[:,0]
        y[::13,2]=np.nan
        y[:,3]=0.
        def fit():
            return fast._fit_chunk('extra_trees',x,y,duplicate_heads=True)
        before=fit()
        orig=fast._fit_extra
        with layout.enabled(True):
            after=fit()
        self.assertIs(orig,fast._fit_extra)
        self.assertIs(after[0][1],after[1][1])
        for (n,a),(m,b) in zip(before,after):
            self.assertEqual(n,m)
            self.assertEqual(a.get_params(),b.get_params())
            self.assertEqual(len(a.estimators_),len(b.estimators_))
            self.assertEqual(a.predict(x).tobytes(),b.predict(x).tobytes())
            for old,new in zip(a.estimators_,b.estimators_):
                t=old.tree_.__getstate__()
                s=new.tree_.__getstate__()
                self.assertEqual(t['values'].tobytes(),s['values'].tobytes())
                for key in t['nodes'].dtype.names:
                    self.assertEqual(t['nodes'][key].tobytes(),s['nodes'][key].tobytes())


if __name__=='__main__':
    unittest.main()
