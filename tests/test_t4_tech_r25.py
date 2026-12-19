"""No row sharing across eligibility patterns or shards. Keep each label and sampled tree."""
import unittest
import numpy as np
from tickmark import t4_tech_r25 as r


class Sampled(unittest.TestCase):
    def test_masks(self):
        rng=np.random.default_rng(684)
        x=rng.normal(size=(151,23)).astype('f')
        seen={'created':0,'reused':0}
        v=r.Columns(x,seen)
        for mask in (np.ones(151,bool),np.zeros(151,bool),np.arange(151)==31,
                     np.arange(151)%2==1,np.arange(151)%2==0,rng.random(151)>.42):
            out=v[mask]
            self.assertTrue(out.flags.f_contiguous)
            self.assertEqual(x[mask].tobytes(),out.tobytes())
            self.assertIs(v[mask.copy()],out)
        self.assertEqual(seen,{'created':6,'reused':6})
        self.assertIsNot(v[mask],r.Columns(x,seen)[mask])

    def test_fit(self):
        k=r.kernel
        with k.temporary(k.accel,'SOURCE',k.SOURCE):
            if not (k.accel.binary()[0]/'wide.dll').is_file():
                self.skipTest('Prepare the existing numeric tree library')
        rng=np.random.default_rng(655)
        x=rng.normal(size=(217,18)).astype('f')
        y=rng.normal(size=(217,6))
        y[::7,:2]=np.nan
        y[:,2]=y[:,1]
        y[1::9,3]=np.nan
        y[:,5]=np.nan
        old=r.fast._fit_chunk
        a=old('extra_trees',x,y,duplicate_heads=True)
        with r.enabled(True,audit=True) as stats:
            b=r.fast._fit_chunk('extra_trees',x,y,duplicate_heads=True)
        self.assertIs(old,r.fast._fit_chunk)
        self.assertEqual(stats['fallback'],0)
        self.assertEqual(stats['reused'],1)
        self.assertEqual(stats['created'],3)
        self.assertEqual(stats['trees'],128)
        self.assertIs(b[2][1],b[1][1])
        self.assertIsNone(b[-1])
        for (n,f),(m,g) in zip(a[:-1],b[:-1],strict=True):
            self.assertEqual(n,m)
            self.assertEqual(f.predict(x).tobytes(),g.predict(x).tobytes())
            for left,right in zip(f.estimators_,g.estimators_,strict=True):
                k.match(left.tree_.__getstate__(),right.tree_.__getstate__())
