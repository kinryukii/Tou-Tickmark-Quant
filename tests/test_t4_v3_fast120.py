import unittest
import numpy as np
from tickmark import t4_v3_fast120 as opt

class Indices(unittest.TestCase):
    def test_groups(self):
        rng=np.random.default_rng(120)
        model=opt.model
        n=563
        features=rng.normal(size=(n,14))
        outcomes=rng.normal(size=(n,4))
        ids=rng.integers(1,51,size=n)
        ids[:5]=90
        outcomes[:5,2]=np.nan
        outcomes[30,3]=np.nan
        def batches():
            for i in (0,201):
                s=slice(i,201 if i==0 else n)
                yield features[s],outcomes[s],ids[s]
        expected=model._mixed_fit(batches)
        old=model.np
        cases=[ids,ids[::-1],ids.astype('i2'),ids+1,ids[:0]]
        before=[expected.predict(features[:len(a)],a) for a in cases]
        with opt.enable('smooth') as count:
            got=model._mixed_fit(batches)
            for left,right in zip(expected.groups,got.groups,strict=True):
                for a,b in zip(left,right,strict=True):
                    self.assertEqual(a.tobytes(),b.tobytes())
            for values,truth in zip(cases,before,strict=True):
                self.assertEqual(got.predict(features[:len(values)],values).tobytes(),truth.tobytes())
            self.assertGreater(count['fit_rows'],0)
            self.assertGreater(count['forecast_rows'],0)
        self.assertIs(model.np,old)
