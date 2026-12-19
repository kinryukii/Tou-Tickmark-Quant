"""Synthetic regression tests for the T1/T2 A2 entry."""
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from tickmark import t12_a2_fit as model, t2_tech_aligned as base


class A2Test(unittest.TestCase):
    def setUp(self):
        self.raw = base.synthetic(490,4)
        self.routes = {'fund_'+s:dict(theme=str(i%2),anchor=self.raw['symbols'][1+i%2])
                       for i,s in enumerate(self.raw['symbols'][1:])}

    def test_equations_lag_and_segment(self):
        r = self.raw
        x,_ = model.features(r,[1])
        self.assertTrue(np.isnan(x[:121]).all())
        expected = model.a2.legacy(r['adjusted_close'][:121,1][None],r['volume'][:121,1][None])
        np.testing.assert_allclose(x[121],expected)
        r['adjusted_close'][121:,1] *= 2
        r['volume'][121:,1] *= 4
        r['volume_source'][121:,1] = 3
        z,_ = model.features(r,[1])
        np.testing.assert_array_equal(z[:122],x[:122])
        self.assertTrue(np.isnan(z[122:242]).all())
        self.assertTrue(np.isfinite(z[242]).all())

    def test_reject_post_cutoff(self):
        self.raw['sessions'] = (*self.raw['sessions'][:-1],'2026-01-01')
        with self.assertRaisesRegex(ValueError,'development'):
            model.build(self.raw,'tech',self.routes)

    def test_strict_maturity_and_reload(self):
        with threadpool_limits(limits=1):
            for kind in model.MODES:
                r = dict(self.raw)
                if kind != 'tech':
                    r['symbols'] = ('SPY','QQQ','A','B','C')
                p = model.build(r,kind,self.routes)
                w,live,_,_ = model.forward(p)
                restored = model.forward(p,w)[1]
                np.testing.assert_allclose(live,restored,atol=2e-12,rtol=2e-12)
                origin = int((w['SPY'] if kind=='market' else w['records'])[0,0])
                p['y'][origin-model.GAP:] += 1.
                p['y'][-model.GAP:] = np.nan
                p['x'][origin+model.BLOCK:] *= -7
                changed = model.forward(p)[1]
                self.assertTrue(np.isfinite(live[origin]).all())
                np.testing.assert_array_equal(changed[:origin+model.BLOCK],live[:origin+model.BLOCK])
                self.assertTrue(np.isnan(p['y'][-model.GAP:]).all())
                self.assertTrue(np.isfinite(live[-1]).all())


if __name__ == '__main__':
    unittest.main()
