import unittest
import numpy as np
from tickmark import t4_research_models as tab,t4_tech_r28 as deployed,t4_v3_fast111 as fast

class TestCubic(unittest.TestCase):
    def test_clipped_features(self):
        r=np.random.default_rng(1729)
        w=len(tab.REALTIME_FEATURES)
        knots=np.asarray(tab.SPLINE_KNOTS,float)
        probes=np.r_[knots,-0.,-1e30,1e30,np.nextafter(knots,-np.inf),np.nextafter(knots,np.inf)]
        with deployed.enabled(True):
            for dtype in (np.float32,np.float64):
                for scale in (False,True):
                    m=tab._Features('gam',r.normal(size=w) if scale else np.zeros(w),
                                            r.uniform(.05,3,w) if scale else np.ones(w))
                    z=r.normal(0,3,(4101,w)).astype(dtype)
                    z[:len(probes)]=probes[:,None]
                    for x in (z,z[::2],np.asfortranarray(z)):
                        ref=m(x)
                        with fast.enable('smooth') as count:
                            y=m(x)
                        self.assertEqual(count['features'],x.size)
                        self.assertEqual(y.shape,ref.shape)
                        np.testing.assert_array_equal(y,ref)
                        self.assertTrue(y.tobytes()==ref.tobytes())

    def test_fit_and_other_methods(self):
        from tickmark import t4_tech_r29
        r=np.random.default_rng(115)
        x=r.normal(size=(2500,len(tab.REALTIME_FEATURES))).astype('f')
        y=r.normal(size=(len(x),len(tab.TARGETS))).astype('f')
        y[::3,2]=np.nan
        batches=lambda:iter([(x,y,np.arange(len(x)))])
        with deployed.enabled(True),t4_tech_r29.enabled(True):
            for name in ['gam','str']:
                ref=tab._smooth_fit(name,batches)
                with fast.enable('smooth') as count:
                    now=tab._smooth_fit(name,batches)
                    out=now.predict(x)
                self.assertEqual(count['features']>0,name=='gam')
                self.assertTrue(ref.predict(x).tobytes()==out.tobytes())
