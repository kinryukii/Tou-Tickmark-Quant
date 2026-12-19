"""Exact positions, signed zeros, several sizes and both pre-existing layouts."""
import unittest
import numpy as np
from tickmark import t4_tech_r24 as fast,t4_tech_continuation as check


class DirectBasis(unittest.TestCase):
    def test_layouts(self):
        with fast.temporary(fast.accel,'SOURCE',fast.SOURCE):
            if not (fast.accel.binary()[0]/'wide.dll').is_file():
                self.skipTest('Prepare t4_tech_r24 on this machine')
        rng=np.random.default_rng(123)
        special=np.r_[fast.KNOTS,np.nextafter(fast.KNOTS,np.inf),np.nextafter(fast.KNOTS,-np.inf),-0.,0.,1.e-308]
        with np.errstate(invalid='ignore'):
            for n,m in ((1,18),(21,1),(129,12),(1024,29),(16505,5)):
                x=rng.normal(size=(n,m))
                x.ravel()[:len(special)]=special
                b=fast.timing.models._Basis(np.zeros(m),np.ones(m))
                missing=x.copy()
                missing.flat[:3]=[np.nan,-np.inf,np.inf]
                for v in (x,np.asfortranarray(x),x[::-1],x.astype('f'),missing):
                    for baseline in (fast.timing._spline_design,fast.old.spline):
                        y=fast.expand(b,v,baseline)
                        expected=baseline(b,v)
                        self.assertEqual(y.tobytes(),expected.tobytes())
                        self.assertEqual(y.shape,expected.shape)
                        self.assertEqual(y.dtype,expected.dtype)
                        self.assertTrue(y.flags.c_contiguous)
        entry=fast.timing._spline_design
        with fast.enabled(True):
            self.assertIsNot(fast.timing._spline_design,entry)
        self.assertIs(entry,fast.timing._spline_design)

    def test_continuation_is_strict(self):
        def bundle(v):
            gram=np.array([[1.,v],[v,1.]])
            state=fast.timing.models._Stats(gram,np.ones((2,3)),1.)
            return dict(states=((state,),),cutoff=1,history=('x',),pending=(),training_plans=2)
        check.equal_states(bundle(0.),bundle(0.))
        with self.assertRaises(ValueError):
            check.equal_states(bundle(0.),bundle(-0.))
        with self.assertRaises(ValueError):
            check.equal_states(bundle(1.),dict(bundle(1.),training_plans=3))
