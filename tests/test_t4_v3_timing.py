import unittest
import numpy as np
from tickmark import t4_v3_fast65 as idle,t4_v3_fast81 as zero
from tickmark import t4_v3_fast61 as six,t4_v3_fast62 as rows
from tests import test_t4_v3_neural as prior

class Timing(unittest.TestCase):
    def test_active_wait(self):
        with six.enable('densesequence'),rows.enable('densesequence'):
            prior.SequenceTimeTests().compare_fits(idle)
        with self.assertRaises(RuntimeError),idle.enable('sequence'):
            raise RuntimeError('unwind channels')
        with idle.enable('sequence') as counts:
            self.assertEqual(counts['changed'],1)
    def test_zero_support_and_nonzero_reference(self):
        m=zero.models
        rng=np.random.default_rng(512)
        old=m._mars
        xp=zero.timing._Head.predict
        for n in (1,2,11,31,129,351):
            x=rng.normal(size=(n,6))
            b=m._Basis(np.zeros(6),np.ones(6))
            a=b.full(x)
            g=a.T@a
            for y in (np.zeros(n),np.ones(n),rng.normal(size=n),np.full(n,1e-250)):
                s=m._Stats(g,np.column_stack([np.zeros((len(g),2)),a.T@y]),float(y@y))
                ref=old(s,7,geometry=m._MarsGeometry(g))
                before=xp(zero.timing._Head(b,ref,tuple(range(6))),x)
                with zero.enable('backward') as count:
                    term=m._mars(s,7,geometry=m._MarsGeometry(g))
                    unit=zero.timing._Head(b,term,tuple(range(6)))
                    np.testing.assert_array_equal(term.columns,ref.columns)
                    np.testing.assert_array_equal(term.coefficients,ref.coefficients)
                    np.testing.assert_array_equal(unit.predict(x),before)
                    self.assertEqual(count['intercept'],int(not y.any()))
                    self.assertEqual(count['constant'],int(len(term.columns)==1))
        self.assertIs(m._mars,old)
        self.assertIs(zero.timing._Head.predict,xp)
