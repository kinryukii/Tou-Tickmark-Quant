import unittest
import numpy as np
from tickmark import t4_v3_fast63 as fast
from tickmark import t4_wide_four as four, t4_research_sequence as seq
from tickmark.t4_research_ten_hooks import temporary

class Cache(unittest.TestCase):
    def test_identity_limit_and_scope(self):
        rng=np.random.default_rng(39)
        raw=rng.uniform(20.,24.,(390,5))
        a=np.arange(128,dtype='i8')
        original=seq.expand_sequence
        ref=original(raw,a)
        alt=raw.copy()
        alt[0,0]+=2.
        def fit():
            for tape,ix in ((raw,a),(alt,a),(raw,a[::-1]),(raw.view(),a.copy())):
                x=seq.expand_sequence(tape,ix)
                np.testing.assert_array_equal(x,original(tape,ix))
            return x
        with temporary(four,'fit_round',fit),fast.enable('densesequence') as counts:
            np.testing.assert_array_equal(four.fit_round(),ref)
            self.assertIs(seq.expand_sequence,original)
            self.assertEqual(counts['hits'],1)
            raw[1,0]+=2.
            np.testing.assert_array_equal(four.fit_round(),original(raw,a))
            self.assertEqual(counts['hits'],2)
            with temporary(fast,'CAP',1):
                four.fit_round()
            self.assertEqual(counts['hits'],2)
