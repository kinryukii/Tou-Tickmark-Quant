import unittest
import numpy as np
from tickmark import t4_v3_fast82 as fast, t4_tech_geometry as geo, t4_timing_models as tm
from tickmark.t4_research_ten_hooks import temporary

class CheckReuse(unittest.TestCase):
    def test_repeated_and_changed(self):
        rng=np.random.default_rng(182)
        cases=[rng.normal(size=(m,17)) for m in (2,11,26)]
        blocks=[x.T@x for x in cases]+[np.zeros((17,17))]
        orders=[tuple(range(n))[::-1] for n in (1,2,3,6,10,17)]
        def check():
            out=[]
            for block in blocks:
                for clone in (block,block.copy()):
                    g=geo.Geometry(clone)
                    for key in orders:
                        inv=g.inverse(key)
                        self.assertIs(g.inverse(key),inv)
                        out.append(inv.tobytes())
                        if len(key)>2:
                            out.extend(a.tobytes() for a in g.spectral.pop(key))
            return out
        expected=check()
        original=geo.Geometry.inverse
        with temporary(tm,'_fit_level',check),fast.enable('backward') as count:
            self.assertEqual(expected,tm._fit_level())
            self.assertIs(geo.Geometry.inverse,original)
            self.assertEqual(count['hit'],24)
            self.assertEqual(expected,tm._fit_level())
            self.assertEqual(count['hit'],48)
            self.assertEqual(count['local'],96)
