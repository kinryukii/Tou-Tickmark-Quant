import unittest
import numpy as np
from tickmark import t4_wide_four as four,t4_research_models as m,t4_v3_fast112 as candidate,t4_tech_r28,t4_tech_r29
from tickmark.t4_research_ten_hooks import temporary

class Views(unittest.TestCase):
    def test_batches(self):
        rng=np.random.default_rng(132)
        x=rng.normal(size=(777,len(m.REALTIME_FEATURES))).astype('f')
        y=rng.normal(size=(len(x),len(m.TARGETS))).astype('f')
        a=np.arange(len(x))%10
        y[::7,0]=np.nan
        def fit():
            def batches():
                yield x[:700],y[:700],a[:700]
                yield x[700:],y[700:],a[700:]
                yield x[::5],y[::5],a[::5]
            return tuple(m.fit_tabular(name,batches).predict(x,a).tobytes() for name in four.SMOOTH)
        for missing in [False,True]:
            if missing:x[0,3]=np.nan
            with t4_tech_r28.enabled(True),t4_tech_r29.enabled(True),temporary(four,'fit_round',fit):
                old=fit()
                with candidate.enable('smooth') as stats:
                    fresh=four.fit_round()
                self.assertEqual(fresh,old)
                self.assertGreater(stats['views'],stats['validated'])
                self.assertGreater(stats['other'],0)
                self.assertEqual(stats['validated'],77 if missing else 777)
