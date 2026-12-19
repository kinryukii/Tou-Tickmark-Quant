import unittest
from contextlib import ExitStack
import numpy as np
from tickmark import (t4_v3_fast111 as cubic,t4_v3_fast114 as vector,t4_v3_fast115 as norm,
                      t4_v3_fast117 as finite,t4_v3_fast118 as fast,t4_tech_r29 as updates)

class TemporaryDesign(unittest.TestCase):
    def test_predictions_and_live_views(self):
        rng=np.random.default_rng(512)
        m=cubic.tab._Features('gam',np.zeros(14),np.ones(14))
        x=rng.normal(size=(10240,14)).astype('f')
        y=rng.normal(size=(len(x),4))
        y[::4,2]=np.nan
        def batches():
            for lo in range(0,len(x),2048):
                yield x[lo:lo+2048],y[lo:lo+2048],np.zeros(2048,dtype='i')
        def target():
            return cubic.tab.fit_tabular('gam',batches)
        def evaluate(model):
            return [model.predict(x[:n],np.zeros(n,dtype='i')).tobytes() for n in (73,1260,7151,len(x))]
        with ExitStack() as stack:
            stack.enter_context(updates.enabled(True))
            for opt in (cubic,vector,norm,finite):
                stack.enter_context(opt.enable('smooth'))
            expected=target()
            values=evaluate(expected)
            stack.enter_context(fast.temporary(fast.four,'fit_round',lambda f:f()))
            with fast.enable('smooth') as counts:
                actual=fast.four.fit_round(target)
                frozen=fast.four.fit_round(lambda:m(x[:100]))
                first=frozen.tobytes()
                self.assertEqual(evaluate(actual),values)
                self.assertEqual(first,frozen.tobytes())
                self.assertGreater(counts['other'],0)
                shared=frozen[:50]
                del frozen
                copied=shared.tobytes()
                self.assertEqual(evaluate(actual),values)
                self.assertEqual(shared.tobytes(),copied)
                del shared
                self.assertEqual(evaluate(actual),values)
                self.assertGreater(counts['reused'],0)
                self.assertEqual(counts['first'],1)
                self.assertIs(cubic.np,np)
                for a,b in zip(actual.mean.heads,expected.mean.heads,strict=True):
                    for u,v in zip(a,b,strict=True):
                        self.assertEqual(np.asarray(u).tobytes(),np.asarray(v).tobytes())
