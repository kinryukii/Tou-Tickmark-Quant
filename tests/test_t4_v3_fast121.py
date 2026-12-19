import unittest
import numpy as np
from tickmark import t4_v3_fast121 as trial,t4_windowed_models as win,t4_sector_models as model

class WindowTest(unittest.TestCase):
    def test_heads(self):
        r=np.random.default_rng(834)
        for n in (9,270):
            states=win._new_states(None)
            scalers=tuple(tuple(model._Basis(np.zeros(len(g)),np.ones(len(g))) for g in win._GROUPS)
                            for _ in range(2))
            for rows in states:
                for state in rows:
                    a=r.normal(size=(n,len(state.gram)))
                    a[:,0]=1.
                    if n<20:a[:,2]=a[:,1]
                    y=r.normal(size=n)
                    state.gram[:]=a.T@a
                    state.cross[:,2]=a.T@y
                    state.square=float(y@y)
            a=win._heads(states,scalers)
            with trial.enable('window') as use:
                b=win._heads(states,scalers)
            self.assertGreater(use['single'],0)
            for x,y in zip(a,b,strict=True):
                for u,v in zip(x,y,strict=True):
                    np.testing.assert_array_equal(u.term.columns,v.term.columns)
                    self.assertEqual(u.term.coefficients.tobytes(),v.term.coefficients.tobytes())
