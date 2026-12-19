import unittest
from contextlib import ExitStack
import numpy as np
from tickmark import (t4_v3_fast121,t4_v3_fast122,t4_v3_fast123,t4_v3_fast124,
    t4_windowed_models as win,t4_sector_models as models)

class Reuse(unittest.TestCase):
    def test_registered_windows(self):
        rng=np.random.default_rng(123)
        scalers=[[models._Basis(np.zeros(len(g)),np.ones(len(g))) for g in win._GROUPS] for _ in range(2)]
        for n in (9,36,270):
            states=win._new_states(None)
            for rows in states:
                for state in rows:
                    x=rng.normal(size=(n,len(state.gram)))
                    x[:,0]=1.
                    if n<=36:x[:,2]=x[:,1]
                    y=rng.normal(size=n)
                    state.gram[:]=x.T@x
                    state.cross[:,2]=x.T@y
                    state.square=float(y@y)
            def terms():
                return [(q.term.columns.tobytes(),q.term.coefficients.tobytes())
                    for side in win._heads(states,scalers) for q in side]
            expected=terms()
            for seq in [(t4_v3_fast123,),(t4_v3_fast124,),(t4_v3_fast123,t4_v3_fast124)]:
                with ExitStack() as stack:
                    stats=[stack.enter_context(m.enable('window')) for m in (t4_v3_fast121,t4_v3_fast122,*seq)]
                    self.assertTrue(expected==terms())
                    for item in stats[2:]:
                        self.assertGreater(item.get('screened',item.get('pairs',0)),0)
            self.assertTrue(expected==terms())
