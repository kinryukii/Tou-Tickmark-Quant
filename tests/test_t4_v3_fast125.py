import unittest
from contextlib import ExitStack
import numpy as np
from tickmark import (t4_v3_fast121 as solver,t4_v3_fast122 as blocks,t4_v3_fast124 as rotations,
    t4_v3_fast125 as opt,t4_sector_models as sm,t4_windowed_models as win,t4_tech_r24 as spline)

class Window(unittest.TestCase):
    def test_mature_window(self):
        rng=np.random.default_rng(125)
        layers=win._GROUPS
        scales=tuple(tuple(sm._Basis(np.zeros(len(a)),np.ones(len(a))) for a in layers)
            for _ in range(2))
        with ExitStack() as stack:
            stack.enter_context(spline.enabled(True))
            for version in (solver,blocks,rotations):
                stack.enter_context(version.enable('window'))
            for n in (29,192,710):
                x=rng.normal(size=(n,26))
                x[::4]=x[0]
                side=np.arange(n)%2
                y=rng.normal(size=(n,len(win.ARMS)))
                y[:,3]=y[:,2]
                added=rng.random(y.shape)>.04
                added[:,3]=added[:,2]
                states=win._new_states(None)
                win._accumulate(states,scales,x,side,y,added)
                a=win._heads(states,scales)
                with opt.enable('window') as counts:
                    b=win._heads(states,scales)
                self.assertGreater(counts['pairs'],0)
                for old,new in zip(a,b,strict=True):
                    for p,q in zip(old,new,strict=True):
                        self.assertTrue(p.term.columns.tobytes()==q.term.columns.tobytes())
                        self.assertTrue(p.term.coefficients.tobytes()==q.term.coefficients.tobytes())
                        self.assertTrue(p.predict(x).tobytes()==q.predict(x).tobytes())
