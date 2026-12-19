"""Reproduce accelerator lifetime across multiple chains in one worker, including failures."""
import unittest
from types import SimpleNamespace as Record
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from tickmark import (t4_v3_classic as core,t4_v3_rollout as roll,t4_research_sequence as seq,
    t4_tech_geometry as geo,t4_sector_models as sm,t4_timing_models as tm,
    t4_research_fast_fit as fit,t4_v3 as v,t4_wide as w)

class LifetimeTests(unittest.TestCase):
    def test_series(self):
        from sklearn.ensemble._hist_gradient_boosting import binning
        from sklearn.ensemble import HistGradientBoostingRegressor as hist
        import torch
        def trace():
            return (seq.fit_sequence,seq._network,seq._inputs,torch.nn.functional.huber_loss,torch.optim.AdamW,
              fit._fit_extra,tm._prune_mars,tm._fit_level,tm.np,geo.PRUNE,geo.np,sm._MarsGeometry,
              sm.np,hist._bin_data,binning._find_binning_thresholds)
        cfg=core.optimizers()
        initial=trace()
        @contextmanager
        def record(*args,**kw):
            yield Record(attempt=-1)
        for k in ('densesequence','densesequence','backward','denseforest','backward','denseforest',
                  'intraday','context','densesequence'):
            mod=core.module(k)
            bk=Record(sector='XLK',label='XLK',common=Record(m=Record(plan={'input':{'sectors':w.SECTORS}})))
            engine=Record(key='test',number=0)
            def run(e):
                if e.number:
                    raise RuntimeError('simulated interruption')
                if k=='densesequence':
                    def batches():
                        yield np.ones((32,14),'f'),np.ones((32,4),'f'),np.ones(32,'i'),np.ones((32,30,5),'f')
                    self.assertEqual(seq.fit_sequence('tcn',batches).training_rows,32)
                elif k=='backward':
                    self.assertIs(sm._MarsGeometry,geo.Geometry)
                return 1
            with patch.object(mod,'train',run),patch.object(roll.study,'track',record),patch.object(w,'emit'),patch.object(v,'register'):
                with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                    with roll.applying(bk,k),core.active(bk,k,cfg):
                        self.assertEqual(mod.train(engine),1)
                        engine.number=1
                        mod.train(engine)
            self.assertEqual(trace(),initial,k)

if __name__=='__main__':
    unittest.main()
