import unittest
from types import SimpleNamespace
import numpy as np
from tickmark import t4_wide_four as four,t4_research_models as model,t4_tech_r28,t4_tech_r29
from tickmark import t4_v3_fast111 as a,t4_v3_fast112 as b,t4_v3_fast113 as c
from tickmark.t4_research_ten_hooks import temporary

class SharedFirstStage(unittest.TestCase):
    def test_identical_predictions_and_fit_counts(self):
        rng=np.random.default_rng(191)
        n,m=225,48
        engine=SimpleNamespace(bk=SimpleNamespace(sector=four.w.SECTORS[0]),rule=dict(families=four.SMOOTH,sequence=False,paired=False),guard=lambda:None)
        path=rng.normal(size=(n,m,2)).astype('f')
        path[::12,5:8,1]=np.nan
        i,j=np.indices((n,m-1)).reshape(2,-1)
        x=rng.normal(size=(len(i),len(model.REALTIME_FEATURES))).astype('f')
        assets=(i%9).astype(np.int64)
        ends=np.full(n,m)
        wait=np.minimum(np.arange(m)+3,m-1)[None,:].repeat(n,axis=0)
        def layout(*unused):
            return None,assets,x,None,i,j,ends,path,wait
        def fit():
            models,counts={},{}
            n=four.fit_round(engine,None,0,None,models,counts)
            self.assertIsNot(models['r1_ridge'].mean,models['r1_mixed_ridge'].mean.fixed)
            return n,counts,[z.predict(x[:250],assets[:250]).tobytes() for z in models.values()]
        with temporary(four,'layout',layout),t4_tech_r28.enabled(True),t4_tech_r29.enabled(True),a.enable('smooth'),b.enable('smooth'):
            before=fit()
            with c.enable('smooth') as stats:
                self.assertEqual(before,fit())
                x[:]+=np.float32(.2)
                path[:]*=np.float32(-.8)
                other=fit()
            self.assertEqual(other,fit())
            from unittest.mock import patch
            # Training with an earlier policy uses distinct waits for each family.
            with patch.object(four,'fit_round',return_value='separate'):
                with c.enable('smooth') as independent:
                    self.assertEqual(four.fit_round(engine,None,1,{},None,None),'separate')
                self.assertEqual(independent,dict(fixed=0,scaled=0,other=1))
            self.assertEqual(stats['scaled'],4)
            self.assertEqual(stats['fixed'],2)
