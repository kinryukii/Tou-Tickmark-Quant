import unittest
import numpy as np
from tickmark import t4_tech_r30 as fast


class ScaleReuse(unittest.TestCase):
    def test_nonadjacent_matching_scalers_and_layouts(self):
        rng=np.random.default_rng(92173)
        tab=fast.tab
        width=len(tab.REALTIME_FEATURES)
        model_map=tab._Features('ridge')
        mu=rng.normal(size=width)
        scale=rng.uniform(.2,1.9,width)
        mu[0]=0.
        changed=mu.copy()
        changed[0]=-0.
        changed[-1]=np.nextafter(changed[-1],np.inf)
        heads=tuple((m,s,rng.normal(),rng.normal(size=width)) for m,s in
                    [(mu,scale),(changed,scale),(mu.copy(),scale.copy()),(mu,scale+1.)])
        fit=tab._Ridge(model_map,heads)
        original=tab._Ridge.predict
        x=rng.normal(size=(8319,width))
        for a in (x,x[:0],x[:1],x[::-1],x.astype(np.float32),np.asfortranarray(x),x[::3]):
            saved=a.tobytes()
            expect=fit.predict(a)
            with fast.enabled(True):
                actual=fit.predict(a)
            self.assertEqual(expect.tobytes(),actual.tobytes())
            self.assertEqual(saved,a.tobytes())
        self.assertIs(tab._Ridge.predict,original)

    def test_all_families_and_unequal_masks(self):
        rng=np.random.default_rng(127)
        tab=fast.tab
        x=rng.normal(size=(937,len(tab.REALTIME_FEATURES))).astype('f')
        labels=rng.normal(size=(len(x),4))
        labels[::8,1]=np.nan
        labels[::7,2]=np.inf
        assets=np.arange(len(x))%17
        for family in ('gam','str','str_ablation','mixed_ridge','ridge'):
            estimator=tab.fit_tabular(family,lambda:iter([(x,labels,assets)]))
            out=estimator.predict(x,assets)
            with fast.enabled(True):
                self.assertEqual(out.tobytes(),estimator.predict(x,assets).tobytes())
