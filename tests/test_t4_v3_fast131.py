import unittest
import numpy as np
from tickmark import t4_v3_fast131 as trial,t4_sector_models as m
class Paired(unittest.TestCase):
    def test_same_selected_columns_and_scores(self):
        rng=np.random.default_rng(131)
        original=m._mars
        with trial.enable('paired') as use:
            for j in range(50):
                n=(3,12,87,220,900)[j%5]
                d=3+j%13
                x=rng.normal(size=(n,d))
                if j%3==0:x[:,2]=x[:,1]
                if j%11==0:x[:]=0
                basis=m._Basis(np.zeros(d),np.ones(d))
                design=basis.full(x)
                w=rng.choice([.0,.5,1.],size=n)
                w[0]=1.
                y=rng.normal(size=(n,3))
                if j%7==0:y[:,2]=1
                state=m._Stats(design.T@(design*w[:,None]),design.T@(y*w[:,None]),float(w@(y[:,2]**2)))
                kw=dict(max_pairs=1+j%8)
                a=original(state,d+1,**kw)
                b=m._mars(state,d+1,**kw)
                self.assertTrue(np.array_equal(a.columns,b.columns),j)
                self.assertTrue(a.coefficients.tobytes()==b.coefficients.tobytes(),j)
            self.assertGreater(use['selected'],0)
        self.assertIs(original,m._mars)
