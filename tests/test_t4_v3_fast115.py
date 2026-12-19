import unittest
import numpy as np
from tickmark import t4_v3_fast115 as opt,t4_research_models as model

class CommonScaling(unittest.TestCase):
    def test_pair_identity(self):
        rng=np.random.default_rng(115)
        for name in ('ridge','gam','str','str_ablation'):
            mapping=model._Features(name,np.zeros(14),np.ones(14))
            for n in (1,7,68,512,2047):
                x=rng.normal(size=(n,14)).astype('f')
                if n%2==0:x=np.asfortranarray(x.astype('d'))
                z=mapping(x)
                width=z.shape[1]
                mu=rng.normal(size=width)
                sd=rng.uniform(.5,2.,size=width)
                mu[0]=0.
                def head():
                    return mu.copy(),sd.copy(),rng.normal(),rng.normal(size=width)
                heads=tuple(head() for _ in range(4))
                r=model._Ridge(mapping,heads)
                for matches in (3,2,1,0):
                    if matches==2:
                        heads[3][0][0]=-0.
                    elif matches==1:
                        heads[1][1][0]=np.nextafter(sd[0],-np.inf)
                        heads[2][1][0]=heads[1][1][0]
                    elif matches==0:
                        heads[2][0][1]+=.02
                    before=x.tobytes()
                    expected=r.predict(x)
                    with opt.enable('smooth') as count:
                        actual=r.predict(x)
                    self.assertEqual(actual.tobytes(),expected.tobytes())
                    self.assertEqual(before,x.tobytes())
                    self.assertEqual(count['skipped_cells'],z.size*matches,(count,name,n))
    def test_other_inputs(self):
        r=model._Ridge(model._Features('ridge'),((np.ones(2),np.ones(2),.5,np.arange(2.)),))
        x=np.array([[1.,-2.]])
        expected=r.predict(x)
        with opt.enable('forest') as count:
            self.assertEqual(r.predict(x).tobytes(),expected.tobytes())
            self.assertEqual(count['fallback'],1)
        with self.assertRaises(ValueError),opt.enable('terminal'):
            pass
