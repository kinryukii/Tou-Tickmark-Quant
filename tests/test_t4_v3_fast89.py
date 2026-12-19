import unittest
import numpy as np
from tickmark import t4_v3_fast89 as opt, t4_sector_models as sm, t4_tech_runtime as rt

class Project(unittest.TestCase):
    def test_projected_bits(self):
        rng=np.random.default_rng(89)
        tm=opt.base.tm
        with opt.temporary(tm._Head,'predict',rt.predict),opt.enable('backward',True) as counts:
            for n in (4,32,95,96,117,458,1900):
                x=rng.standard_normal((n,26),dtype='f')
                for j,val in enumerate([*sm.KNOTS,-0.,0.]):
                    if j<n:x[j]=val
                rows=rng.permutation(n)
                for features in dict.fromkeys([a.features for a in tm._ARMS]+[tuple(range(26))]):
                    p=len(features)
                    for j in range(20):
                        b=sm._Basis(rng.standard_normal(p),rng.uniform(.0001,2,p)) if j%2 else sm._Basis(np.zeros(p),np.ones(p))
                        cols=np.r_[0,rng.integers(1,p*11+1,size=j)] if j!=19 else np.arange(p+1)
                        head=tm._Head(b,sm._Terms(cols,rng.normal(size=len(cols))),features)
                        a=opt.project(opt.library(),x,rows,head)
                        expected=b.selected(b.standardized(x[rows][:,features]),cols)
                        self.assertTrue(a.tobytes()==expected.tobytes(),(n,p,j))
                        head.predict(opt.base.Index(x)[rows])
            self.assertGreater(counts['rows'],100000)
            self.assertIsNone(opt.project(opt.library(),x.astype('d'),rows,head))
            x[1,:]=np.nan
            self.assertIsNone(opt.project(opt.library(),x,rows,head))
            rows[0]=n
            self.assertIsNone(opt.project(opt.library(),x,rows,head))
