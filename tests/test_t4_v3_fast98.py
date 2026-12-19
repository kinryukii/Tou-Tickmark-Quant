import unittest
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from tickmark import t4_v3_fast98 as opt

class Packing(unittest.TestCase):
    def test_layout(self):
        rng=np.random.default_rng(98)
        old=opt.accel.extra_pack
        with opt.enable('denseforest') as counts:
            for n in (1,2,3,27,71,302,1849):
                x=rng.normal(size=(n,14)).astype('f')
                x[:,0]=0.
                x[::8,:]=x[0]
                for leaf in (1,4,32):
                    y=rng.normal(size=n)
                    tree=ExtraTreesRegressor(n_estimators=32,max_depth=6,random_state=n,min_samples_leaf=leaf,n_jobs=1)
                    tree.fit(x,y)
                    before=old(tree)
                    after=opt.accel.extra_pack(tree)
                    self.assertEqual(before[3],after[3])
                    for a,b in zip(before[:3],after[:3],strict=True):
                        self.assertEqual((a.dtype,a.shape,a.tobytes()),(b.dtype,b.shape,b.tobytes()))
            self.assertEqual(counts['models'],21)
            tree.max_depth=5
            with self.assertRaises(ValueError):
                opt.accel.extra_pack(tree)
        self.assertIs(opt.accel.extra_pack,old)
