import unittest
import numpy as np
from tickmark import t4_v3_fast119 as opt,t4_v3_fast114 as spline,t4_v3_fast115 as paired

class OwnedLast(unittest.TestCase):
    def test_independent_targets_and_views(self):
        rng=np.random.default_rng(119)
        with spline.enable('smooth'),paired.enable('smooth'):
            for name in ('gam','ridge','str','str_ablation'):
                f=opt.model._Features(name,np.zeros(14),np.ones(14))
                for x in (rng.normal(size=(4001,14)).astype('f'),rng.normal(size=(259,14)),
                          np.asfortranarray(rng.normal(size=(311,14)).astype('f'))):
                    a=x.tobytes()
                    width=f(x).shape[1]
                    keys=[(rng.normal(size=width),rng.uniform(.1,4,size=width)) for _ in range(3)]
                    keys[1][0][0]=+0.
                    keys.append((keys[1][0].copy(),keys[1][1].copy()))
                    keys[3][0][0]=-0.
                    for ix in ((0,1,0,1),(0,0,1,1),(0,1,2,3),(0,0,0,0),(0,1,1,0)):
                        heads=tuple((*keys[j],rng.normal(),rng.normal(size=width)) for j in ix)
                        model=opt.model._Ridge(f,heads)
                        weights=[z.tobytes() for m,s,b,v in heads for z in (m,s,v)]
                        expected=model.predict(x).tobytes()
                        with opt.enable('smooth') as cnt:
                            self.assertEqual(model.predict(x).tobytes(),expected)
                            active=x.dtype==np.float32 and x.flags.c_contiguous
                            self.assertEqual(cnt['blocks'],int(active))
                            if active and ix==(0,1,0,1):
                                self.assertEqual(cnt['nonadjacent'],2)
                        self.assertEqual(x.tobytes(),a)
                        self.assertEqual(weights,[z.tobytes() for m,s,b,v in heads for z in (m,s,v)])
