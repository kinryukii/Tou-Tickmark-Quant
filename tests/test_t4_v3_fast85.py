import unittest
import numpy as np
from tickmark import t4_v3_fast85 as fast,t4_tech_geometry as geo,t4_sector_models as models

class Subsets(unittest.TestCase):
    def test_subset_cache_and_winner(self):
        rng=np.random.default_rng(85)
        original=fast.pruning.Group.prime_subsets
        with fast.enable('backward') as counts:
            for n in range(3,17):
                for mode in range(48):
                    rows=1+mode%22
                    x=rng.normal(size=(rows,32))
                    if mode%5==0:x[:,4:8]=0
                    g=x.T@x
                    if mode%8==0:g=np.eye(32)
                    if mode%11==0:g=np.zeros_like(g)
                    if mode%12==0:g=np.round(g,3)
                    if mode%23==0:g=np.asfortranarray(g)
                    state=models._Stats(g,rng.normal(size=(32,3)),float(mode))
                    idx=rng.permutation(32)[:n+1].tolist()
                    a=[idx[:j]+idx[j+1:] for j in range(1,n+1)]
                    b=a.copy()
                    r=fast.pruning.Group(state,geo.Geometry(g),None)
                    s=fast.pruning.Group(state,geo.Geometry(g),None)
                    original(r,a)
                    s.prime_subsets(b)
                    self.assertEqual(a,b)
                    self.assertEqual(r.geometry._inverses.keys(),s.geometry._inverses.keys())
                    for key,value in r.geometry._inverses.items():
                        if value.tobytes()!=s.geometry._inverses[key].tobytes():
                            self.fail(f'changed subset inverse n={n} mode={mode}')
                        for p,q in zip(r.geometry.spectral[key],s.geometry.spectral[key],strict=True):
                            if p.tobytes()!=q.tobytes():
                                self.fail(f'changed spectrum n={n} mode={mode}')
            self.assertTrue(all(counts.values()),counts)
