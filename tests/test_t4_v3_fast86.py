import unittest
import numpy as np
from tickmark import t4_v3_fast85 as base,t4_v3_fast86 as fast,t4_tech_geometry as geo,t4_sector_models as models

class Scores(unittest.TestCase):
    def test_reduction_order(self):
        _,ops,f=fast.library()
        r=np.random.default_rng(861)
        for n in range(4,17):
            for k in range(40):
                cross=r.normal(size=(42,3))*10.**(k%13-6)
                cols=np.stack([r.permutation(42)[:n] for _ in range(16)]).astype(np.intp)
                mat=r.normal(size=(16,n,n))
                x=cross[cols,2]
                z=np.vecdot(x,(mat@x[:,:,None])[:,:,0])
                out=np.empty(16)
                self.assertEqual(f(*ops[-2:],cross.ctypes.data,42,cols.ctypes.data,16,n,mat.ctypes.data,out.ctypes.data),0)
                if z.tobytes()!=out.tobytes():
                    self.fail('Different DOT/GEMV '+str((n,k,np.max(np.abs(z-out)))))
    def test_ambiguous_group(self):
        r=np.random.default_rng(862)
        with base.enable('backward'):
            reference=base.pruning.Group.prime_subsets
            with fast.enable('backward') as counts:
                for n in range(4,17):
                    for j in range(30):
                        x=r.normal(size=(1+j%22,40))
                        gram=x.T@x
                        if j%7==0:gram=np.eye(40)
                        if j%11==0:gram[:,0]=gram[0,:]=0
                        state=models._Stats(gram,r.normal(size=(40,3)),float(j))
                        keys=r.permutation(40)[:n+1].tolist()
                        a=[keys[:i]+keys[i+1:] for i in range(1,n+1)]
                        b=a.copy()
                        p=base.pruning.Group(state,geo.Geometry(gram),None)
                        q=base.pruning.Group(state,geo.Geometry(gram),None)
                        reference(p,a)
                        q.prime_subsets(b)
                        self.assertEqual(a,b)
                        for k,u in p.geometry._inverses.items():
                            self.assertEqual(u.tobytes(),q.geometry._inverses[k].tobytes())
                            for h,z in zip(p.geometry.spectral[k],q.geometry.spectral[k],strict=True):
                                self.assertEqual(h.tobytes(),z.tobytes())
                self.assertGreater(counts['scored'],0)
                self.assertGreater(counts['ties'],0)
