import unittest
import numpy as np
from tickmark import t4_tech_r31 as fast

pair=fast.pair


class PairedWeights(unittest.TestCase):
    def test_equal_nearly_equal_partial_and_empty(self):
        rng=np.random.default_rng(316)
        for n in (1,135,4097):
            x=rng.standard_normal((n,6))
            w=np.repeat(rng.uniform(0.,1.,(n,1)),2,axis=1)
            y=rng.standard_normal((n,4))
            s=np.ones(n,np.int8)
            axis=pair._Basis(np.zeros(6),np.ones(6))
            changed=w.copy()
            changed[0,1]=np.nextafter(w[0,1],np.inf)
            q=w.copy()
            z=y.copy()
            q[::3,1]=0
            q[::9,0]=0
            z[::3,3]=np.nan
            def batches():
                for weights,labels in ((w,y),(changed,y),(q,z),(w[::-1],y[::-1])):
                    yield x,labels,weights,s
            old=pair._stats(batches,axis)
            with fast.enabled(True):
                new=pair._stats(batches,axis)
            self.assertIsNot(new[0].gram,new[1].gram)
            for a,b in zip(old,new,strict=True):
                self.assertEqual(a.gram.tobytes(),b.gram.tobytes())
                self.assertEqual(a.cross.tobytes(),b.cross.tobytes())
                self.assertEqual(np.float64(a.square).tobytes(),np.float64(b.square).tobytes())

    def test_invalid_weights_and_missing_head(self):
        axis=pair._Basis(np.zeros(6),np.ones(6))
        for w,exception in ((np.full((37,2),-1.),ValueError),(np.ones((37,2))*[0,1],pair.MissingTargets)):
            with self.assertRaises(exception):
                fast.stats(lambda:iter([(np.ones((37,6)),np.zeros((37,4)),w,np.ones(37,int))]),axis)
