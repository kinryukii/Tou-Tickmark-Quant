"""Causality at gaps and boundaries, type and exact arithmetic of the fused window projection."""
import unittest
import numpy as np
from tickmark import t4_tech_r23 as fast


class Windows(unittest.TestCase):
    def test_exact_union(self):
        rng=np.random.default_rng(99)
        for starts in (np.array([2]),np.arange(150),np.arange(3,640,30),
                       np.array([1,2,45,200,205,299,329,360]),np.unique(rng.integers(0,20000,325))):
            at,idx=fast.union(starts)
            raw=np.arange(starts[-1]+31)[idx]
            self.assertTrue(np.array_equal(raw,np.unique(starts[:,None]+np.arange(30))))
            self.assertTrue(np.array_equal(raw[at[:,None]+np.arange(30)],starts[:,None]+np.arange(30)))

    def test_disjoint_gaps_and_bar_availability(self):
        with fast.temporary(fast.accel,'SOURCE',fast.SOURCE):
            if not (fast.accel.binary()[0]/'wide.dll').is_file():
                self.skipTest('Prepare t4_tech_r23 on this machine')
        rng=np.random.default_rng(4562)
        tape=np.exp(rng.normal(size=(23942,5)))
        tape[:,4]=rng.integers(0,10**8,size=len(tape))
        for n in (63,64,137,255,256,257,2048,8192,8193):
            for a in (np.ones(n,np.int64),rng.integers(0,len(tape)-29,n),np.arange(n)[::-1]//2):
                y=fast.expand(tape,a)
                expected=fast.old.expand(tape,a)
                self.assertEqual(y.shape,expected.shape)
                self.assertEqual(y.dtype,expected.dtype)
                self.assertEqual(y.tobytes(),expected.tobytes())
        anchors=np.tile(np.array([1,46,80,177]),17)
        y=fast.expand(tape,anchors)
        keep=np.unique(anchors[:,None]+np.arange(30))
        other=tape.copy()
        other[np.setdiff1d(np.arange(len(tape)),keep)]=np.nan
        with np.errstate(invalid='raise'):
            self.assertEqual(y.tobytes(),fast.expand(other,anchors).tobytes())
        for col in (0,4):
            altered=tape.copy()
            altered[1,col]=np.nan
            self.assertEqual(fast.expand(altered,anchors).tobytes(),fast.old.expand(altered,anchors).tobytes())
        anchors[1]=-1
        self.assertEqual(fast.expand(tape,anchors).tobytes(),fast.old.expand(tape,anchors).tobytes())


if __name__=='__main__':
    unittest.main()
