import unittest
import numpy as np
from tickmark import t4_v3_fast105 as fast

class SequenceCoverage(unittest.TestCase):
    def test_selected_minutes_only(self):
        rng=np.random.default_rng(778)
        old=fast.suite.channels
        with fast.enable('candidates') as counts:
            for n in (1,14,128,129):
                raw=rng.uniform(10,300,size=(n,390,5))
                raw[:,:,4]=rng.integers(0,1000000,size=raw.shape[:2])
                raw[:,100:171]=np.nan
                anchors=np.broadcast_to(np.array([0,1,7,21,70,171,197,348,360],dtype='i2'),(n,9))
                for side in range(2):
                    for m in (1,128,3003,8192):
                        i=rng.integers(n,size=m)
                        j=rng.integers(9,size=m)
                        expected=old(raw,anchors,i,j,side)
                        actual=fast.suite.channels(raw,anchors,i,j,side)
                        self.assertEqual(expected.strides,actual.strides)
                        self.assertEqual(expected.tobytes(),actual.tobytes())
            bad=np.zeros((1,1),dtype=np.int16)
            idx=np.zeros(512,dtype=np.intp)
            for x in (-1,361):
                bad[0,0]=x
                with self.assertRaisesRegex(ValueError,'Unpublished'):
                    fast.suite.channels(raw[:1],bad,idx,idx,0)
            bad[0,0]=90
            with self.assertRaisesRegex(ValueError,'Bad sequence'):
                fast.suite.channels(raw[:1],bad,idx,idx,0)
            self.assertLess(counts['unique'],counts['minutes'])
            self.assertGreater(counts['fallback'],0)
