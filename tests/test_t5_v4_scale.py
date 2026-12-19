import unittest

import numpy as np

from tickmark.t5_v4_scale import lagged_factor, rescale


class ScaleChecks(unittest.TestCase):
    def test_completed_days_only(self):
        past=[(i,10,.4,i) for i in range(20)]
        self.assertEqual(lagged_factor(past,20),10)
        self.assertIsNone(lagged_factor(past,19))
        self.assertIsNone(lagged_factor(past,64))
        self.assertIsNone(lagged_factor(past[1:]+[(20,20,.4,20)],21))
        self.assertIsNone(lagged_factor(past[1:]+[(20,10,1.4,20)],21))
        self.assertEqual(lagged_factor(past+[(20,12,.1,20),(21,12,.1,21)],20),10)

    def test_price_only_and_no_day_end_gate(self):
        for last in (0,1000):
            bars=np.array([[100.,101,99,100,55],[100,100,100,last,65]])
            raw=bars,np.zeros(2),'evidence',{0:(.002,1000.,'')}
            data=rescale(raw,1000,10)
            self.assertEqual(data[0][0,0],1000)
            self.assertEqual(data[3][0],(.002,10000.,''))
            np.testing.assert_array_equal(data[0][:,4],bars[:,4])
            self.assertIsNone(rescale(raw,500,10))
            self.assertIsNone(rescale(raw,1000,None))
