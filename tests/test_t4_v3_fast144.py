import unittest
import numpy as np
from tickmark import t4_v3_fast144 as opt

class LowerBound(unittest.TestCase):
    def test_endpoints_and_short_tails(self):
        rng=np.random.default_rng(144)
        f=opt.library()
        for n in (1,15,16,17,29,32,1151,4096,65539):
            for m in (0,1,4,15,16,17,127,128,194,253,254):
                c=np.sort(rng.standard_normal(m))
                x=rng.standard_normal(n)
                edge=np.r_[np.nan,np.inf,-np.inf,-0.,0.,c,np.nextafter(c,np.inf),np.nextafter(c,-np.inf)]
                x[:len(edge)]=edge[:n]
                expected=np.searchsorted(c,x,side='left').astype('u1')
                expected[np.isnan(x)]=255
                actual=np.zeros(n,dtype='u1')
                self.assertEqual(f(n,x,m,c,actual),0)
                self.assertEqual(actual.tobytes(),expected.tobytes(),(n,m))

    def test_sklearn_layout_and_fallback(self):
        rng=np.random.default_rng(1440)
        for n,d in ((600,2),(4097,5),(6790,9),(12113,14)):
            a=rng.normal(size=(n,d))
            a[:,0]=0.
            a[:,1]=rng.integers(0,10,n)
            a[1:48,1:3]=np.nan
            mapper=opt.binning._BinMapper(n_threads=1,random_state=2).fit(a)
            for x in (a,np.asfortranarray(a),a[::-1]):
                expected=mapper.transform(x)
                with opt.enable('intraday') as cnt:
                    result=mapper.transform(x)
                self.assertEqual(expected.tobytes(),result.tobytes())
                self.assertTrue(result.flags.f_contiguous)
                self.assertEqual(cnt['cells'],n*d if n>=4096 else 0)
                self.assertEqual(cnt['other'],int(n<4096))
