"""Compare every cost, date, flag and reference in the deployed OOF paths."""
from types import SimpleNamespace
from contextlib import ExitStack
import unittest
import numpy as np
from tickmark import t4_v3_accelerated_review as speed,t4_v3_evidence as evidence
from tickmark import t4_v3_review as review,t4_v3_compare as compare,t4_v3 as v

class Deployed(unittest.TestCase):
    def test_development_arithmetic(self):
        rng=np.random.default_rng(1741)
        n=103
        h=rng.choice([0.,8.,52.,400.,1.e6,np.nan],(301,355))
        h[0]=np.nan
        prev=rng.integers(0,len(h),size=(n,20),dtype='i4')
        prev[::10]=0
        width=np.where(np.arange(n)%3==1,175,355).astype('i2')
        ids=np.arange(n)
        x=rng.uniform(50.,52.,size=(n,390,5))
        x[:,:,4]=rng.choice([0.,1.,100.,10000.],(n,390))
        x[width==175,210:]=np.nan
        x[5,31:36]=np.nan
        src=evidence.Windows(object())
        src.month=lambda month:(h,prev)
        def parts(i):
            for z in (0,1):
                mask=np.flatnonzero(i%2==z)
                if len(mask):
                    yield z,mask,i[mask]
        bk=SimpleNamespace(common=src.common,meta=dict(day=ids//4,width=width),parts=parts,raw=lambda i:x[i])
        shape=(n,len(review.f.SIZES),2,28)
        saved=dict(start=rng.integers(0,width[:,None,None,None],shape,dtype='i2'),
                   reason=rng.integers(0,3,shape,dtype='i1'))
        saved['start'][::7]=0
        results={}
        proof=review.settings()
        selected={k:compare.verify(k) for k in ('firstslotscheck','rowindexcheck')}
        for fast in (False,True):
            def capture(q,s):
                def add(*arr):
                    if not fast:
                        results[q,s]=arr
                    else:
                        for a,b in zip(arr,results[q,s],strict=True):
                            np.testing.assert_array_equal(a,b)
                return SimpleNamespace(add=add)
            panels={(q,s):capture(q,s) for q in v.SHARES for s in (0,1)}
            with ExitStack() as stack:
                if fast:
                    speed.apply(stack,selected)
                review.size_fold(bk,src,ids,ids[ids%5!=2],saved,panels,proof)
        self.assertEqual(len(results),16)

if __name__=='__main__':
    unittest.main()
