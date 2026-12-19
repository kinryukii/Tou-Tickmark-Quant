import unittest
from types import SimpleNamespace
import numpy as np
from tickmark import t4_v3_scheduleonly as opt,t4_v3_evidence as ev,t4_v3_qty as qty

class Schedule(unittest.TestCase):
    def test_all_dynamic_sizes(self):
        rng=np.random.default_rng(184)
        h=rng.choice([0.,1.,99.,103.,2000.,np.nan],size=(100,355))
        h[0]=np.nan
        prev=rng.integers(0,len(h),size=(9,20),dtype='i4')
        prev[0]=0
        ids=np.arange(9)
        common=object()
        src=opt.Windows(common)
        src.month=lambda j:(h,prev)
        old=ev.Windows(common)
        old.month=src.month
        bk=SimpleNamespace(meta={'day':ids,'width':np.where(ids%2,175,355)},
            raw=lambda rows:None,common=common,parts=lambda rows:[(1,np.arange(len(rows)),rows)])
        ref=qty.Capacity(old,bk,old.block(bk,ids))
        with opt.enable():
            data=src.block(bk,ids)
            only=opt.cost.qty.Capacity(src,bk,data)
            self.assertEqual(only.info.nbytes,0)
            for q in [*opt.f.SIZES,7,8,16,223,33,35,71,520,815,976,850,12,480,205,33]:
                qs=np.full(len(ids),q,dtype='i4')
                i,j=only.index(ids,qs),ref.index(ids,qs)
                np.testing.assert_array_equal(only.schedule[i],ref.schedule[j])
            self.assertGreater(only.n,24*len(ids))
        self.assertIs(opt.cost.qty,qty)
        self.assertIs(ev.Windows,old.__class__)
