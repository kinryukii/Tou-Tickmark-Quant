"""T4 archived forecast alignment, no historical data required."""
import unittest
from types import SimpleNamespace
import numpy as np
from tickmark import t4_v3_archived as arc, t4_v3_rowindex as index,t4_v3_clockproof as clock

class Archived(unittest.TestCase):
    def test_strips(self):
        days=np.repeat([0,3,7,8,16,27],[1,99,12,188,5,2])
        slices=list(arc.strips(days,33))
        self.assertTrue(np.array_equal(np.concatenate([days[x] for x in slices]),days))
        self.assertTrue(all(x.stop==len(days) or days[x.stop-1]<days[x.stop] for x in slices))
        self.assertEqual(list(arc.strips(np.array([]))),[])
        with self.assertRaises(ValueError):
            list(arc.strips(days[::-1]))

    def test_flags_and_bounds(self):
        meta=dict(row=np.array([10,11]),day=np.array([31,32]),width=np.array([175,355]))
        bk=SimpleNamespace(meta=meta)
        rows=np.arange(2)
        reason=np.arange(8,dtype='i1').reshape(2,2,2,1)
        rec=dict(row=meta['row'].copy(),day=meta['day'].copy(),start=np.where(reason==6,-1,0).astype('i2'),reason=reason)
        self.assertEqual(list(arc.FLAGS[reason].ravel()),[1,2,3,3,3,3,5,3])
        arc.validate(bk,rec,rows,1)
        rec['start'][reason==6]=1
        with self.assertRaises(ValueError):
            arc.validate(bk,rec,rows,1)
        rec['start'][reason==6]=-1
        rec['start'][0,0,1,0]=175
        with self.assertRaises(ValueError):
            arc.validate(bk,rec,rows,1)
        rec['start'][0,0,1,0]=174
        rec['row'][0]=11
        with self.assertRaises(ValueError):
            arc.validate(bk,rec,rows,1)

    def test_exact_replay(self):
        rng=np.random.default_rng(1741)
        width=np.where(np.arange(13)%2,175,355).astype('i2')
        raw=rng.uniform(5,6,size=(len(width),390,5))
        raw[:,:,4]=rng.choice([0,1,30,990,3500,300000],size=raw.shape[:2])
        raw[width==175,210:]=np.nan
        raw[2,30:32]=np.nan
        for k in (1,7,30,116):
            slots=rng.integers(-1,width[:,None],size=(len(width),k),dtype='i2')
            slots[::3]=-1
            slots[1::3]=0
            slots[2::4,-1]=width[2::4]-1
            for qty in (*arc.w.SHARES,3):
                for side in (0,1):
                    a=clock.replay(raw,width,slots,qty,side)
                    b=index.replay(raw,width,slots,qty,side)
                    np.testing.assert_array_equal(a,b)
        for bad in (-2,175):
            slots[1,0]=bad
            with self.assertRaises(ValueError):
                index.map_rows(width,slots)

if __name__=='__main__':
    unittest.main()
