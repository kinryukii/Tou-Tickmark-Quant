"""Synthetic invariance checks. These tests do not open the economic sample."""
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tickmark import (t4_intraday as previous,t4_timing_models as tm,
                      t4_wide_bank as b,t4_wide_backward as backward,
                      t4_wide_context as context,t4_wide_two as two)


class WideWalk(unittest.TestCase):
    def test_wait_and_stop(self):
        rng=np.random.default_rng(24)
        for size in [2,9,144,324]:
            cols=np.arange(324)
            end=np.repeat(size-1,60)
            schedule=np.minimum(end[:,None],cols+rng.integers(0,9,(len(end),324)))
            values=rng.normal(size=schedule.shape)
            values[rng.random(size=schedule.shape)<.18]=np.nan
            values[1,:]=-1
            values[2,:]=np.nan
            values[3,:]=1
            stops=b.choose(values,schedule,end)[0]
            waits=b.choose(values,schedule,end,waits=True)
            two.valid_waits(waits,end)
            for j in range(len(end)):
                scores=values[j,:size]
                cap=schedule[j,:size]
                self.assertEqual(stops[j],previous.choose(scores,cap))
                np.testing.assert_array_equal(waits[j,:size],previous.teacher_paths(scores>=0,cap,np.isfinite(scores)))
            waits[2,0]=0
            with self.assertRaises(ValueError):
                two.valid_waits(waits,end)

    def test_visible_selection_only(self):
        shape=(20,2,len(context.MATCHED),2,2)
        obj=np.zeros(shape)
        obj[:,1,3,:,0]=2
        obj[:,1,4,:,0]=3
        obj[:,1,4,1,1]=-.006
        obj[:,0,0,:,0]=2
        self.assertEqual(context.choose_view([obj[:19]],1),('ridge_all34',19))
        self.assertEqual(context.choose_view([obj],1),(context.MATCHED[3],20))
        self.assertEqual(context.choose_view([obj],0),(context.MATCHED[0],20))

    def test_local_ranking(self):
        width=context.WIDTH
        gram=np.eye(width+36)
        coef=np.zeros(width+35)
        for i,j in context.PAIRS[-4:]:
            coef[width+1+j]=j
        old=dict(pred=dict(ridge_all34=coef),state=dict(matched=dict(gram=gram)))
        np.testing.assert_array_equal(context.local_columns(old),context.COLS['peer16'])
        np.testing.assert_array_equal(context.local_columns(None),context.COLS['local16'])
        self.assertEqual(len(context.local_columns(old)),width+16)

    def test_prior_teacher_alignment(self):
        m=dict(day=np.arange(60),row=100+np.arange(60))
        bk=SimpleNamespace(meta=m,dates=lambda l,r:np.arange(l,r),clocks=np.arange(60),cutoff=lambda i:i)
        from pathlib import Path
        e=SimpleNamespace(bk=bk,number=2,origin=60,origins=[30,50,60],result=Path('test'),
                        completed=[['30'],['50']])
        def staged(path,keys):
            a=int(path.name)
            d=np.arange(a,min(60,a+20))
            return dict(day=d,row=d+100,later=d)
        with patch.object(two.run,'read_output',staged):
            np.testing.assert_array_equal(two.previous(e,np.arange(40,60))['later'],np.arange(40,60))
            bk.clocks[59]=60
            with self.assertRaisesRegex(ValueError,'mature'):
                two.previous(e,np.arange(40,60))

    def test_streamed_states_identical(self):
        rng=np.random.default_rng(4251)
        with patch.object(backward,'TemporaryFile',lambda **_:BytesIO()):
            archive=backward.History(None)
        ref=[]
        bk=SimpleNamespace(clocks=np.array([10,20]),cutoff=lambda i:30,name=lambda i:str(i),
             ref=SimpleNamespace(calendar={str(i):('2020-01-01T14:30:00+00:00',) for i in range(2)}))
        for k,n in enumerate((6,4)):
            m=35
            v=rng.normal(size=(m,n,9)).astype('f')
            v[1:3,0,2]=np.nan
            paths=rng.normal(size=(m,2,2,1,n,2))
            paths[...,1]=rng.random(paths[...,1].shape)
            paths[1,0,:,:,2,1]=-1
            paths[2,1,:,:,:,0]=np.nan
            paths[0,:]=np.nan
            a=dict(idx=k*m+np.arange(m),day=np.full(m,k),width=np.full(m,n),live=v,paths=paths,
                   history=rng.random((m,2,n,5)).astype('f'),
                   schedule=np.minimum(n-1,np.arange(n)+rng.integers(0,4,(m,2,n))).astype(np.int16))
            archive.append(a)
            ref.append(b.make_block(bk,a,n))
        for start,only in [(0,False),(35,True)]:
            with self.subTest(start=start):
                expected=tm.fit(ref[start//35:],'2021-01-01T00:00:00+00:00',primary_only=only)
                measured=backward.induction(archive,start,only,lambda:None)
                tm.assert_same_fit(expected,measured)
                self.assertEqual(tm.actions(ref[-1],expected),tm.actions(ref[-1],measured))


if __name__=='__main__':
    unittest.main()
