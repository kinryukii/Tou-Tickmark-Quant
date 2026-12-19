"""Synthetic invariants for V3 feature and size kernels. No market or account access."""
import unittest
import numpy as np
from tickmark import t4_v3_features as f,t4_v3_factor as kernel,t4_v3_matrix as mat

class TestExtension(unittest.TestCase):
    def test_release(self):
        rng=np.random.default_rng(1741)
        x=rng.uniform(100.,102.,(2,390,5))
        x[:,:,1]=103.
        x[:,:,2]=98.
        x[:,:,4]=1000.
        width=np.array([355,175])
        control=rng.normal(size=(4,2,355))
        initial=f.extended(x,width,control)
        self.assertTrue(np.isnan(initial[1,175:]).all())
        self.assertAlmostEqual(initial[0,0,2],x[0,27,3]/x[0,0,0]-1.)
        for j in (0,2,10,174,290):
            y=x.copy()
            y[:,28+j:]=np.nan
            c=control.copy()
            c[:,:,j+1:]=np.nan
            changed=f.extended(y,width,c)
            np.testing.assert_array_equal(initial[:,:j+1],changed[:,:j+1])
        x[0,27,4]=0
        missing=f.extended(x,width,control)
        self.assertTrue(np.isnan(missing[0,0,2]))
        live=np.zeros((2,355,9))
        expected=f.minute(live,width,missing)
        self.assertTrue(np.isfinite(expected).all())
        self.assertEqual(expected[0,0,0],29)
        self.assertEqual(expected[1,174,1],0)
        self.assertEqual(expected[0,0,f.BASE+len(f.EXTRA)+2],1)

    def test_layout(self):
        b=np.arange(68.).reshape(2,34)
        raw,adj=np.arange(64.).reshape(2,32)+1000,np.arange(64.).reshape(2,32)+2000
        x=f.encode(b,raw,adj)
        np.testing.assert_array_equal(x[:,f.ADAPTED],adj)
        np.testing.assert_array_equal(x[:,f.CLOSE],raw)
        np.testing.assert_array_equal(x[:,34:61],adj[:,f.daily.EXTRA])
        for k,n in enumerate([0,8,16,26,34]):
            self.assertEqual(len(f.design('F'+str(k))),26+n)
        ix=f.local(f.OWNERS)
        self.assertEqual(len(set(ix)),96)
        self.assertEqual(set(ix),set(f.columns()['F11']))
        self.assertEqual(len(f.design('F12')),96+f.M)

    def test_two_month_batch(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        widths=np.array([355,175,355],'i2')
        common=object()
        source=object.__new__(f.Source)
        source.common=common
        source.m=SimpleNamespace()
        a=np.arange(3)
        bank=SimpleNamespace(common=common,meta=dict(width=widths,day=a,daily=np.zeros((3,34))),
            full=dict(sample_id=a),raw=lambda ids:np.full((3,390,5),100.),
            load=lambda ids,fields:dict(live=np.zeros((3,355,9))),
            parts=lambda ids:((0,a[:1],a[:1]),(1,a[1:],a[1:])))
        source.month=lambda j:(a,a,a,np.zeros((3,32)),np.zeros((3,32)),None,np.zeros((3,20)))
        source.controls=lambda bk,ids:np.zeros((4,3,355))
        def mock_history(vol,prev,sizes,width):
            self.assertEqual(len(prev),len(width))
            y=np.broadcast_to(width[:,None,None],(len(width),len(sizes),355))
            return y[:,:,:,None],y
        with patch.object(f.compact,'history',side_effect=mock_history):
            b=source.block(bank,a)
        np.testing.assert_array_equal(b.schedule[:,0,0],widths)

    def test_grouped(self):
        rng=np.random.default_rng(88)
        d=rng.normal(size=(19,f.D))
        d[:,4]=1
        owner=np.repeat(np.arange(len(d)),rng.integers(0,100,len(d)))
        x=rng.normal(size=(len(owner),f.M)).astype('f')
        y=rng.normal(size=(len(owner),2))
        w=rng.uniform(.0001,.3,len(owner))
        g,h=[kernel.gram(x,d,y,w,owner,fast=flag) for flag in (True,False)]
        np.testing.assert_allclose(g,h,rtol=1e-11,atol=1e-11)
        b=kernel.linear(g,f.design('F12'))
        np.testing.assert_allclose(b,kernel.linear(h,f.design('F12')),rtol=1e-10,atol=1e-10)
        for side in range(2):
            direct=mat.fit(mat.weighted(np.column_stack((x,d[owner]))[:,f.design('F12')],y[:,side],w))
            np.testing.assert_allclose(direct[:,0],b[np.r_[0,f.design('F12')+1],side],rtol=1e-10,atol=1e-10)

    def test_accelerated_prediction(self):
        rng=np.random.default_rng(1741)
        n=3
        b=f.Block(None,None,np.array([355,175,355]),None,rng.normal(size=(n,f.D)),
            rng.normal(size=(n,355,f.M-f.Q)).astype('f'),
            rng.normal(size=(n,len(f.SIZES),355,f.Q-1)).astype('f'),None,None)
        beta=rng.normal(size=(kernel.WIDTH-2,8))
        u,v=[kernel.scores(b,beta,[0,f.MAIN,7],fast=flag) for flag in (True,False)]
        np.testing.assert_allclose(u,v,rtol=1e-10,atol=1e-10)
        u[:,:,:,1]=-1
        v[:,:,:,1]=-1
        chosen=kernel.decide(u,b.width)
        np.testing.assert_array_equal(chosen,kernel.decide(v,b.width))
        np.testing.assert_array_equal(chosen[:,:,1],np.repeat(b.width[:,None]-1,3,axis=1))
        np.testing.assert_allclose(kernel.picked(u,chosen),kernel.picked(v,chosen),atol=1e-10)

if __name__=='__main__':
    unittest.main()
