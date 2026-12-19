import unittest
from types import SimpleNamespace
import numpy as np
from tickmark import t4_v3_sides as sd, t4_v3_history as h, t4_v3_features as f, t4_v3_learning as learn
from tickmark.t4_research_ten_hooks import temporary

def block(start,different):
    rng=np.random.default_rng(start+913)
    day=np.arange(start,start+12,dtype='i2')
    n=len(day)
    count=len(f.SIZES)
    b=f.Block(day=day,ids=day.astype('i8'),width=np.full(n,175,'i2'),raw=None,
        daily=rng.normal(size=(n,f.D)),minute=rng.normal(size=(n,355,f.M-f.Q)).astype('f'),
        info=rng.normal(size=(n,count,355,5)).astype('f'),schedule=None,fallback=None)
    target=rng.normal(size=(n,count,2,79,2))
    target[1,2,:,:7:3,0]=np.nan
    if different:
        target[4,3,0,0,0]=np.nan
        target[5,0,1,:,0]=np.nan
    b.target=lambda ix:target
    return b

class Proof(unittest.TestCase):
    def test_original_and_independent_votes(self):
        b=block(12,True)
        counts=dict(separate=0,buy_only=0,sell_only=0)
        with self.assertRaisesRegex(ValueError,'Direction-dependent'):
            b.samples()
        left,right=sd.split(b,counts)
        self.assertEqual(counts['sell_only'],1)
        self.assertGreater(counts['buy_only'],0)
        for side,d in enumerate((left,right)):
            x,y,w,i,q,u=d.samples()
            self.assertTrue(np.isfinite(y).all())
            self.assertTrue(np.all(y[:,0]==y[:,1]))
            votes=np.zeros((12,len(f.SIZES)))
            np.add.at(votes,(i,q),w)
            ref=np.ones_like(votes)
            if side:ref[5,0]=0
            np.testing.assert_allclose(votes,ref)
            self.assertEqual(int(np.sum((i==4)&(q==3)&(u==0))),side)
            t=f.compact.anchors(b.day,b.width)
            j=[np.flatnonzero(t[r]==v)[0] for r,v in zip(i,u)]
            raw=b.target(None)
            j=np.array(j)*3
            np.testing.assert_array_equal(y[:,side],raw[i,q,side,j+2,0]-raw[i,q,side,j,0])
    def test_two_independent_histories_and_nested_stability(self):
        bk=SimpleNamespace(day0=0,folds=lambda:[12,24,36])
        histories=[h.History(bk),h.History(bk)]
        separate=[None,None]
        joint=None
        original=learn.fit
        prior_class=h.History
        with sd.directional(12) as fields:
            joint_hist=h.History(bk)
            for i in (0,12,24):
                b=block(i,i==12)
                received=[]
                joint_hist.ingest([b],i,i+12,consume=lambda x:received.append(x is b))
                self.assertEqual(received,[True])
                model,joint,n,note=learn.fit(joint_hist,joint)
                for side,ref in enumerate(histories):
                    target=b.target(None)
                    only=np.repeat(target[:,:,side:side+1],2,axis=2)
                    with temporary(b,'target',lambda ix:only):
                        ref.ingest([b],i,i+12)
                    other,separate[side],m,notes=original(ref,separate[side])
                    self.assertEqual(n,m)
                    for k,w in model['coef'].items():
                        np.testing.assert_allclose(w[:,side],other['coef'][k][:,side],atol=1e-11,rtol=1e-11)
                    for a,c in zip(model['trees'][side],other['trees'][side]):
                        z=np.ascontiguousarray(b.daily[:,learn.DAILY],dtype='f')
                        np.testing.assert_allclose(a.predict(z),c.predict(z),atol=1e-10,rtol=1e-10)
                    if i:
                        np.testing.assert_array_equal(model['selection']['orders'][side],other['selection']['orders'][side])
                        self.assertEqual(note['by_side'][sd.w.SIDES[side]]['rows'],notes['rows'])
            self.assertEqual(fields['separate'],1)
            self.assertEqual(fields['separate_folds'],2)
        self.assertIs(learn.fit,original)
        self.assertIs(h.History,prior_class)
    def test_scope_restored_on_error(self):
        before=(h.History,learn.fit,learn.SIDE)
        with self.assertRaises(ValueError),sd.directional(5):
            b=block(0,False)
            hist=h.History(SimpleNamespace(day0=0,folds=lambda:[12]))
            hist.ingest([b],0,12)
        self.assertEqual(before,(h.History,learn.fit,learn.SIDE))
