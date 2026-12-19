"""Packing must be lossless even for signed zeros and nonsymmetric matrices."""
from io import BytesIO
import unittest
from unittest.mock import patch
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from tickmark import t4_tech_r26 as r


class Buffers(unittest.TestCase):
    def test_roundtrip(self):
        rng=np.random.default_rng(9481)
        array=rng.normal(size=(221,221))
        gram=array.T@array
        flag=gram.copy()
        flag[0,1]=-0.
        flag[1,0]=0.
        a=np.asfortranarray(rng.normal(size=(200,38)))
        x=[a,gram,flag,gram,a.astype(np.float32),a[::-1],np.zeros(0,np.uint64),
           np.array([0.,-0.,np.inf,np.nan]),np.array([True,False])]
        with patch.object(r,'BLOCK',1536):
            _,table,_=r.parts(x)
            self.assertEqual([s for _,n,s in table if s],[221])
            stored=r.encode(x)
            y=r.decode(*stored)
        self.assertTrue(y[0].flags.f_contiguous)
        self.assertIs(y[1],y[3])
        self.assertTrue(y[1].flags.writeable)
        for original,again in zip(x,y,strict=True):
            self.assertEqual(original.shape,again.shape)
            self.assertEqual(original.dtype,again.dtype)
            self.assertEqual(original.tobytes(),again.tobytes())
        with self.assertRaises(ValueError):
            r.decode(*stored[:-1],bytes(32))
        self.assertIsNone(r.decode(*r.encode(None)))

    def test_structured_arrays(self):
        dt=np.dtype(dict(names=['a','b'],formats=['<i2','<f8'],offsets=[0,8],itemsize=16))
        x=np.zeros(3,dt)
        y=x.copy()
        y.view('u1')[5]=195
        self.assertEqual(r.canonical(x),r.canonical(y))
        y['b'][0]=-0.
        self.assertNotEqual(r.canonical(x),r.canonical(y))

    def test_tree_state(self):
        rng=np.random.default_rng(98)
        x=rng.normal(size=(785,15)).astype('f')
        tree=ExtraTreesRegressor(random_state=99,max_depth=6,n_estimators=13,min_samples_leaf=16,n_jobs=1).fit(x,rng.normal(size=len(x)))
        self.assertEqual(r.retained(r.joblib,tree)[1],r.retained(r.Packed,tree)[1])
        target=BytesIO()
        previous=r.run.joblib
        with r.enabled(True):
            r.run.joblib.dump(tree,target,protocol=5,compress=('zlib',2))
        self.assertIs(r.run.joblib,previous)
        target.seek(0)
        restored=r.joblib.load(target)
        self.assertEqual(tree.predict(x).tobytes(),restored.predict(x).tobytes())
