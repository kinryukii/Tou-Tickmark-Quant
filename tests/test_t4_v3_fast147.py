from contextlib import ExitStack
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor as H
from tickmark import t4_v3_fast147 as late,t4_v3_fast145 as child,t4_v3_fast93 as root

class Binding(unittest.TestCase):
    def test_first_origin_and_hot_update(self):
        rng=np.random.default_rng(147)
        x=rng.normal(size=(38881,14))
        y=x[:,0]*.4+x[:,1]+rng.normal(size=len(x))
        def train(x,y,d):
            return H(max_iter=6,max_leaf_nodes=3,early_stopping=False,random_state=44).fit(x[:,:d],y)
        original=late.two.intra._estimators
        base=root.grower.HistogramBuilder
        with threadpool_limits(limits=1):
            expected={d:train(x,y,d).predict(x[:,:d]).tobytes() for d in (5,14)}
            for k,order in [('intraday','CLR'),('intraday','RCL'),('intraday','CRL'),
                            ('pilot15','LR'),('pilot15','RL'),('intraday','L')]:
                with self.subTest(k=k,order=order),ExitStack() as stack:
                    stack.enter_context(late.temporary(late.two.intra,'_estimators',train))
                    counts={}
                    for j in order:
                        obj={'C':child,'L':late,'R':root}[j]
                        counts[j]=stack.enter_context(obj.enable(k))
                    for d in (5,14):
                        a=late.two.intra._estimators(x,y,d)
                        self.assertEqual(a.predict(x[:,:d]).tobytes(),expected[d])
                    active=[j for j in ('C','L') if counts.get(j,{}).get('children',0)>0]
                    self.assertEqual(active,[] if order=='L' else ['C'] if order=='RCL' else ['L'])
                self.assertIs(late.two.intra._estimators,original)
                self.assertIs(root.grower.HistogramBuilder,base)
