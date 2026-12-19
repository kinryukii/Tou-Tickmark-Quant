import unittest
from unittest.mock import patch
import numpy as np
from tickmark import t4_v3_fast97 as trial

class Predictor:
    def __init__(self,n):
        self.n=n
        self.calls=0
    def predict(self,x,asset):
        self.calls+=1
        return x[:,:4].astype('d')+asset[:,None]+self.n

def models():
    a,b=Predictor(1),Predictor(2)
    return dict(r1_ridge=a,r1_hist_gbdt=b,r1_fusion=(a,b))

class Teachers(unittest.TestCase):
    def test_fusion(self):
        rng=np.random.default_rng(97)
        blocks=[(rng.normal(size=(n,14)).astype('f'),rng.integers(1,100,size=n)) for n in (1,32768,99,17)]
        count=dict(reused=0,other=0)
        m=models()
        wrapped=trial.shadow(m,count)
        for name in trial.PAIR:
            for x,s in blocks:
                y=wrapped[name].predict(x,s)
                y.fill(0)
        for index,(x,s) in enumerate(blocks):
            z=x.copy()
            ids=s.copy()
            if index==2:z[0,0]+=1
            if index==3:ids[0]+=1
            old=trial.four.signal(m['r1_fusion'],z,ids,None,False)
            new=trial.four.signal(wrapped['r1_fusion'],z.copy(),ids.copy(),None,False)
            self.assertTrue(old.tobytes()==new.tobytes())
        self.assertEqual(count['reused'],65538)
        self.assertEqual(count['other'],4)
        self.assertEqual(m['r1_ridge'].calls,10)
        self.assertIs(trial.shadow(dict(m,r1_fusion=None),count).get('r1_ridge'),m['r1_ridge'])

    def test_pressure_and_stage(self):
        m=models()
        a=np.zeros((7,14),'f')
        s=np.arange(7)
        t=dict(reused=0,other=0)
        with patch.object(trial,'LIMIT',100):
            new=trial.shadow(m,t)
            for key in trial.PAIR:new[key].predict(a,s)
            for obj in new['r1_fusion']:obj.predict(a,s)
        self.assertEqual(t,dict(reused=0,other=2))
        base=trial.four.forecast
        def sample(rule,book,tape,side,methods,keys,first):
            return methods
        with patch.object(trial.four,'forecast',sample),trial.enable('denseforest'):
            rule=dict(paired=False,sequence=False)
            self.assertIs(trial.four.forecast(rule,None,None,1,m,list(m),False),m)
            self.assertIsNot(trial.four.forecast(rule,None,None,1,m,list(m),True),m)
        self.assertIs(base,trial.four.forecast)
