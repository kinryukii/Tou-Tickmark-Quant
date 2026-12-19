import unittest
import numpy as np
from io import BytesIO
from tickmark import t4_v3_family as family, t4_v3_scoring as score

def cases():
    k=8
    r=score.RULE
    x=np.zeros((k,10))
    x[:,0]=2*r['min_plans']
    x[:,1]=2*r['min_dates']
    x[:,[2,3,6,7]]=2
    x[1,4]=-r['max_fill_loss']
    x[2,6]=.5
    x[3,6]=0
    x[4,[2,3,6,7]]=0
    x[5,0]=r['min_plans']-2
    x[6,9]=np.nan
    rows=np.stack([x,x])
    rows[:,:,:2]*=.5
    rollout=rows.copy()
    rollout[0,7,7]=-1.
    flags=np.zeros((k,6),int)
    flags[:,:2]=600
    a=dict(paired=x,annual=rows,rolling=rollout,years=np.array([2019,2020]),
        window_end=np.array([300,363]),total=np.array(600),flags=flags,tail=np.zeros((k,3,2)),
        within_suite=x.copy(),model_only=x.copy(),
        stable_year=score.recurring(rows),stable_window=score.recurring(rollout))
    for key in ('abs_orders','abs_days','known','known_dates'):
        a[key]=np.zeros((k,3,10))
    for block in family.BLOCKS:
        a['valid_'+str(block)]=np.full(k,family.adj.B)
        a['se_'+str(block)]=np.full((k,8),.001)
        a['max_'+str(block)]=np.full(family.adj.B,2.)
    return a

class Thresholds(unittest.TestCase):
    def test_synchronized(self):
        u=family.Maximum()
        a=cases()
        u.consume(a)
        with self.assertRaises(ValueError):u.finish(2)
        n=family.adj.B
        a['max_10'][:n//2]=np.nan
        a['max_20'][:n//2+1]=np.nan
        a['max_5'][:]=4.
        u.consume(a)
        m=u.finish(2)
        self.assertEqual(m[5],dict(critical=4.,common=n))
        self.assertEqual(m[10],dict(critical=2.,common=n//2))
        self.assertIsNone(m[20]['critical'])
        a['max_5'][0]=-1
        with self.assertRaises(ValueError):u.consume(a)
    def test_grades(self):
        a=cases()
        u=family.Maximum()
        u.consume(a)
        m=u.finish(1)
        g,b=family.grade(a,m)
        self.assertEqual(''.join(g),'SABCDNNA')
        self.assertFalse(b[10]['passed'][1])
        a['valid_10'][0]=family.MINIMUM-1
        self.assertEqual(family.grade(a,m)[0][0],'A')
        a['valid_10'][0]=family.MINIMUM
        self.assertEqual(family.grade(a,m)[0][0],'S')
        m[10]=dict(common=0,critical=None)
        self.assertEqual(family.grade(a,m)[0][0],'A')
    def test_archive(self):
        def load(a):
            blob=BytesIO()
            np.savez_compressed(blob,**a)
            blob.seek(0)
            with np.load(blob,allow_pickle=False) as z:
                return family.validate(z,8,600,250)
        a=cases()
        load(a)
        for key,index in [('flags',(0,0)),('stable_year',(0,2)),('annual',(0,0,1)),('known_dates',(0,0,0))]:
            a=cases()
            a[key][index]+=1
            with self.assertRaises(ValueError):
                load(a)
        a=cases()
        a['years'][-1]=int(family.w.END[:4])
        with self.assertRaises(ValueError):
            load(a)
    def test_empty_actual_schema(self):
        class Meter: pass
        p=score.Panel([2021,2022],[],2,False)
        z=p.finish(dict(tailcheck=dict(accepted=False)),Meter())
        b=BytesIO()
        np.savez_compressed(b,**z)
        b.seek(0)
        with np.load(b,allow_pickle=False) as x:
            c=family.validate(x,2,0,0)
            m=family.Maximum()
            m.consume(x)
            self.assertEqual(''.join(family.grade(c,m.finish(1))[0]),'NN')
