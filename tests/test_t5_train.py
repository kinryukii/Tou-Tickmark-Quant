import unittest
from datetime import datetime,timezone,timedelta
import numpy as np
from tickmark import t5_train as runner, t5_train_data as d, t5_train_speed as speed

class T5Development(unittest.TestCase):
    def test_equal_groups(self):
        a=np.zeros(6,dtype=d.FIELDS)
        a['day']=[20240501]*4+[20240502]*2
        a['hold']=[4,4,4,7,7,7]
        w=runner.weight(a,np.arange(6))
        np.testing.assert_allclose(w,[1/12]*3+[1/4]*3)
    def test_purge(self):
        a=np.zeros(100,dtype=d.FIELDS)
        a['ready']=True
        for i in range(100):
            start=datetime(2020,1,1,15,tzinfo=timezone.utc)+timedelta(days=i)
            a['at'][i]=start.timestamp()
            a['day'][i]=int(start.strftime('%Y%m%d'))
            a['next_day'][i]=int((start+timedelta(days=1)).strftime('%Y%m%d'))
        a['hold']=np.arange(100)//4
        a['available_at']=a['at']+86400+18000
        a['available_at'][2]=a['at'][90]
        fs=runner.folds(a,a['day'])
        self.assertTrue(len(fs)>2)
        tr,va=runner.ids(a,fs[0])
        self.assertNotIn(2,tr)
        self.assertGreaterEqual(len(tr),30)
        self.assertFalse(set(a['hold'][tr])&set(a['hold'][va]))
        a['at'][va[0]]=a['available_at'][tr[-1]]
        with self.assertRaises(ValueError):
            runner.ids(a,fs[0])
    def test_dates(self):
        for value in ('2026-01-01T13:30:00+00:00','2025-05-15T20:00:00'):
            with self.assertRaises(ValueError):
                d.stamp(value)
    def test_fixed_b(self):
        m=2.*np.arange(5)[None,:]
        v=25.*np.arange(5)[None,:]**2
        np.testing.assert_array_equal(speed.fixed(m,v,runner.plan.BS,1),np.arange(5)[None,:])
        self.assertEqual(speed.fixed(m*0,v*0,[.002],1)[0,0],4)
    def test_synthetic_model(self):
        a=np.zeros(60,dtype=d.FIELDS)
        a['ready']=True
        a['at']=np.arange(60)*86400+1580000000
        a['day']=[int(datetime.fromtimestamp(s,timezone.utc).strftime('%Y%m%d')) for s in a['at']]
        a['hold']=np.arange(60)
        a['next_day']=np.r_[a['day'][1:],20200430]
        a['Y']=np.random.default_rng(47).normal(size=(60,5))
        f=runner.folds(a,a['day'])[0]
        # Exercise the publishing path entirely in memory.
        from unittest.mock import patch
        from io import BytesIO
        class Buffer(BytesIO):
            def write_bytes(self,content):
                return self.write(content)
        paths={k:Buffer() for k in ('model.pkl','scores.npy','receipt.json')}
        class Folder:
            def __truediv__(self,name):
                return paths[name]
        with patch.object(d.storage,'file_hash',return_value='ok'),patch.object(d.storage,'write') as w:
            runner._one(a,f,'mean',{'block':256,'threads':1},Folder(),None,1)
            self.assertEqual(w.call_args.args[1]['rows'],20)
