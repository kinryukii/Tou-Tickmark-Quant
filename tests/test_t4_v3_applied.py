import unittest
from tickmark.t4_v3_applied import timing,check_origin

class Comparison(unittest.TestCase):
    def test_bundle(self):
        rows=[dict(mode=m,attempt=i,agree=True,profiled=False,measured_fits=72,rows=340,reference='fold',digest='pred',
            label='XLK',phase='candidates',fold=3,elapsed=s,cpu=s/2,peak=10+i,rss=i,train=.7*s,predict=.3*s)
            for i,(m,s) in enumerate(((0,12),(1,5),(1,6),(0,10)))]
        m=timing(rows)
        self.assertEqual(m['ratio'],.5)
        self.assertEqual(m['before']['peak'],13)
        self.assertEqual(m['after']['peak'],12)
        for key,value in (('agree',False),('digest','x'),('mode',1),('rows',0),('fold',4),('attempt',2)):
            with self.assertRaises(ValueError):
                timing([{**rows[0],key:value},*rows[1:]])

    def test_origin(self):
        for family in ('window','context'):
            check_origin(family,'0')
            with self.assertRaises(ValueError):
                check_origin(family,12)
        check_origin('pilot15',112)
        check_origin('paired',108)
        for k,i in (('paired',-1),('pilot15',-1),('terminal',0),('unknown',3)):
            with self.assertRaises(ValueError):
                check_origin(k,i)
