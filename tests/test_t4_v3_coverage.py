import unittest
from tools.t4_v3_progress import coverage

class Coverage(unittest.TestCase):
    def test_segment_clocks(self):
        from tools.t4_v3_eta import fold_count
        self.assertEqual(fold_count(0,3113,30,20),156)
        self.assertEqual(fold_count(0,3113,30,252),14)
        self.assertEqual(fold_count(930,1016,30,20),4)
        self.assertEqual(fold_count(2501,2510,30,20),1)
        with self.assertRaises(ValueError):
            fold_count(1,30,30,0)
    def test_no_folder_open_folder_and_individual(self):
        records=[dict(label='a',phase='released',sealed=True),dict(label='b',phase='released',sealed=False)]
        status=coverage(records,{'a':1,'b':1,'c':0,'per_security':2})
        self.assertEqual(status['released'],dict(total=3,sealed=1,unsealed=['b','c']))
        self.assertEqual(status['conditional']['unsealed'],['a','b','c'])
        with self.assertRaises(ValueError):
            coverage(records,{'b':1})

    def test_active_clock(self):
        from tools.t4_v3_eta import recent_clock
        warm=[(.003,0,0,0,'empty')]*78
        self.assertEqual(recent_clock(warm,'denseforest',156),(None,None,0))
        used=warm+[(sec,440,24,0,'fold') for sec in (19.51,102.52,121.87,137.38,166.58)]
        rate,remaining,trained=recent_clock(used,'denseforest',156)
        self.assertEqual(trained,5)
        self.assertEqual(rate,121.87)
        self.assertAlmostEqual(remaining,121.87*73)
        self.assertEqual(recent_clock(used+warm[:12],'denseforest',156),(None,None,5))
        self.assertGreater(recent_clock(warm[:7]+used[-1:],'backward',14)[1],900)
    def test_pool_constraints(self):
        from tools.t4_v3_eta import bounds,queue
        hours=dict.fromkeys(queue.PRIORITY,0.)
        hours.update(backward=87,denseforest=66,candidates=56,terminal=4)
        base,b1=bounds(hours,9)
        larger,b2=bounds(hours,13,5,4,3)
        self.assertEqual(base['backward'],29)
        self.assertAlmostEqual(larger['neural'],18.7)
        self.assertLess(b2[1],b1[1])
        self.assertEqual(base['terminal'],larger['terminal'])

class FitSupportTest(unittest.TestCase):
    def test_seals_are_distinct_from_fits(self):
        from tools.t4_v3_progress import fit_support
        rows=[dict(label=l,phase='sequence',sealed=closed,forward=n,fits=f,design=l+'-design')
              for l,closed,n,f in [('no_history',True,0,0),('fallback',True,12,0),
                  ('training',False,40,20),('model',True,80,10),('last_fit',True,0,1)]]
        self.assertEqual(fit_support(rows),{'sequence':dict(fitted=2,fits=11,
            zero={'fallback':'fallback-design'},empty=['no_history'])})

class CurrentClockTest(unittest.TestCase):
    def test_credit_requires_live_attempt_and_new_checkpoint(self):
        from tools.t4_v3_eta import partial_seconds
        for start in (None,105):
            self.assertEqual(partial_seconds(100,300,8,start,100,140),0)
        self.assertEqual(partial_seconds(100,300,8,80,100,140),40)
        self.assertEqual(partial_seconds(100,300,8,80,100,990),90)
        self.assertEqual(partial_seconds(100,300,1,80,100,140),0)
        self.assertEqual(partial_seconds(None,None,0,80,100,140),0)
    def test_terminal_without_oof_is_not_automatically_empty(self):
        from tools.t4_v3_progress import fit_support
        records=[dict(label=l,phase='terminal',sealed=True,forward=0,origins=o,fits=f,design=l+'-id')
                 for l,o,f in [('none',0,0),('checked',4,0),('trained',4,8)]]
        self.assertEqual(fit_support(records)['terminal'],dict(fitted=1,fits=8,zero={'checked':'checked-id'},empty=['none']))

class Occupancy(unittest.TestCase):
    def test_active_and_ended(self):
        from tools.t4_v3_eta import occupancy
        rows=[(1,'A','backward',45,55),(2,'B','denseforest',50,80),(3,'C','pairedseq',67,None),
              (4,'C','pairedseq',83,None),(5,'D','sequence',5,None),(6,'B','denseforest',70,90),
              (7,'D','intraday',40,49),(8,'X','profile',1,100)]
        out=occupancy(rows,{('C','pairedseq')},100,50)
        self.assertEqual(out,dict(slots=1.24,backward=.1,trees=.8,sequence=.34))

    def test_trailing_estimate(self):
        from tools.t4_v3_eta import recent_resource,queue
        hours=dict.fromkeys(queue.PRIORITY,0.)
        hours.update(backward=8,denseforest=17,candidates=3)
        self.assertIsNone(recent_resource(hours,[],set(),4600))
        records=[(i,str(i),'denseforest',900,4600) for i in range(4)]
        recent=recent_resource(hours,records,set(),4600)
        self.assertEqual(recent['observed']['slots'],4.)
        self.assertEqual(recent['hours_if_full']['pool'],7.)
        self.assertEqual(recent['observed']['sequence'],0.)
        self.assertEqual(recent['pool']['sequence'],1.)

class SealedClock(unittest.TestCase):
    def test_reference_and_gate(self):
        from tools.t4_v3_eta import reference_name,calibrates
        for k,v in [('etf_SMH_1','etf_SMH'),('hold_SMH','hold_SMH'),('XLF','XLF'),('per_security','per_security'),('gaming','gaming')]:
            self.assertEqual(reference_name(k),v)
        status=dict(done=True,rows=23,fits=7,origins=9)
        self.assertTrue(calibrates(status,(23,20.1,7,9)))
        self.assertFalse(calibrates({},None))
        for ref in [None,(23,20,7,9),(23,21,8,9),(24,21,7,9),(23,21,7,10)]:
            self.assertFalse(calibrates(status,ref))

    def test_calibration_is_not_progress(self):
        from tools.t4_v3_eta import work_partitions
        state={'XLK':{'work':1.},'gaming':{'work':.5}}
        a=work_partitions({'XLK':60.,'gaming':20.,'cloud':20.},state,100.)
        b=work_partitions({'XLK':60.,'gaming':10.,'cloud':10.},state,80.)
        self.assertEqual(a,{'sector':[1.,60.],'theme':[.25,40.]})
        self.assertEqual(b,{'sector':[1.,60.],'theme':[.25,20.]})
        self.assertEqual(sum((b[k][0]-a[k][0])*b[k][1] for k in a),0.)
        state['cloud']={'work':.5}
        c=work_partitions({'XLK':60.,'gaming':10.,'cloud':10.},state,80.)
        self.assertEqual(sum((c[k][0]-a[k][0])*c[k][1] for k in a),5.)
        self.assertEqual(work_partitions({'XLK':0.},{},0.),{})

    def test_only_match_declared_sector_or_theme(self):
        from tools.t4_v3_eta import recorded_name
        scope='technology-open30-v1'
        for key in ('hold_SMH','etf_SMH','XLE','per_security'):
            self.assertEqual(recorded_name(key,key,None,None,None),key)
        for key in ('XLK','gaming','software','cloud'):
            self.assertEqual(recorded_name('XLK',None,'XLK',key,scope),key)
        for bad in [('XLK',None,None,None,None),('XLK','XLK','XLK','gaming',scope),
                    ('XLE',None,'XLK','gaming',scope),('XLK',None,'XLK','gaming','other'),
                    ('hold_SMH','etf_SMH',None,None,None)]:
            self.assertIsNone(recorded_name(*bad))
