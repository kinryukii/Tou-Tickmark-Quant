import unittest
from tools import t4_v3_efficiency as report

class Measured(unittest.TestCase):
    def test_multiple_sizes_and_slowdown(self):
        rows=[('m','forest',10,7,4,30,10,1,2,1,2),('n','forest',20,9,8,2,6,1,3,3,4),
              ('m','context',40,2,2,1,2,1,4,5,6)]
        t=report.by_phase(rows)
        self.assertEqual(t['forest'],dict(seen={'m','n'},faster=1,fits=16,old=32.,now=16.,peak=3))
        self.assertEqual(t['context']['faster'],0)
        self.assertEqual(report.speed(32,16),'2.00×')
        self.assertEqual(report.speed(1,2),'0.50×')
        self.assertEqual(report.speed(1,0),'—')
        with self.assertRaises(ValueError):
            report.by_phase(rows+rows[:1])

    def test_elapsed_weighted_load(self):
        rows=[('m','forest',10,7,4,10,20,1,2,1,5),('n','forest',10,9,4,30,20,1,2,2,6)]
        timings=[(1,'m','forest',10,20),(2,'n','forest',20,50),(3,'o','sequence',10,15),
                 (4,'idle','smooth',3,None),(5,'m','forest',100,120),(6,'n','forest',120,140),
                 (7,'running','paired',110,None),(8,'running','paired',110,None)]
        c=report.comparison_load(rows,timings,{('running','paired')})
        self.assertEqual(c['forest'],(1.125,1.75))

    def test_full_and_mixed_computations(self):
        rows=[('a','forest',10,7,9,10,8,2,3,1,2),('b','forest',28,9,9,2,6,2,3,3,4),
              ('c','forest',15,6,9,6,2,2,3,6,7),('d','forest',30,10,9,7,3,2,3,8,9)]
        refs={'a0':(2,'a','forest',9),'b0':(4,'b','forest',9),'c0':(7,'c','forest',9)}
        events=[('ignored','d','forest',0,98,5),('a0','a','forest',0,98,5),('b0','b','forest',0,98,5),
                ('c0','c','forest',0,98,5),('c0','c','forest',3,115,12)]
        uses=report.align_loads(events,refs)
        self.assertEqual(report.load_text(uses[7]),'98、115（第 4 折起）')
        self.assertNotIn(9,uses)
        groups=report.bundle_groups(rows,uses)
        self.assertEqual(list(groups),[('forest',((98,5),))])
        stats=next(iter(groups.values()))
        self.assertEqual((stats['fits'],stats['faster'],stats['old'],stats['now']),(16,1,12.,14.))
        for bad in [('c0','c','forest',9,4,6),('b0','b','intraday',0,4,6),events[-1]]:
            with self.assertRaises(ValueError):
                report.align_loads(events+[bad],refs)

    def test_activation_counters(self):
        rows=[
            (1,'a','completed',145,'{"cells":0,"other":90,"children":0}'),
            (1,'a','completed',145,'{"children":9}'),
            (1,'b','completed',145,'{}'),
            (1,'c','started',None,None),
            (2,'x','completed',69,'{"shortened":1}'),
            (3,'y','completed',147,'{"children":28}'),
            (4,'z','completed',144,'{"cells":0,"other":5}'),
            (5,'z','completed',121,'{"single":0,"groups":2}')]
        self.assertEqual(report.branch_usage(rows),{
            1:(3,4,1,1,1,1),2:(1,1,0,0,1,0),3:(1,1,1,0,0,0),
            4:(1,1,0,1,0,0),5:(1,1,1,0,0,0)})
