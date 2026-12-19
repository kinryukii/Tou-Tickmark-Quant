from datetime import datetime, timezone, timedelta
import unittest

from tickmark.t5_simple_pool import Panel


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.op = datetime(2025, 1, 6, 14, 30, tzinfo=timezone.utc)
        self.tm = [self.op+timedelta(days=i) for i in range(3)]
        self.sessions = {str(op.date()):(op,op+timedelta(hours=6, minutes=30)) for op in self.tm}
        self.rows = [('q0',self.op,self.tm[1],self.op-timedelta(days=1),{'A':150},'0'),
                     ('q1',self.tm[1],self.tm[2],self.op+timedelta(hours=1),{'A':151},'1'),
                     ('q2',self.tm[2],self.tm[2]+timedelta(days=1),self.tm[1],{'A':1},'2')]
        self.panel = Panel(self.sessions, self.rows, 150)

    def test_not_effective_midday(self):
        prior = self.op + timedelta(hours=2)
        self.assertEqual(self.panel.lookup(prior,'A')['rank'],150)
        self.assertEqual(self.panel.lookup(self.tm[1],'A')['reason'],'outside_score_rank')
        self.assertEqual(self.panel.lookup(self.tm[1],'X')['reason'],'absent_from_roster')
        self.assertIsNone(self.panel.span(self.op,prior,'A'))
        alt = Panel(self.sessions,self.rows[:1],150)
        self.assertEqual(alt.lookup(prior,'A'),self.panel.lookup(prior,'A'))

    def test_reentry_does_not_restore_previous_episode(self):
        first = self.panel.span(self.op,self.tm[2],'A')
        self.assertEqual(first['at'],self.tm[1].isoformat())
        self.assertEqual(first['status'],'out')
        self.assertEqual(self.panel.lookup(self.tm[2],'A')['status'],'in')
        self.assertIsNone(self.panel.span(self.tm[2],self.tm[2],'A'))

    def test_missing_and_overlap(self):
        short = Panel(self.sessions,self.rows[:1]+self.rows[2:],150)
        self.assertEqual(short.span(self.op,self.tm[2],'A')['status'],'unknown')
        with self.assertRaises(ValueError):
            Panel(self.sessions,self.rows+self.rows[:1],150)

    def test_invalid_clocks(self):
        for at in (self.op.replace(tzinfo=None),datetime(2026,1,1,tzinfo=timezone.utc)):
            with self.assertRaises(ValueError):
                self.panel.lookup(at,'A')
        with self.assertRaises(ValueError):
            self.panel.span(self.tm[1],self.op,'A')
