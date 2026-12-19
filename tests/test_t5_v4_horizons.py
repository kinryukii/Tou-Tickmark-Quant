import unittest
from datetime import datetime, timedelta, timezone
import numpy as np

from tickmark.t5_v4_horizons import horizon, path_stats


class HorizonChecks(unittest.TestCase):
    def setUp(self):
        self.op = datetime(2024, 7, 8, 13, 30, tzinfo=timezone.utc)
        self.end = self.op + timedelta(minutes=3)
        self.day = self.op.date().isoformat()
        self.env = [self.day], {self.day:0}, {self.day:(self.op,self.end)}, {}
        self.tape = {self.day:(np.array([[100, 101, 95, 95, 21],
                                         [95, 109, 94, 108, 40],
                                         [99, 100, 97, 98, 21]], dtype=float),
                               np.zeros(3,dtype=bool), "minute-evidence", {})}

    def test_liquidation_and_exact_path(self):
        h = horizon(self.op, self.end-timedelta(minutes=1), self.env, self.tape, {})
        self.assertAlmostEqual(h['r'], -.01)
        self.assertAlmostEqual(h['downside2'], .0001)
        self.assertAlmostEqual(h['path']['mae'], .05)
        self.assertAlmostEqual(h['path']['mdd'], 1-99/108)
        self.assertAlmostEqual(h['path']['profit_giveback'], .09)
        self.assertEqual(h['available_at'],(self.end+timedelta(minutes=5)).isoformat())
        self.assertIsNone(path_stats(100, [0, 80], 110))

    def test_missing_middle_cannot_create_path(self):
        self.tape[self.day][0][1,4] = 0
        h = horizon(self.op, self.end-timedelta(minutes=1), self.env, self.tape, {})
        self.assertIn('r',h)
        self.assertNotIn('path',h)
        self.assertIn('path_gap',h)

    def test_no_post_due_or_short_day_labels(self):
        for end in (self.op,self.op-timedelta(minutes=1),None,self.end):
            self.assertIn("gap",horizon(self.op,end,self.env,self.tape,{}))

    def test_overnight_needs_action_evidence(self):
        a = self.op+timedelta(days=1)
        day = str(a.date())
        self.env[0].append(day)
        self.env[1][day] = 1
        self.env[2][day] = (a,a+timedelta(minutes=3))
        self.tape[day] = self.tape[self.day]
        self.assertEqual(horizon(self.op, a, self.env, self.tape,{})["gap"],"action_unresolved")
        data = horizon(self.op,a,self.env,self.tape,{day: (None,None,None,"")})
        self.assertEqual(data['overnight_loss'],0)
