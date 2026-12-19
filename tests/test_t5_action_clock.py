"""Daily action evidence must not select an earlier T5 entry or review."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
import unittest

import numpy as np

from tickmark import storage, t5_simple as simple, t5_simple_verify as verify


class ActionClocks(unittest.TestCase):
    dates = ['2025-06-09', '2025-06-10', '2025-06-11']
    origin = '2025-06-06T20:05:00+00:00'

    def episode(self, status, amount='0', day=1, knowledge=None):
        dates = self.dates
        sessions = {d: tuple(datetime.fromisoformat(d + 'T' + t + '+00:00')
                             for t in ('13:30', '20:00')) for d in dates}
        review = [sessions[d][0] + timedelta(minutes=30) for d in dates]
        hid = storage.digest(['P', 'candidate', 'A', self.origin, 'X'])
        parent = dict(t3_plan='P', starting_cash='10000')
        market = {d: ('x', 10, ('x', 10, 1), '', True) for d in [self.origin[:10], *dates]}
        market[dates[day]] = ('x', 10, ('x', 10, 1), 'gap', True)
        route = {d: ('native', 'receipt') for d in market}
        tape = {d: (np.full((390, 5), 10.), np.zeros(390, dtype=np.uint8), 'minute', None)
                for d in dates}
        clocks = {d: [(review[j], review[j+1] if j<2 else None,
                       '' if j<2 else 'no_next_session_in_delivery')] for j,d in enumerate(dates)}
        t2 = SimpleNamespace(audit={'supplement_run':'bridge'},
                             lookup=lambda *a: dict(run_id='base', available_at=self.origin,
                                                     end_at='2025-06-13T20:00:00+00:00'))
        pool = SimpleNamespace(lookup=lambda *a: dict(status='in'))
        t3 = SimpleNamespace(lookup=lambda *a: None)
        late = dates[day]+'T20:05:00+00:00'
        ev = dict(status=status, amount=amount, category='regular_cash' if status=='cash' else None,
                  reason='unresolved', known_at=knowledge or late, available_at=late)
        env = (parent, sessions, dates, {d:i for i,d in enumerate(dates)}, clocks,
               dict(zip(review,review[1:])), {}, t2, pool, {('A',dates[day]):ev}, 'k')
        out = defaultdict(list)
        task = ('A', Counter(), lambda name,r: out[name].append(r), {hid:''}, {},
                defaultdict(Counter), defaultdict(set))
        simple._cohort(task, env, (market,route,tape,market,t3,{}),
                       (self.origin, dates[0], 'X', 1))
        history = [(dates[day], datetime.fromisoformat(max(late,knowledge or late)), ev)]
        for r,l in zip(out['reviews'], out['labels'], strict=True):
            verify._check_event_clock(r, l, out['holdings'][0], history)
        return out

    def test_entry_survives_later_action_classification(self):
        episodes = [self.episode(state, '0.30', day=0)
                    for state in ('neutral','cash','unresolved')]
        for e in episodes:
            self.assertEqual(e['holdings'], episodes[0]['holdings'])
            self.assertEqual(e['reviews'][0], episodes[0]['reviews'][0])
            self.assertEqual(e['reviews'][0]['dividend_rights'], 0)
        self.assertFalse(episodes[-1]['labels'][0]['ready'])
        self.assertIsNone(episodes[-1]['reviews'][1]['H'])
        self.assertEqual(episodes[1]['reviews'][1]['dividend_rights'], 0)

    def test_intraday_snapshot_only_changes_on_publication(self):
        neutral = self.episode('neutral')
        cash = self.episode('cash', '0.30')
        for e in (cash, self.episode('cash','0.80'), self.episode('unresolved')):
            self.assertEqual(e['reviews'][:2], neutral['reviews'][:2])
        next_day = cash['reviews'][2]
        self.assertEqual(next_day['dividend_rights'], next_day['H']*Decimal('0.27'))
        self.assertNotEqual(neutral['labels'][0]['pair_usd'], cash['labels'][0]['pair_usd'])
        self.assertIsNone(cash['labels'][1]['nav_at_review'])

    def test_late_corroboration_delays_labels(self):
        late = '2025-06-11T16:00:00+00:00'
        cash = self.episode('cash','0.30',knowledge=late)
        self.assertEqual(cash['reviews'][2]['dividend_rights'], 0)
        for label in (cash['labels'][0], cash['labels'][0]['H1']):
            self.assertEqual(label['available_at'], late)
