"""Synthetic H2 account and clock reconciliation. No archived observations."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
import unittest

import numpy as np
from tickmark import t5_r2_scenarios as s, t5_simple_ledger as sim


def _history(n=30):
    j = np.arange(n)
    return dict(day=20230301 + j, next_day=20230302 + j, at=j, asset=j % 3,
                sector=j*0, risk=j*0., mu=j*0., price=j*0.+100.,
                now=j*0.+100., later=j*0.+104., div=j*0.)


def _query(n=1):
    j = np.arange(n)
    return dict(day=20240506+j*0, next_day=20240507+j*0, sector=j*0,
                risk=j*0., mu=j*0., price=j*0.+100., H=j*0.+20.,
                nav=j*0.+10000., basis=j*0.+2000., realized=j*0.)


def _ledger(start, first, last, realized, event):
    at = start.replace(tzinfo=timezone.utc)
    end = at + timedelta(days=1)
    book = sim.enter('A', at, '100000', '100', '100')
    book.realized_by_year[at.year] = D(realized)
    later = sim.replay._fork(book)
    sim.apply_day(later, 'A', str(end.date()), event)
    current = dict(price=str(first))
    future = dict(price=str(last))
    base = sim.liquidation(book, 'A', at, current, {})
    held = sim.liquidation(later, 'A', end, future, {})
    out = sim.evaluate(book, 'A', at, end, base, held, current, future, dict(price='100'),
                       {}, event, end + timedelta(hours=5))
    row = _query()
    row.update(H=np.array([float(book.positions['A'])]), day=np.array([int(at.strftime('%Y%m%d'))]),
               next_day=np.array([int(end.strftime('%Y%m%d'))]),
               basis=np.array([float(book.basis['A'])]), nav=np.array([float(out['nav_at_review'])]),
               realized=np.array([float(realized)]))
    return row, np.array([float(a['x_bp']) for a in out['actions']])


class ConditionalScenarioTests(unittest.TestCase):
    def test_event_ledger_and_year_kinks(self):
        for stamp in (datetime(2024, 4, 16, 15), datetime(2024, 12, 31, 15)):
            for first, last, ytd in ((98, 107, -70), (103, 91, 150), (111, 120, -110)):
                event = dict(status='cash', category='regular_cash', amount='0.50')
                q, expected = _ledger(stamp, first, last, ytd, event)
                h = _history()
                for k, value in [('now', first), ('later', last), ('div', .45)]:
                    h[k].fill(value * 2)
                h['price'].fill(200.)
                m, v, n = s.estimate(h, q)
                self.assertEqual(n[0], 30)
                np.testing.assert_allclose(m[0], expected, rtol=1e-11, atol=1e-10)
                np.testing.assert_allclose(v[0], np.minimum(expected, 0)**2,
                                           rtol=1e-11, atol=1e-9)

    def test_split_and_lot_rounding(self):
        q, expected = _ledger(datetime(2024, 5, 7, 15), 103, 49, 0,
                              dict(status='split', ratio='2'))
        h = _history()
        h['now'].fill(103.)
        h['later'].fill(49.)
        h['split'] = np.full(30, 2.)
        m, _, _ = s.estimate(h, q)
        np.testing.assert_allclose(m[0], expected, rtol=1e-11, atol=1e-10)

    def test_no_test_outcome_reads_and_bounded_blocks(self):
        h, q = _history(), _query(14)
        h['later'][::2] = 95.
        before = s.estimate(h, q, pairs=30)
        q.update(now=np.ones(14)*1e12, later=np.arange(5), div=np.array([np.nan]))
        after = s.estimate(h, q, pairs=10000)
        for a, b in zip(before, after):
            np.testing.assert_allclose(a, b, rtol=1e-11)
        self.assertTrue((before[1][:, -1] > 0).all())
        self.assertTrue((before[0][:, 0] == 0).all())
        h['next_day'][-1] = q['day'][0]
        with self.assertRaises(ValueError):
            s.estimate(h, q)

    def test_missing_and_clock_deduplication(self):
        h = _history(29)
        q = _query()
        m, v, n = s.estimate(h, q)
        self.assertTrue(np.isnan(m).all() and np.isnan(v).all() and n[0] == 0)
        h = _history()
        h['later'][0] = 20.
        q['sector'][:] = 200
        known = s.estimate(h, q)
        repeat = {k: np.r_[x, x[0]] for k, x in h.items()}
        for a, b in zip(known, s.estimate(repeat, q)):
            np.testing.assert_allclose(a, b)
        repeat['later'][-1] = 1000.
        with self.assertRaises(ValueError):
            s.estimate(repeat, q)
        q['mu'][0] = np.nan
        self.assertEqual(s.estimate(h, q)[2][0], 0)

    def test_sector_conditioning_equal_days_and_fallback(self):
        h = _history()
        alt = {k: x.copy() for k, x in h.items()}
        alt['sector'][:] = 1
        alt['asset'] += 100
        alt['later'][:] = 91.
        combined = {k: np.r_[h[k], alt[k]] for k in h}
        q = _query(3)
        q['sector'][:] = (0, 1, 2)
        m, v, n = s.estimate(combined, q)
        self.assertTrue((n == 30).all())
        self.assertGreater(m[0, 4], 0)
        self.assertLess(m[1, 4], 0)
        for a in (m, v):
            np.testing.assert_allclose(a[2], (a[0]+a[1])/2)
        # A new independent security on one day must not amplify that day.
        one = {k: np.r_[x, x[-1]] for k, x in h.items()}
        one['asset'][-1] += 999
        one['later'][-1] = 91.
        m1, v1, _ = s.estimate(one, _query())
        for a, b in ((m1, m), (v1, v)):
            np.testing.assert_allclose(a[0], (59*b[0]+b[1])/60)


if __name__ == '__main__':
    unittest.main()
