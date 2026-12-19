"""Synthetic disclosure, feed clock, order and endpoint regression checks."""
from collections import Counter
from datetime import datetime
import unittest

import numpy as np

from tickmark import t4_wide_bars as bars,t4_wide_daily as day,t4_wide_pack as pack


def raw_session(n,seed=31):
    gen=np.random.default_rng(seed)
    price=85*np.exp(gen.normal(0,.0006,n).cumsum())
    return np.column_stack((price,price+.9,price-.5,price+.01,gen.integers(0,80000,n))).astype(float)


def calendar(n,day='2024-10-01'):
    op=datetime.fromisoformat(day+'T13:30:00+00:00')
    return (op.isoformat(),(op+n*pack.CLOCK).isoformat(),(op+(n+5)*pack.CLOCK).isoformat())


def one(raw,past=(),audit=False):
    times=calendar(len(raw))
    return pack.project('S','2024-10-01',times,raw,past,[.02,np.log1p(542134)],True,audit=audit)


class Wide(unittest.TestCase):
    def test_no_future_or_unverified_member(self):
        for day0,clock in [('2024-01-02','2024-01-02T13:30'),('2024-01-01','2024-01-03T14:00')]:
            with self.assertRaises(ValueError):
                day.applicable(dict(decision_at=clock,benchmark='XLF'), 'XLF', day0,'2024-01-02T13:00')
        self.assertEqual(day.applicable(dict(decision_at='2024-01-01T21:05',benchmark='XLF'),
            'XLV','2024-01-02','2024-01-02T15:30'),(None,'industry_transition'))
        with self.assertRaises(ValueError):
            pack.indexed('S',*map(datetime.fromisoformat,calendar(210,'2026-01-02')[:2]),raw_session(210))

    def test_causal_source(self):
        tape=raw_session(390)
        a=bars.classify(tape)
        tape[29:]=np.nan
        self.assertEqual(a,bars.classify(tape))
        self.assertTrue(np.isnan(bars.clean(tape[:2],np.array([3,3]),210,Counter())).all())

    def test_replay_matches_scalar(self):
        for n in (390,210):
            x=raw_session(n)
            one(x,audit=True)
            x[47,4]=0
            x[83:88]=np.nan
            x[-54,4]=0
            x[111]=np.nan
            one(x,audit=True)
            x[-1]=np.nan
            one(x,audit=True)

    def test_causal_inputs_and_shared_schedule(self):
        x=raw_session(390)
        t=calendar(390,'2024-09-30')
        _,prev=pack.project('S','2024-09-30',t,raw_session(390,32),(),None,True)
        initial,_=one(x,[prev])
        x[149:,:4]*=1.2
        x[149:,4]*=5
        updated,_=one(x,[prev])
        for k in ('live','anchor'):
            np.testing.assert_array_equal(initial[k][:91],updated[k][:91])
        for k in ('history','schedule'):
            np.testing.assert_array_equal(initial[k],updated[k])
        np.testing.assert_array_equal(initial['legacy'][:5,:15],updated['legacy'][:5,:15])
        self.assertNotEqual(initial['prices'][1],updated['prices'][1])
        self.assertTrue(np.all(initial['schedule']>=np.arange(324)))
        self.assertFalse(np.array_equal(initial['paths'],updated['paths']))


if __name__=='__main__':
    unittest.main()
