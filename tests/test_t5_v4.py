"""Synthetic T5-V4 time, ledger and delivery checks."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np

from tickmark import storage, t5_v4_actions as actions, t5_v4_inputs as inputs, t5_v4_prepare as v4

T = datetime(2023, 3, 10, 15, 30, tzinfo=timezone.utc)
U = datetime(2023, 3, 13, 14, 30, tzinfo=timezone.utc)


def bar(at, price="101", volume=10000):
    return dict(open=price, status="observed", volume=volume, source="archive",
                asset="E", session=str(at.date()), evidence="fixture", start_at=at.isoformat(),
                end_at=(at+timedelta(minutes=1)).isoformat(),
                published_at=(at+timedelta(minutes=2)).isoformat(),
                settle_at=(at+timedelta(days=2)).isoformat())


class V4Tests(unittest.TestCase):
    def test_open_and_early_review_ignore_changed_future(self):
        session = "2023-03-10"
        rec = dict(traded_cusip="E", source="test", price_basis="as_traded", quarter="q",
                   full_session_within_disclosure_window=True, open=100, close=99, divCash=0,
                   splitFactor=1, dividend_event_ids=None, split_event_id=None,
                   split_day_status="no_split_observed_in_checked_sources")
        a = inputs.daily_item(rec)
        b = inputs.daily_item(dict(rec, close=None))
        self.assertNotEqual(a[2], b[2])
        self.assertEqual(v4._missing({session:a}, session), "")
        self.assertEqual(v4._missing({session:b}, session), "")
        self.assertTrue(v4._missing({session:inputs.daily_item(dict(rec, divCash=1))}, session))
        m = np.full((390,5), 100.)
        flags = np.zeros(390)
        def snapshot():
            return (inputs.open_matches(m[0], flags[0], a[1]),
                    v4.review_mark({session:(m,flags,"fixture",{})}, session, 60))
        before = snapshot()
        m[59:] = np.nan
        flags[59:] = 2
        self.assertEqual(before, snapshot())
        self.assertEqual(before, (True, 100.))

    def test_ledger_partial_entry_and_reference_actions(self):
        opening, events = actions.buy("fixture","100000","E",T-timedelta(hours=1),100,(100,100,1000,"proof"))
        opening.advance([], as_of=T)
        self.assertFalse(opening.book.working_assets)
        self.assertEqual(opening.book.positions["E"], 100)
        self.assertTrue(any(e["type"] == "cancel_confirm" for e in events))
        schedule = dict(at=U.isoformat(), known_at=T.isoformat(), evidence="fixture")
        def replay(volume):
            return actions.actions(opening, "E", T, U, bar(T), bar(U, "98", volume),
                                   schedule, U+timedelta(hours=6), 100)
        label = replay(10000)
        rows = label["actions"]
        self.assertEqual(len(rows), 5)
        self.assertEqual([r["target"] for r in rows], [0,25,50,75,100])
        self.assertEqual(rows[0]["x_bp"], 0)
        self.assertEqual(rows[-1]["g_bp"], 0)
        self.assertLess(label["pair_usd"], 0)
        self.assertEqual(rows[2]["first"]["quantity"], D(50))
        self.assertEqual(rows[2]["later"]["quantity"], D(50))
        self.assertEqual(label["available_at"], (U+timedelta(hours=6)).isoformat())
        self.assertEqual(opening.book.positions["E"], 100)
        failed = replay(500)
        self.assertIsNone(failed["pair_usd"])
        self.assertEqual(failed["actions"][-1]["later"]["unfilled"], 50)
        self.assertNotIn("g_bp", failed["actions"][0])

    def test_missing_manifest_entries_rejected(self):
        with TemporaryDirectory() as name:
            f = Path(name)
            storage.write(f/"manifest.json",dict(training_started=False,protocol="x",files={},counts={}))
            with self.assertRaises(ValueError):
                v4.verify(f,"x")
