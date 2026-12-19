from datetime import datetime, timedelta, timezone
import unittest

import numpy as np
from tickmark import t5_v4_relative as rel


class RelativeTest(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2024, 3, 8, 14, 30, tzinfo=timezone.utc)
        self.successor = datetime(2024, 3, 11, 13, 30, tzinfo=timezone.utc)
        self.days = [str(x.date()) for x in (self.start, self.successor)]
        self.sessions = {str(x.date()):(x, x + timedelta(minutes=390))
                         for x in (self.start,self.successor)}
        self.at = self.start + timedelta(minutes=60)
        self.end = self.successor + timedelta(minutes=60)
        self.rec = dict(cusip="A", traded_cusip="A", source="Yahoo Finance",
                        price_basis="vendor_split_adjusted", quarter="q",
                        full_session_within_disclosure_window=True, open=100, close=99,
                        divCash=0, splitFactor=1, dividend_event_ids=None, split_event_id=None,
                        split_day_status="no_split_observed_in_checked_sources")
        self.px = {day:rel._daily_item(self.rec) for day in self.days}
        self.daily = {self.days[0]:(0.01,0.02)}
        self.tape = {day:(np.full((390,5),100.),np.zeros(390),day,
                          {self.at:(.05, 1234., "")}) for day in self.days}

    def row(self):
        return rel._row("A", self.at, self.end, "", self.sessions, self.daily, self.px, self.tape)

    def test_identity_action_and_preclose(self):
        for k in [dict(cusip="B"),dict(price_basis="as_traded"),dict(source="other"),
                  dict(full_session_within_disclosure_window=False)]:
            self.assertIsNone(rel._daily_item(dict(self.rec,**k)))
        self.assertIsNone(rel._daily_item(dict(self.rec,splitFactor=2))[1])
        self.assertEqual(rel._daily_item(dict(self.rec,close=None))[1],100)

    def test_next_price_does_not_change_features(self):
        a = self.row()
        self.tape[self.days[1]][0][60,0]=90.
        b = self.row()
        self.assertTrue(a["ready"] and b["ready"])
        for name in ["sample","at","feature_gap","daily_return_1d","minute_return_30m"]:
            self.assertEqual(a[name],b[name])
        self.assertEqual(b["loss"],1)
        self.assertAlmostEqual(b["r"],-.1)
        self.assertAlmostEqual(b["downside2"],.01)
        self.assertTrue(b["at"] < b["target_at"] < b["available_at"] < rel.HARD_STOP)
        self.assertFalse({"volume","shares","nav","mark","pair_usd"} & set(b))

    def test_missing_label_and_inputs_are_separate(self):
        self.daily.clear()
        x=self.row()
        self.assertEqual(x["feature_gap"],"no_daily_history")
        self.assertFalse(x["ready"])
        self.assertEqual(x["r"],0.)
        self.daily[self.days[0]]=(0.,1.)
        del self.tape[self.days[1]]
        x=self.row()
        self.assertFalse(x["ready"])
        self.assertFalse(x["feature_gap"])
        self.assertTrue(x["target_gap"])
        self.assertIsNone(x["r"])

    def test_dedup_and_clock(self):
        days=[str((self.start+timedelta(days=i)).date()) for i in range(13)]
        n={"A":[(days[0],days[1],"s",1),(days[1],days[2],"s",1)]}
        self.assertEqual(len(rel._days(n,days)[0]["A"]),8)
        n["A"].append(("2026-01-01","2026-01-02","s",1))
        with self.assertRaises(ValueError):
            rel._days(n,days)
