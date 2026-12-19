"""Synthetic scheduled EOD projection. No market archive is loaded."""
from datetime import datetime
import unittest

from tickmark import t7_theory_prices as prices


class TheoryPriceTests(unittest.TestCase):
    def setUp(self):
        self.days = ["2024-05-23", "2024-05-24", "2024-05-28", "2024-05-29",
                     "2024-05-30", "2024-05-31", "2024-06-03"]
        self.sessions = {
            d: (datetime.fromisoformat(d + "T13:30:00+00:00"), datetime.fromisoformat(d + "T20:00:00+00:00"))
            for d in self.days}
        self.source = dict(start_day=self.days[0], last_day=self.days[-1])
        self.request = dict(as_of="2024-05-23T20:05:00+00:00", scores={"a": 2, "b": None, "c": -1})
        self.item = ("Q", 11, None, "", True)

    def project(self, items, quotes, *, actions=None, distributions=None, raw=None):
        return prices._project(self.sessions, [self.request], self.source,
                               {"a": items}, {(2024, "Q", "a"): quotes},
                               actions or {}, distributions or {}, raw or {})

    def test_clock_settlement_missing_and_prior_close(self):
        d = self.days
        tape, c = self.project(dict.fromkeys(d, self.item), {day: (11, 12) for day in d})
        self.assertEqual(c["opens"][d[0]], d[1] + "T13:30:00+00:00")
        self.assertEqual(c["end_at"], d[5] + "T20:00:00+00:00")
        self.assertEqual({x["asset"] for x in tape}, {"a"})
        self.assertTrue(all(x["volume"] is None for x in tape))
        self.assertEqual(tape[0]["kind"], "close")
        self.assertEqual(tape[0]["known_at"], self.request["as_of"])
        self.assertEqual(tape[1]["known_at"], d[1] + "T13:32:00+00:00")
        self.assertEqual(tape[1]["settle_at"], d[3] + "T20:00:00+00:00")
        self.assertEqual(tape[3]["settle_at"], tape[1]["settle_at"])
        self.assertEqual(c["missing_prices"], {})
        self.assertEqual(c["action_gaps"], {})

    def test_adjusted_requires_consistent_raw_witness(self):
        d = self.days
        adjusted = ("Q", None, (("a", "source", "vendor_split_adjusted"), 88, 1), "", True)
        raw = {"a": {d[1]: (12, 13, 0, 1, "t3_raw", "id"),
                     d[2]: (14, 15, 1, 1, "t3_raw", "id")}}
        tape, c = self.project(dict.fromkeys(d, adjusted), {}, raw=raw)
        self.assertEqual([x["price"] for x in tape], [12, 13])
        self.assertIn("a", c["action_gaps"][d[2]])
        self.assertEqual(c["missing_prices"]["close"], 5)
        self.assertNotIn(d[1], c["action_gaps"])

    def test_verified_split_and_cash_and_unsupported_events(self):
        d = self.days
        gap = "distribution_share_basis_or_event_unverified"
        items = {d[1]: ("Q", 10, None, "non_neutral_split", True),
                 d[2]: ("Q", 9, None, gap, True), d[3]: ("Q", 9, None, gap, True)}
        quotes = {day: (10, 11) for day in d}
        actions = {("a", d[1]): (2, "id"), ("a", d[2]): (1, "id")}
        distributions = {("a", d[2]): dict(amount="1", pay_at=self.sessions[d[4]][1].isoformat())}
        tape, c = self.project(items, quotes, actions=actions, distributions=distributions)
        opens = [x for x in tape if x["kind"] == "open"]
        self.assertEqual(len(opens), 2)
        self.assertEqual(opens[0]["split_ratio"], 2)
        self.assertEqual(opens[1]["dividend_category"], "us_ordinary_treaty")
        self.assertEqual(opens[1]["pay_at"], d[4] + "T20:00:00+00:00")
        self.assertIn("a", c["action_gaps"][d[3]])
        self.assertIn("a", c["action_gaps"][d[4]])

    def test_native_split_rights_survive_a_missing_original_quote(self):
        from tickmark import t7_action_repair as repair
        item = ("Q",None,None,repair.SPLIT,True)
        action = (4,repair.CHECKED_SPLIT + "id")
        self.assertEqual(prices._quote(item,None,None,action,None)[:3], (None,None,4))
        self.assertEqual(prices._quote(item,None,None,action,None,original=(18,20))[:3], (18,20,4))
        self.assertIsNone(prices._quote(item,None,None,(4,"unverified"),None,original=(18,20))[0])
        self.assertIsNone(prices._quote(None,None,None,action,None,carry=True,original=(18,20))[0])

    def test_paid_withholding_terms_preserved(self):
        d = self.days
        key = "a",d[1]
        cash = dict(amount="1.25",category="proxy_cash",withholding_rate="0.06",evidence="source",
                    pay_at=self.sessions[d[4]][1].isoformat())
        tape,_ = self.project({d[1]:("Q",9,None,"distribution_share_basis_or_event_unverified",True)},
                              {}, actions={key:(1,"proof")}, distributions={key:cash})
        event = tape[0]
        self.assertEqual((event["dividend_category"],event["withholding_rate"]), ("proxy_cash","0.06"))
        self.assertEqual(event["action_evidence"],"source")

    def test_invalid_time_and_cross_boundary_rejected(self):
        for t in ("2024-05-23T20:04:59+00:00", "2026-01-02T21:05:00+00:00"):
            with self.assertRaises(ValueError):
                prices._schedule(self.sessions, [dict(self.request, as_of=t)], self.source)
        with self.assertRaises(ValueError):
            prices.provenance(None, "2026-01-02")
        last = dict(self.request, as_of=self.days[-2] + "T20:05:00+00:00")
        _, _, opens, excluded, _ = prices._schedule(self.sessions, [self.request, last], self.source)
        self.assertEqual(list(opens), [self.days[0]])
        self.assertEqual(list(excluded), [self.days[-2]])

    def test_post_membership_quotes_are_for_marking_and_sales_only(self):
        d = self.days
        items = {d[0]: self.item, d[2]: ("Q", 22, None, "", False), d[4]: self.item}
        raw = {"a": {d[1]: (12, 13, 0, 1, "t5_raw", "id"),
                     d[2]: (22, 23, 0, 1, "t5_raw", "id"),
                     d[3]: (25, 26, 0, 1, "t3_raw", "id")}}
        tape, c = self.project(items, {d[0]: (11, 12), d[4]: (27, 28)}, raw=raw)
        self.assertEqual(c["carry_only"], {d[i]: ["a"] for i in (1, 2, 3)})
        self.assertEqual([x["price"] for x in tape if x.get("carry_only")], [12, 13, 22, 23, 25, 26])
        self.assertEqual(c["action_gaps"], {d[5]: ["a"]})
        before = next(x for x in tape if x.get("carry_only"))
        raw["a"][d[1]] = (12, None, 0, 1, "t5_raw", "id")
        raw["a"][d[2]] = (77, 78, 0, 1, "t5_raw", "id")
        other, _ = self.project(items, {d[0]: (11, 12)}, raw=raw)
        self.assertEqual(before, next(x for x in other if x.get("carry_only")))

    def test_carry_rejects_unknown_actions_and_absent_identity(self):
        d = self.days
        raw = {"a": {d[0]: (9, 10, 0, 1, "t5_raw", "id"),
                     d[1]: (10, 11, 0, 1, "t5_raw", "id"),
                     d[3]: (88, 90, 0, 2, "t5_raw", "id"),
                     d[4]: (91, 92, None, 1, "t5_raw", "id"),
                     d[5]: (None, None, None, None, "conflict", None)}}
        tape, c = self.project({d[2]: self.item}, {d[2]: (12, 13)}, raw=raw)
        self.assertEqual([x["price"] for x in tape], [12, 13])
        self.assertEqual(c["carry_only"], {})
        self.assertEqual(c["action_gaps"], {d[i]: ["a"] for i in (1, 3, 4, 5)})

    def test_registered_supplement_uses_shared_conflict_rules(self):
        row = dict(cusip="a", session=self.days[1], open=10, close=11,
                   div_cash=0, split_factor=1, evidence="proof")
        def merged(base, additional):
            return prices._witnesses(None, [], {"a"}, base, additional)["a"][row["session"]]
        self.assertEqual(merged([], [row]), (10, 11, 0, 1, "supplemental_raw", "proof"))
        self.assertEqual(merged([row], [dict(row, close=12)])[:2], (10, None))
        self.assertEqual(merged([row], [dict(row, open=12)])[4], "conflict")
