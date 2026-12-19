"""Synthetic checks for historical corporate action admission."""
from datetime import datetime
import unittest

from tickmark import t7_action_repair as repair


class TestActionRepair(unittest.TestCase):
    def setUp(self):
        self.day, self.pay = "2024-06-10", "2024-06-18"
        self.key = ("TEST", self.day)
        self.sessions = {d: tuple(datetime.fromisoformat(d + t + "+00:00") for t in ("T13:30", "T20:00"))
                         for d in (self.day, self.pay)}
        self.row = dict(cusip="TEST", traded_cusip="TEST", traded_ticker="EX", date=self.day,
                        source_kind="native", dividend_event_ids="evt", splitFactor=1, divCash=2.5,
                        split_day_status="no_split_observed_in_checked_sources", split_event_id="",
                        official_new_per_old=None, dividend_verification_statuses="exchange_record", partition="proof")
        self.div = dict(event_id="evt", holding_cusip="TEST", traded_cusip="TEST", symbol="EX",
                        verification_status="exchange_record", distribution_type="cash_unspecified",
                        cash_per_share="2.50", currency="USD", amounts_disagree="0", source_amounts_json="{}",
                        record_date=self.day, pay_date=self.pay, ex_date=self.day)
        self.official = dict(asset="TEST", symbol="EX", ex_date=self.day, announced="2024-05-01",
                             record_date=self.day, pay_date=self.pay, amount="2.50", event_id="evt")
        self.raw = (30, 32, 2.5, 1, "raw", "proof")

    def cash(self, *, issuer=None, legacy=None, exceptions=None):
        return repair._cash(self.key, [self.row], self.raw, self.div, self.sessions,
                            {self.key: issuer}, {self.key: legacy}, exceptions or {})[0]

    def test_no_tax_class_no_pretended_treaty_or_payment(self):
        self.assertEqual(self.cash()["category"], "proxy_cash")
        self.div["pay_date"] = ""
        self.assertIsNone(self.cash())
        fixed = self.cash(issuer=self.official)
        self.assertEqual(fixed["pay_at"], self.pay + "T20:00:00+00:00")
        self.assertEqual(fixed["category"], "us_ordinary_treaty")

    def test_issuer_can_corroborate_original_share_when_no_archive(self):
        self.raw = None
        self.assertIsNone(self.cash())
        self.assertEqual(self.cash(issuer=self.official)["amount"], "2.50")
        self.row["divCash"] = 2.4
        self.assertIsNone(self.cash(issuer=self.official))

    def test_reject_special_and_conflicting_or_mistimed_evidence(self):
        self.assertIsNone(self.cash(issuer=dict(self.official, asset="OTHER")))
        self.assertIsNone(self.cash(issuer=dict(self.official, amount="2.49")))
        self.assertIsNone(self.cash(issuer=dict(self.official, pay_date="2026-01-02")))
        self.div["distribution_type"] = "special_cash"
        self.assertIsNone(self.cash(issuer=self.official))
        with self.assertRaises(ValueError):
            repair.provenance(None, "2026-02-01")

    def test_verified_issuer_rate_only_applies_after_documentation(self):
        terms = dict(ticker="EX", dividend_category="partial", withholding_rate="0.03")
        def rate(date):
            return self.cash(issuer=self.official, exceptions={"TEST": [(date, terms)]})["withholding_rate"]
        self.assertEqual(rate("2024-04-30"), "0.03")
        self.assertEqual(rate("2023-12-31"), "0.10")
        self.assertEqual(rate("2024-05-02"), "0.10")

    def test_split_ratio_is_not_the_adjusted_vendor_quote(self):
        row = dict(self.row, divCash=0, dividend_event_ids="", split_day_status="verified_split",
                   full_session_within_disclosure_window=True, split_event_id="split-1",
                   official_new_per_old=4, splitFactor=4)
        key = ("TEST", self.day)
        self.assertEqual(repair._verified_split(key, [row], None)[0], 4)
        self.assertIsNone(repair._verified_split(key, [row], self.raw))
        self.assertIsNone(repair._verified_split(key, [dict(row, official_new_per_old=2)], None))
        self.assertIsNone(repair._verified_split(key, [dict(row, traded_cusip="OTHER")], None))

    def test_rejected_split_needs_independent_neutral_witness(self):
        row = dict(self.row, divCash=0, dividend_event_ids="", split_day_status="vendor_split_rejected")
        rejection = dict(traded_cusip="TEST", symbol="EX", vendor_event_day=self.day)
        raw = (30, None, 0, 1, "raw", "proof")
        self.assertTrue(repair._neutral([row], raw, rejection))
        self.assertFalse(repair._neutral([row], self.raw, rejection))
        self.assertFalse(repair._neutral([row], raw, dict(rejection, symbol="OTHER")))
        self.assertFalse(repair._neutral([row], None, rejection))
