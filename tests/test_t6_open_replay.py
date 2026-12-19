"""Hand-check the T6 I/T/R clock, fills and common-terminal accounting."""
import unittest
from datetime import datetime, timedelta, timezone

from tickmark.t6_open_replay import replay_open_buy


BASE = datetime(2025, 6, 2, 13, 32, tzinfo=timezone.utc)
ASSET = {"asset": "SYNTH", "session": "2025-06-02"}
OPENING = {**ASSET, "opened_at": BASE, "available_at": BASE, "abnormal": True, "release_price": 102.5}
INTENT = {**ASSET, "order_id": "ORDER", "evidence": "engineering", "side": "buy", "kind": "ordinary",
          "order_type": "market", "generated_at": BASE - timedelta(minutes=20),
          "earliest_at": BASE - timedelta(minutes=2), "latest_start_at": BASE + timedelta(minutes=15),
          "expires_at": BASE + timedelta(minutes=20), "close_at": BASE + timedelta(minutes=388),
          "quantity": 100, "quantities_available_at": BASE, "auction_filled": 20, "uncontrollable": 10,
          "allows_limit": True, "allows_partial_at_expiry": True}
POLICY = {"version": "synthetic-1", "fee_bps": 10, "lot": 1, "participation": 1,
          "freshness_seconds": 2, "latency_seconds": 0}


def snapshot(minute, ask, size, liquidity, *, lag=0, state="trading"):
    observed = BASE + timedelta(minutes=minute)
    return {**ASSET, "observed_at": observed, "available_at": observed + timedelta(seconds=lag),
            "state": state, "ask": ask, "ask_size": size, "ask_liquidity_id": liquidity,
            "bid": ask - 2, "bid_size": 100, "bid_liquidity_id": "b-" + liquidity}


def run(tape, *, intent=INTENT, opening=OPENING, policy=POLICY, terminal=110, through=20):
    return replay_open_buy(intent, opening, iter(tape), policy, close_price=terminal,
                           covered_from=BASE - timedelta(minutes=1),
                           covered_through=BASE + timedelta(minutes=through))


class OpenReplayTests(unittest.TestCase):
    def test_delayed_open_partial_and_opportunity_cost(self):
        result = run([snapshot(-1, 100, 100, "pre-open"), snapshot(0, 109, 100, "open"),
                      snapshot(6, 102.4, 0, "no-depth"), snapshot(7, 102.5, 20, "retreat"),
                      snapshot(8, 102.5, 20, "retreat"), snapshot(10, 107, 100, "wait"),
                      snapshot(12, 102.2, 15, "new-depth")])
        self.assertEqual(result["status"], "paired")
        self.assertEqual(result["t0"], BASE.isoformat())
        self.assertEqual(result["reference"], 108)
        self.assertEqual(result["release_at"], (BASE + timedelta(minutes=7)).isoformat())
        paths = result["paths"]
        self.assertEqual(paths["I"]["known_fill_quantity"], 70)
        self.assertEqual(paths["T"]["wait_seconds"], 600)
        self.assertEqual(paths["R"]["known_fill_quantity"], 35)
        self.assertEqual(paths["R"]["remaining_quantity"], 35)
        self.assertEqual(paths["R"]["unfilled_opportunity"], 70)
        self.assertEqual([fill["liquidity_id"] for fill in paths["R"]["fills"]], ["retreat", "new-depth"])
        fees = (20 * 102.5 + 15 * 102.2) * .001
        expect = 10000 * (20 * (102.5 - 108) + 15 * (102.2 - 108) + fees + 35 * (110 - 108)) / (70 * 108)
        self.assertAlmostEqual(paths["R"]["cost_bps"], expect)
        self.assertAlmostEqual(result["all_intent_increment_bps"], paths["I"]["cost_bps"] - expect)

    def test_after_ten_minutes_wait_for_release_and_respects_rebound_during_latency(self):
        replay = run([snapshot(0, 109, 100, "open"), snapshot(10, 107, 100, "wait"),
                      snapshot(11, 102.50, 75, "retreat"), snapshot(11 + 1 / 60, 103, 100, "rebound"),
                      snapshot(12, 102.4, 100, "halt", state="halted"),
                      snapshot(13, 102.4, 100, "resumed")], policy={**POLICY, "latency_seconds": 1})
        returned = replay["paths"]["R"]
        self.assertEqual(returned["wait_seconds"], 660)
        self.assertEqual(returned["submitted_at"], (BASE + timedelta(minutes=11, seconds=1)).isoformat())
        self.assertEqual([fill["liquidity_id"] for fill in returned["fills"]], ["resumed"])

    def test_deadline_no_return_requires_coverage_and_books_rally(self):
        tape = [snapshot(0, 109, 100, "open"), snapshot(10, 107, 100, "wait"),
                snapshot(16, 101, 100, "too-late")]
        complete = run(tape)
        self.assertTrue(complete["deadline_no_return"])
        self.assertEqual(complete["paths"]["R"]["remaining_quantity"], 70)
        self.assertEqual(complete["paths"]["R"]["renewed_rally_missed_amount"], 140)
        self.assertEqual(complete["paths"]["R"]["cost_bps"], 10000 * (110 - 108) / 108)
        incomplete = run(tape, through=12)
        self.assertIsNone(incomplete["deadline_no_return"])
        self.assertIsNone(incomplete["paths"]["R"]["remaining_quantity"])
        self.assertEqual(incomplete["status"], "execution_evidence_incomplete")

    def test_stale_or_late_reference_does_not_backfill(self):
        replay = run([snapshot(-1, 108, 100, "pre-open"), snapshot(0, 109, 100, "late", lag=1),
                      snapshot(2, 102.5, 100, "retreat")])
        self.assertEqual(replay["status"], "decision_reference_unavailable")
        self.assertIsNone(replay["reference"])
        self.assertIsNone(replay["paths"]["R"]["cost_bps"])
        self.assertEqual(replay["paths"]["R"]["known_fill_quantity"], 70)

    def test_original_order_limit_and_no_controlled_balance(self):
        limited = run([snapshot(0, 109, 100, "open"), snapshot(3, 102.4, 100, "release"),
                       snapshot(4, 101.75, 30, "allowed")],
                      intent={**INTENT, "order_type": "limit", "limit_price": 102.0})
        self.assertEqual(limited["paths"]["R"]["wait_seconds"], 180)
        self.assertEqual(limited["paths"]["R"]["known_fill_quantity"], 30)
        no_balance = run([], intent={**INTENT, "auction_filled": 90})
        self.assertEqual(no_balance["status"], "no_controllable_quantity")

    def test_unapproved_intent_retains_original_and_late_order_is_ineligible(self):
        tape = [snapshot(0, 109, 100, "open"), snapshot(3, 102, 100, "retreat")]
        result = run(tape, intent={**INTENT, "allows_partial_at_expiry": False})
        self.assertEqual(result["status"], "original_execution_unmodified")
        self.assertEqual(result["paths"]["I"], result["paths"]["R"])
        self.assertEqual(result["all_intent_increment_bps"], 0)
        self.assertEqual(run(tape, intent={**INTENT, "available_at": BASE})["status"],
                         "intent_not_frozen_before_open")


if __name__ == "__main__":
    unittest.main()
