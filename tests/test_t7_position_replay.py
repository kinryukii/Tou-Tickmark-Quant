import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tickmark import pipeline, replay, t7_position
from tickmark.account import Account
from tickmark.layout import Layout
from test_replay import bar, pred, time


class PositionReplayTests(unittest.TestCase):
    def setUp(self):
        self.rows = [pred(a, d, -1 if a == "A" else 99) for d in (3, 4) for a in ("A", "B")]
        self.meta = {r["sample_id"]: {"trade_eligible": True} for r in self.rows}
        self.tape = [bar(a, d, k, 10) for a in ("A", "B")
                     for d, k in ((3, "close"), (4, "open"), (4, "close"), (5, "open"),
                                  (5, "close"), (6, "open"), (10, "close"))]
        self.targets = [dict(t7_position.make_target("test", time(d, "21:00"), scores,
                       equity_budget=budget, method="rank_tilt"), variant="dynamic_rank_tilt")
                        for d, scores, budget in [(3, {"A": 2, "B": 1}, 0.6),
                                                  (4, {"A": 0, "B": 1}, 1)]]

    def run_targets(self, targets, **kwargs):
        return replay.replay_scores(self.rows, self.meta, self.tape, initial_cash=100, scenario="normal",
                                    position_targets=targets, account_id="test",
                                    target_variant="dynamic_rank_tilt", **kwargs)

    def test_direct_cash_weight_and_multiday_settlement(self):
        out = self.run_targets(self.targets)
        first = {r["asset"]: r for r in out["trace"] if r.get("fill_id") and r["at"] == time(4, "14:30")}
        self.assertAlmostEqual(first["A"]["target"], 2 * first["B"]["target"], places=5)
        self.assertEqual(first["A"]["target_weight"], 0.4)
        self.assertEqual(first["B"]["target_cash_weight"], 0.4)
        first_fills = [e for e in out["journal"] if e["at"] <= time(4, "14:30")]
        initial_fills = Account.replay(100, first_fills)
        self.assertAlmostEqual(float(initial_fills.available_cash),
                               40 - float(initial_fills.slippage + initial_fills.fees), places=5)
        second_buys = [r for r in out["trace"] if r["asset"] == "B" and r.get("side") == "buy"
                       and r.get("fill_id") and r["decision_at"] == time(4, "21:00")]
        self.assertEqual([r["at"] for r in second_buys], [time(5, "14:30")])
        plan = out["plans"][1]
        self.assertEqual({r["plan_id"] for r in second_buys}, {plan["plan_id"]})
        self.assertAlmostEqual(float(plan["legs"]["B"]["planned_quantity"]), second_buys[0]["filled_quantity"])
        # The next settlement credits cash, without authorizing a new B purchase.
        self.assertGreater(out["metrics"]["available_cash"], 39)
        ledger = Account.replay(100, out["journal"])
        self.assertEqual(ledger.positions["A"], 0)
        self.assertGreater(ledger.fees, 0)
        self.assertTrue(out["metrics"]["replay_verified"])

    def test_price_only_replay_ignores_window_volume_but_keeps_account_rules(self):
        liquid = self.run_targets(self.targets)
        price_only = self.run_targets(self.targets, execution_model="price_only")
        for event in self.tape:
            if event["kind"] == "open":
                event["volume"] = None
        missing = self.run_targets(self.targets)
        self.assertIn("missing_execution_volume", missing["metrics"]["evaluation_issues"])
        for volume in (None, 0, 1):
            for event in self.tape:
                if event["kind"] == "open":
                    event["volume"] = volume
            self.assertEqual(price_only, self.run_targets(self.targets, execution_model="price_only"))
        self.assertIsNone(price_only["metrics"]["capacity_shortfall_notional"])
        for key in ("nav_after_tax", "fees", "slippage", "available_cash", "trade_fill_count"):
            self.assertEqual(price_only["metrics"][key], liquid["metrics"][key])
        fills = [e for e in price_only["journal"] if e["type"] == "fill"]
        self.assertTrue(fills)
        self.assertTrue(all(e["execution_model"] == "price_only" and "market_volume" not in e for e in fills))

    def test_same_allocation_uses_each_paths_actual_holdings_and_cash(self):
        with patch.object(Account, "order_for_target", side_effect=AssertionError("M4 cannot size T7 orders")):
            normal = self.run_targets(self.targets)
            for event in self.tape:
                if event["asset"] == "A" and event["at"] == time(4, "14:30"):
                    event["price"] = 12
            gapped = self.run_targets(self.targets)
        self.assertEqual(normal["plans"][0], gapped["plans"][0])
        self.assertEqual(normal["plans"][1]["target_id"], gapped["plans"][1]["target_id"])
        self.assertNotEqual(normal["plans"][1]["plan_id"], gapped["plans"][1]["plan_id"])
        self.assertEqual(normal["plans"][1]["legs"]["A"]["side"], "sell")
        self.assertEqual(gapped["plans"][1]["legs"]["A"]["side"], "hold")
        self.assertTrue(any(r["status"] == "outside_planned_limit" and r["asset"] == "A" for r in gapped["trace"]))
        self.assertFalse(any(e["type"] == "fill" and e["order_id"] in
                             {o["id"] for o in gapped["journal"] if o["type"] == "order" and o["asset"] == "A"}
                             for e in gapped["journal"]))
        for out in (normal, gapped):
            plans = {p["plan_id"]: p for p in out["plans"]}
            for order in (e for e in out["journal"] if e["type"] == "order"):
                leg = plans[order["plan_id"]]["legs"][order["asset"]]
                self.assertEqual(order["side"], leg["side"])
                self.assertEqual(float(order["quantity"]), float(leg["planned_quantity"]))

    def test_partial_fills_only_retry_the_unfilled_plan_quantity(self):
        from decimal import Decimal
        self.rows = self.rows[:2]
        self.meta = {r["sample_id"]: {"trade_eligible": True} for r in self.rows}
        for event in self.tape:
            if event["asset"] == "A" and event["at"] == time(4, "14:30"):
                event["volume"] = 10
        out = self.run_targets(self.targets[:1])
        plan = out["plans"][0]
        orders = [e for e in out["journal"] if e["type"] == "order" and e["asset"] == "A"]
        fills = [e for e in out["journal"] if e["type"] == "fill" and
                 e["order_id"] in {o["id"] for o in orders}]
        quantity = Decimal(plan["legs"]["A"]["planned_quantity"])
        self.assertEqual(len(orders), 2)
        self.assertEqual(Decimal(orders[1]["quantity"]), quantity - Decimal(fills[0]["quantity"]))
        self.assertEqual(sum(Decimal(f["quantity"]) for f in fills), quantity)
        self.assertTrue(all(e["plan_id"] == plan["plan_id"] for e in orders + fills))

    def test_late_execution_confirmation_blocks_new_risk(self):
        for b in self.tape:
            if b["at"] == time(4, "14:30"):
                b["fill_report_at"] = time(5, "14:30")
        out = self.run_targets(self.targets)
        blocked = [r for r in out["trace"] if r["status"] == "unconfirmed_execution_state"]
        self.assertEqual({r["asset"] for r in blocked}, {"A", "B"})
        self.assertTrue(all(r["target_cash_weight"] == 0 and not r.get("plan_id") for r in blocked))
        self.assertEqual(len(out["plans"]), 1)

    def test_reject_unmatched_partial_future_or_mixed_panels(self):
        first, second = self.targets
        bad = [
            [first], [first, first], [first, dict(second, account_id="foreign")],
            [first, dict(second, as_of=time(5, "21:00"))],
            [first, dict(second, available_at=time(5, "14:30"))],
            [first, dict(second, asset_weights={"B": 1})],
            [first, dict(second, asset_weights={"A": 0, "B": 0.9, "C": 0.1})],
            [first, dict(second, variant="fixed_rank_tilt")],
            [first, dict(second, method="equal")],
            [dict(first, run_id="one"), dict(second, run_id="two")],
        ]
        for i, panel in enumerate(bad):
            with self.subTest(selection=i), self.assertRaises(ValueError):
                self.run_targets(panel)
        with self.assertRaises(ValueError):
            self.run_targets(self.targets, passive="SPY")

    def test_scoped_publication_selects_a_single_variant_and_checks_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Layout(*(Path(tmp) / n for n in ("src", "data", "training", "results", "analysis", "sealed")))
            with patch.object(pipeline, "LAYOUT", project):
                result, _ = t7_position.command("acceptance")
            release = result["publication"]
            rows = [dict(pred(a, 4, -1), decision_at="2025-02-04T21:05:00Z",
                         available_at="2025-02-05T14:30:00Z", end_at="2025-02-07T21:00:00Z")
                    for a in ("A", "B", "C")]
            meta = {r["sample_id"]: {"trade_eligible": True} for r in rows}
            tape = [{k: v.replace("2025-03-", "2025-02-") if isinstance(v, str) else v
                     for k, v in bar(a, d, kind, 10).items()}
                    for a in ("A", "B", "C") for d, kind in ((4, "close"), (5, "open"), (7, "close"))]
            def run(account_id="fixture"):
                return replay.replay_t7_publication(rows, meta, tape, project=project, scope="engineering",
                           run_id=release["run_id"], account_id=account_id, variant="dynamic_rank_tilt",
                           initial_cash=100, scenario="normal")
            out = run()
            fills = {r["asset"]: r for r in out["trace"] if r.get("fill_id")}
            self.assertEqual({a: r["target_weight"] for a, r in fills.items()}, {"A": .2, "B": .1, "C": .3})
            self.assertTrue(all(r["t7_run_id"] == release["run_id"] for r in fills.values()))
            from tickmark.__main__ import main
            import sys
            for row in rows:
                row.update(trade_eligible=True, benchmark="ETF", sector="tech", market="US",
                           baseline=None, rank=1)
            with patch.object(pipeline, "LAYOUT", project):
                admission = dict(scope="engineering", kind="synthetic", delivery_id="unit-fixture",
                                 cutoff="2026-01-01")
                key, _ = pipeline._bundle("engineering", rows, tape, admission=admission)
                args = ["tickmark", "replay-position", "--scope", "engineering",
                        "--execution-inputs", key, "--position-run", release["run_id"],
                        "--account-id", "fixture", "--variant", "dynamic_rank_tilt", "--cost", "normal"]
                with patch.object(sys, "argv", args):
                    report, code = main()
                    again, repeat_code = main()
                self.assertEqual((code, repeat_code, report["fit_count"]), (0, 0, 0))
                self.assertEqual(report["replay_id"], again["replay_id"])
                self.assertEqual((again["created"], again["incremental_bytes"]), (False, 0))
                from tickmark import storage
                folder = Path(report["replay_path"])
                plans = storage.read_lines(folder / "plans.jsonl")
                journal = storage.read_lines(folder / "journal.jsonl")
                self.assertEqual(len(plans), 1)
                self.assertEqual({e["plan_id"] for e in journal if e["type"] in ("order", "fill")}, {plans[0]["plan_id"]})
                self.assertEqual(storage.read(folder / "manifest.json")["files"]["plans.jsonl"],
                                 storage.file_hash(folder / "plans.jsonl"))
                self.assertEqual(report["metrics"]["evaluation_status"], "evaluable")
                manifest = project.path("results", "engineering", "execution_inputs", key, "manifest.json")
                from tickmark import storage
                header = storage.read(manifest)
                for declaration in (None, {**admission, "scope": "development"},
                                    {**admission, "cutoff": "2026-01-02"}):
                    altered = dict(header)
                    if declaration is None:
                        altered.pop("admission")
                    else:
                        altered["admission"] = declaration
                    storage.write(manifest, altered)
                    with patch.object(sys, "argv", args), patch.object(storage, "read_lines",
                             side_effect=AssertionError("unsafe payload read")), self.assertRaises(ValueError):
                        main()
                storage.write(manifest, header)
            with self.assertRaises(ValueError):
                run("different-account")
            with self.assertRaisesRegex(ValueError, "checksum"):
                next(replay.iter_position_targets(project, "engineering", release["run_id"], expected_sha256="0" * 64))
            with Path(release["path"]).open("ab") as f:
                f.write(b"{}\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                next(replay.iter_position_targets(project, "engineering", release["run_id"]))
            with self.assertRaisesRegex(ValueError, "checksum"):
                run()

