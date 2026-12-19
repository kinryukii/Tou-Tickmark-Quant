"""Synthetic regressions at the T8 producer/reader boundary."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tickmark import storage, t8_data
from tickmark.t8_fixture import write_fixture


class T8DataTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def rows(self, *, mutate=None, count=1):
        write_fixture(self.root, count=count, mutate=mutate)
        meta = t8_data.preflight(self.root)
        return list(t8_data.iter_t8(self.root, delivery_id=meta["delivery_id"]))

    def test_complete_panel_and_maturity(self):
        rows = self.rows(count=2)
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({row["sample_id"] for row in rows}), 20)
        self.assertTrue(all(row["panel_size"] == 10 for row in rows))
        self.assertEqual({row["action_kind"] for row in rows}, set(t8_data.KINDS))
        self.assertEqual({row["y"] for row in rows if row["action_kind"] == "maintain"}, {0.0})
        self.assertTrue(all(len(row["features"]) == len(t8_data.FEATURES) for row in rows))
        self.assertTrue(all(row["features_available_at"] <= row["decision_at"] < row["end_at"]
                            <= row["label_available_at"] for row in rows))
        self.assertEqual(rows[0]["end_at"][:10], "2024-01-17")

    def test_shared_target_partial_full_and_maintain(self):
        rows = self.rows()
        by_kind = [r for r in rows if r["action_kind"] == "buy" and r["asset"] == "BBB"]
        self.assertEqual([r["action_spec"]["target_fraction"] for r in by_kind], ["0.5", "1"])
        self.assertAlmostEqual(float(by_kind[0]["action_spec"]["buy_qty"]) * 2,
                               float(by_kind[1]["action_spec"]["buy_qty"]), places=5)
        cash = t8_data.FEATURES.index("target_cash_weight")
        equity = t8_data.FEATURES.index("target_equity_weight")
        self.assertEqual(len({(r["features"][cash], r["features"][equity]) for r in rows}), 1)
        self.assertAlmostEqual(rows[0]["features"][cash] + rows[0]["features"][equity], 1.)
        gap = t8_data.FEATURES.index("primary_target_minus_committed_weight")
        self.assertGreater(by_kind[0]["features"][gap], 0)
        reduce = next(r for r in rows if r["action_kind"] == "reduce")
        self.assertLess(reduce["features"][gap], 0)
        switch = next(r for r in rows if r["action_kind"] == "switch")
        self.assertLess(switch["features"][t8_data.FEATURES.index("other_sell_target_minus_committed_weight")], 0)

    def test_position_version_account_and_clock(self):
        def late(panel):
            panel["position_target"]["as_of"] = "2024-01-10T18:00:00+00:00"

        def wrong_fraction(panels):
            panel = panels[0]
            spec = panel["actions"][-1]["spec"]
            spec["target_fraction"] = "0.5"

        for mutate in (
            lambda p: p.pop("position_target"),
            lambda p: p.update(position_target={"output": "volume_q20_shares", "prediction": 1000}),
            lambda p: p["position_target"].update(account_id="another-account"),
            lambda p: p["position_target"].update(cash_weight=1.0),
            lambda p: p["position_target"].update(available_at="2024-01-10T18:00:00+00:00"),
            lambda p: p["position_target"].update(scope="development"),
            lambda p: p["position_target"].update(run_id="unfrozen-run"),
            lambda p: p["position_target"].update(variant="fixed_equal"),
            lambda p: p["position_target"].update(method="rank_tilt"),
            lambda p: p["position_target"].update(sources={"unverified": "yes"}),
            lambda p: p["projections"]["BBB"]["oof"].update(T7=p["position_target"]),
            late,
        ):
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.rows(mutate=lambda panels: mutate(panels[0]))

        # Re-sign the action inventory to reach the quantity-to-target check.
        changed = []
        def capture(panels):
            wrong_fraction(panels)
            changed.extend(item["spec"] for item in panels[0]["actions"])
        def update_calendar(calendar):
            schedule = next(day["panels"][0] for day in calendar if day["panels"])
            schedule["actions_digest"] = storage.digest(sorted(changed, key=lambda s: s["action_id"]))
        write_fixture(self.root, count=1, mutate=capture, calendar_mutate=update_calendar)
        with self.assertRaisesRegex(ValueError, "target fraction"):
            list(t8_data.iter_t8(self.root))

    def test_matches_the_original_published_t7_weights_before_training(self):
        from tickmark import layout, t7_position

        project = layout.Layout(*(self.root / key for key in ("source", "data", "training", "results", "analysis", "sealed")))
        root = project.path("training", "engineering", "fixtures", "t8-with-t7")
        def read():
            state = t8_data.preflight(root, project=project, scope="engineering")
            self.assertTrue(state["ready"], state)
            return list(t8_data.iter_t8(root, project=project, scope="engineering",
                                        position_sha256=state["position_sha256"]))

        write_fixture(root, count=2, project=project)
        self.assertEqual(len(read()), 20)
        with patch("tickmark.replay.iter_position_targets", side_effect=AssertionError("read beyond cutoff")):
            narrowed = t8_data.preflight(root, cutoff="2024-12-31", project=project, scope="engineering")
            self.assertFalse(narrowed["ready"])
            with self.assertRaises(ValueError):
                list(t8_data.iter_t8(root, cutoff="2024-12-31", project=project, scope="engineering"))

        def forge(panels):
            p = panels[0]["position_target"]
            p["asset_weights"]["AAA"] += 0.02
            p["asset_weights"]["BBB"] -= 0.02
            t7_position.validate_target(p, account_id=p["account_id"], decision_at=p["as_of"])
        write_fixture(root, count=2, project=project, mutate=forge)
        with self.assertRaisesRegex(ValueError, "differs from the original T7 publication"):
            read()

    def test_explicit_legacy_read_and_no_cross_version_fallback(self):
        write_fixture(self.root, count=1, legacy=True)
        self.assertTrue(t8_data.preflight(self.root, legacy=True)["ready"])
        self.assertFalse(t8_data.preflight(self.root)["ready"])
        rows = list(t8_data.iter_t8(self.root, legacy=True))
        self.assertEqual(len(rows[0]["features"]), len(t8_data.LEGACY_FEATURES))
        self.assertEqual(rows[0]["feature_version"], t8_data.LEGACY_FEATURE_VERSION)
        self.assertIn("primary_volume_q20_shares", t8_data.LEGACY_FEATURES)
        self.assertNotIn("primary_volume_q20_shares", t8_data.FEATURES)

    def test_missing_future_label_and_historical_projection(self):
        def mutate(panels):
            panels[0]["actions"][-1].update(replay=None, label_missing_reason="receipt unavailable")
            panels[0]["projections"]["AAA"].update(minute=None, missing_reason="minute outage")
        rows = self.rows(mutate=mutate)
        self.assertEqual(len(rows), 10)
        self.assertIsNone(rows[-1]["y"])
        self.assertTrue(all(r["features"] is None for r in rows if r["action_kind"] in ("switch", "reduce", "hold")))
        self.assertTrue(all(r["features"] is not None for r in rows if r["action_kind"] == "buy"))

    def test_corrupted_receipts_and_partial_inventory(self):
        def forge(panels):
            replay = panels[0]["actions"][-1]["replay"]
            replay["nav_after_tax_usd"] = "100000000"
            replay["replay_receipt"] = storage.digest({k: v for k, v in replay.items() if k != "replay_receipt"})

        changes = [
            (forge, "event-replayed"),
            (lambda panels: panels[0]["actions"].pop(), "action inventory"),
            (lambda panels: panels.clear(), "missing frozen"),
            (lambda panels: panels.append(panels[0]), "duplicate"),
            (lambda panels: panels[0]["projections"]["BBB"]["limits"].update(capacity_qty=0), "capacity"),
            (lambda panels: panels[0]["projections"]["AAA"]["oof"]["T6"].update(
                train_labels_through=panels[0]["decision_at"]), "OOF"),
        ]
        for change, msg in changes:
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, msg):
                self.rows(mutate=change)

    def test_predicted_output_action_context_and_capacity(self):
        def stock_t5(panel):
            return panel["projections"]["AAA"]["oof"]["T5"]

        def add_unheld(panel):
            panel["projections"]["ETF"]["oof"]["T5"] = stock_t5(panel)

        def change_tax(panel):
            state = panel["state"]
            state["capital_tax_usd"] = "100000000"
            state["snapshot_receipt"] = storage.digest({k: v for k, v in state.items() if k != "snapshot_receipt"})

        changes = [
            (lambda p: p["projections"]["AAA"]["oof"]["T1"].update(output="cash_relative"), "OOF"),
            (lambda p: p["projections"]["AAA"]["oof"]["T3"].update(output="intraday_residual"), "OOF"),
            (lambda p: p["projections"]["AAA"]["oof"]["T6"].update(output="upside_q90"), "OOF"),
            (lambda p: stock_t5(p).update(state_id="another-holding"), "T5"),
            (add_unheld, "unheld"),
            (lambda p: p["actions"][-1]["execution_oof"]["sell"].update(side="buy"), "side"),
            (lambda p: p["actions"][-1]["execution_oof"]["buy"].update(quantity=999), "size"),
            (lambda p: p["projections"]["BBB"]["limits"].update(capacity_qty=10000), "participation"),
            (change_tax, "tax mismatch"),
        ]
        for change, reason in changes:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.rows(mutate=lambda panels: change(panels[0]))

    def test_unliquidated_paths_use_one_mark_table(self):
        from tickmark.account import Account

        def mark(panels):
            p = panels[0]
            state = p["state"]
            for item in p["actions"]:
                receipt = item["replay"]
                orders = {e["id"]: e["asset"] for e in receipt["events"] if
                          e["type"] == "order" and e["id"].startswith("liquidate-")}
                prices = {orders[e["order_id"]]: e["reference_price"] for e in receipt["events"]
                          if e["type"] == "fill" and e["order_id"] in orders}
                p["terminal_marks"] = dict(asof_at=receipt["end_at"], known_at=receipt["available_at"],
                                           valuation_version=receipt["valuation_version"], prices=prices)
                receipt["events"] = [e for e in receipt["events"] if
                                     e["id"] not in orders and e.get("order_id") not in orders]
                ledger = Account.replay(state["initial_cash_usd"], state["opening_events"] + receipt["events"])
                receipt["nav_after_tax_usd"] = ledger.snapshot(prices)["nav_after_tax"]
                receipt["replay_receipt"] = storage.digest({k: v for k, v in receipt.items() if k != "replay_receipt"})

        def divergent(panels):
            mark(panels)
            receipt = panels[0]["actions"][-1]["replay"]
            receipt["terminal_prices"] = {**panels[0]["terminal_marks"]["prices"], "AAA": "999"}
            receipt["replay_receipt"] = storage.digest({k: v for k, v in receipt.items() if k != "replay_receipt"})

        self.assertEqual(len(self.rows(mutate=mark)), 10)
        with self.assertRaisesRegex(ValueError, "share the frozen terminal prices"):
            self.rows(mutate=divergent)

    def test_preflight_does_not_open_partitions_or_admit_mixed_kind_or_boundary(self):
        manifest = write_fixture(self.root, count=1)
        path = self.root / t8_data.MANIFEST
        with patch.object(t8_data, "_records", side_effect=AssertionError("observation read")):
            self.assertTrue(t8_data.preflight(self.root)["ready"])
            self.assertFalse(t8_data.preflight(self.root, cutoff="2024-01-11")["ready"])
            manifest["partitions"][0]["kind"] = "real"
            storage.write(path, manifest)
            self.assertFalse(t8_data.preflight(self.root)["ready"])


if __name__ == "__main__":
    unittest.main()
