import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tickmark import pipeline, storage, t8_portfolio as portfolio
from tickmark.__main__ import main
from tickmark.layout import Layout


class PortfolioComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Layout(*(Path(tmp.name) / p for p in ("source", "data", "training", "results", "analysis", "sealed")))
        context = patch.object(pipeline, "LAYOUT", self.project)
        context.start()
        self.addCleanup(context.stop)

    def cli(self, action):
        with patch.object(sys, "argv", ["tickmark", action, "--target", "T8"]):
            return main()

    def registration(self):
        root = portfolio._engineering_registration(self.project)
        return storage.read(root / portfolio.MANIFEST)

    def run_spec(self, spec):
        releases = portfolio._settings(self.project, spec, "engineering")
        return portfolio._run(self.project, "engineering", spec, releases)

    def test_public_route_reports_native_plans_attribution_and_cache(self):
        state, code = self.cli("status")
        self.assertEqual((code, state["ready"], state["observation_rows_read"]), (0, False, 0))
        self.assertIn(portfolio.MANIFEST, state["missing"][0])
        self.assertEqual(self.cli("train")[1], 2)
        result, code = self.cli("acceptance")
        self.assertEqual((code, result.get("fit_count"), result.get("replay_count")), (0, 0, 3), result)
        self.assertFalse(self.project.formal.exists())
        report = storage.read(result["report_path"])
        self.assertEqual((report["scope"], report["kind"], report["classification"]),
                         ("engineering", "synthetic", "engineering_synthetic"))
        self.assertEqual(report["study_registration_classification"], "exploratory_development")
        self.assertEqual(report["common_coverage"], dict(full_tradable=3, evidenced=3, common_account_return_available=True))
        self.assertEqual(report["tested_component_replacements"], ["T7"])
        self.assertEqual(report["untested_components"], ["T1", "T2", "T3", "T4", "T5", "T6"])
        full = report["branches"]["full"]
        self.assertGreater(full["mean_equity_exposure_fraction"], 0)
        self.assertAlmostEqual(full["reconciliation"]["residual"], 0, places=5)
        pair = report["comparisons"]["full_vs_equal"]
        self.assertEqual(pair["uncertainty"]["status"], "insufficient_paired_dates")
        self.assertAlmostEqual(pair["after_tax_delta"], full["metrics"]["nav_after_tax"]
                               - report["branches"]["equal"]["metrics"]["nav_after_tax"])
        self.assertNotEqual(pair["after_tax_delta"], 0)
        case = pair["first_plan_divergence"]
        self.assertEqual(case["asset"], "A")
        for path in case["paths"]:
            linked = path["first_fill"]
            self.assertEqual(path["plan_id"], linked["plan_id"])
            self.assertTrue(linked["order_id"] and linked["fill_id"])
            self.assertTrue(any(event["id"] == linked["fill_id"] for event in storage.read_lines(path["journal"])))
        curve = storage.read_lines(result["curve_path"])
        self.assertEqual(curve[-1]["nav_after_tax_usd"]["full"], full["metrics"]["nav_after_tax"])
        with patch("tickmark.replay.replay_t7_publication", side_effect=AssertionError("recomputed M4 ledger")):
            again, code = self.cli("acceptance")
        self.assertEqual(code, 0, again)
        self.assertEqual((result["comparison_id"], 0, 0, 0), (again["comparison_id"], again["incremental_bytes"],
                                                              again["evaluation_count"], again["replay_count"]))

    def test_identical_paths_have_no_attribution(self):
        spec = self.registration()
        baseline, full, _ = spec["branches"]
        baseline.update(variant=full["variant"], components=full["components"])
        out = self.run_spec(spec)
        pair = storage.read(out["report_path"])["comparisons"]["full_vs_baseline"]
        self.assertEqual(out["replay_count"], 2)
        self.assertEqual((pair["after_tax_delta"], pair["mean_daily_net_difference_bps"],
                          pair["first_plan_divergence"]), (0.0, 0.0, None))

    def test_reject_post_outcome_change_and_declared_unconsumed_sources(self):
        spec = self.registration()
        self.run_spec(spec)
        retro = copy.deepcopy(spec)
        retro["scenario"] = next(k for k in portfolio.account.COST_SCENARIOS if k != "normal")
        with self.assertRaisesRegex(ValueError, "already frozen"):
            self.run_spec(retro)
        fake = copy.deepcopy(spec)
        fake["study_id"] = "fabricated_source"
        for b in fake["branches"]:
            b["components"]["T1"] = "a-different-release"
        with patch.object(pipeline, "evaluate_position", side_effect=AssertionError("unbound branch replay")):
            with self.assertRaisesRegex(ValueError, "consumed T7 publication"):
                self.run_spec(fake)
        fake = copy.deepcopy(spec)
        fake["branches"][2]["components"]["T4"] = "unbound_timing_forecast"
        with self.assertRaisesRegex(ValueError, "T4/T5 component"):
            self.run_spec(fake)

    def test_reject_changed_account_calendar_cost_or_multiple_replacements(self):
        source = self.registration()
        for field, value in (("initial_cash_usd", 1), ("exclusive_cutoff", "2026-01-02"),
                             ("end_at", "2026-01-01T12:00:00Z")):
            trial = dict(source, **{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_spec(trial)
        for key, value in (("scenario", "normal"), ("execution_inputs", source["execution_inputs"])):
            variant = copy.deepcopy(source)
            variant["branches"][2][key] = value
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "branch fields"):
                self.run_spec(variant)
        wrong = copy.deepcopy(source)
        wrong["branches"][2]["components"]["T1"] = "changed-as-well"
        with self.assertRaisesRegex(ValueError, "change exactly"):
            self.run_spec(wrong)
        wrong = dict(source, end_at="2025-02-06T21:00:00Z")
        with self.assertRaisesRegex(ValueError, "account dates"):
            self.run_spec(wrong)

    def test_two_t3_branches_replay_without_volume(self):
        from tickmark import t7_position

        spec = self.registration()
        baseline, candidate, _ = spec["branches"]
        candidate.update(variant="fixed_equal", components=dict(baseline["components"], T3="fixture-t3-alternative"))
        root = self.project.path("training", "engineering", "fixtures", "paired-t3-input")
        t7_position._fixture(root)
        header = storage.read(root / t7_position.MANIFEST)
        header["sources"]["T3"] = candidate["components"]["T3"]
        part = header["partitions"][0]
        path = root / part["path"]
        [row] = storage.read_lines(path)
        row["scores"]["B"] = -1
        storage.write_lines(path, [row])
        part["sha256"] = storage.file_hash(path)
        storage.write(root / t7_position.MANIFEST, header)
        delivery, parts, limit = t7_position._delivery(root, pipeline.CUTOFF, "synthetic")
        candidate["run_id"] = t7_position._publish(self.project, "engineering", delivery, parts, limit)["run_id"]

        folder = self.project.path("results", "engineering", "execution_inputs", spec["execution_inputs"])
        rows = storage.read_lines(folder / "roster.jsonl")
        tape = storage.read_lines(folder / "tape.jsonl")
        for event in tape:
            if event["kind"] == "open":
                event["volume"] = None
        admission = storage.read(folder / "manifest.json")["admission"]
        bundle, _ = pipeline._bundle("engineering", rows, tape, admission=admission)
        spec.update(study_id="paired-t3-price-only", branches=[baseline, candidate], paired_component="T3",
                    execution_inputs=bundle, execution_model="price_only")
        wrong = copy.deepcopy(spec)
        wrong["branches"][1]["components"]["T2"] = "unexpected-change"
        with self.assertRaisesRegex(ValueError, "change exactly"):
            self.run_spec(wrong)
        result = self.run_spec(spec)
        report = storage.read(result["report_path"])
        self.assertEqual(report["tested_component_replacements"], ["T3"])
        pair = report["comparisons"]["full_vs_baseline"]
        self.assertEqual(pair["component"], "T3")
        self.assertIsNotNone(pair["after_tax_delta"])
        for branch in report["branches"].values():
            self.assertEqual(branch["metrics"]["execution_model"], "price_only")
            self.assertIsNone(branch["metrics"]["capacity_shortfall_notional"])

    def test_missing_common_coverage_requires_separate_preregistered_accounts(self):
        from tickmark import t7_position
        spec = self.registration()
        folder = self.project.path("results", "engineering", "execution_inputs", spec["execution_inputs"])
        rows = storage.read_lines(folder / "roster.jsonl")
        tape = storage.read_lines(folder / "tape.jsonl")
        for bar in tape:
            if bar["asset"] == "C" and bar["kind"] == "open":
                bar["volume"] = None
        admission = storage.read(folder / "manifest.json")["admission"]
        spec["execution_inputs"], _ = pipeline._bundle("engineering", rows, tape, admission=admission)
        first = self.run_spec(spec)
        report = storage.read(first["report_path"])
        missing = report["comparisons"]["full_vs_equal"]["common_support_result"]
        self.assertEqual((missing["evidenced"], missing["after_tax_delta_usd"]), (2, None))
        self.assertEqual(missing["source"], "requires_registered_common_support_replay")

        root = self.project.path("training", "engineering", "fixtures", "common-t7-input")
        t7_position._fixture(root)
        header = storage.read(root / t7_position.MANIFEST)
        part = header["partitions"][0]
        source = root / part["path"]
        [row] = storage.read_lines(source)
        for field in ("scores", "sectors"):
            del row[field]["C"]
        storage.write_lines(source, [row])
        part["sha256"] = storage.file_hash(source)
        storage.write(root / t7_position.MANIFEST, header)
        delivery, parts, limit = t7_position._delivery(root, pipeline.CUTOFF, "synthetic")
        released = t7_position._publish(self.project, "engineering", delivery, parts, limit)
        reduced_rows = [r for r in rows if r["asset"] != "C"]
        key, _ = pipeline._bundle("engineering", reduced_rows, tape, admission=admission)
        spec.update(study_id="separate-common-accounts", common_support=dict(
            execution_inputs=key, position_runs={b["name"]: released["run_id"] for b in spec["branches"]}))
        out = self.run_spec(spec)
        rep = storage.read(out["report_path"])
        pair = rep["comparisons"]["full_vs_equal"]
        self.assertEqual(pair["status"], "not_evaluable")
        separate = storage.read(rep["common_support_report"])
        self.assertEqual(pair["common_support_result"]["after_tax_delta_usd"],
                         separate["comparisons"]["full_vs_equal"]["after_tax_delta"])
        self.assertEqual(pair["common_support_result"]["source"], "separate_frozen_accounts")
        tape[0]["price"] = 23
        changed, _ = pipeline._bundle("engineering", reduced_rows, tape, admission=admission)
        spec["common_support"]["execution_inputs"] = changed
        with patch.object(pipeline, "evaluate_position", side_effect=AssertionError("incomparable tape")):
            with self.assertRaisesRegex(ValueError, "valuation or execution tape"):
                self.run_spec(spec)

    def test_paired_intervals_use_synchronous_dates_with_family_adjustment(self):
        n = 24
        days = [f"2025-04-{i+1:02}" for i in range(n)]
        start = 100.0
        config = dict(initial_cash_usd=start, branches=[
            dict(name="a", role="complete"), dict(name="b", role="baseline"),
            dict(name="c", role="replacement", replaced="T7")])
        branches = {}
        for name, growth in (("a", 1.001), ("b", 1.0), ("c", 1.001)):
            values = {k: start * growth**(i+1) for i,k in enumerate(days)}
            terminal = values[days[-1]]
            branches[name] = dict(name=name, navs=values, covered={"A"}, coverage={"full_eligible":1},
                                  clocks=days, legs={}, metrics=dict(nav_after_tax=terminal, nav_after_cost=terminal,
                                  nav_gross=terminal, evaluation_status="evaluable"))
        result = portfolio._comparisons(config, branches)
        for name, value in (("a_vs_b", 10.0), ("a_vs_c", 0.0)):
            pair = result[name]
            self.assertAlmostEqual(pair["mean_daily_net_difference_bps"], value)
            self.assertEqual(pair["uncertainty"]["status"], "estimated")
            bounds = pair["uncertainty"]["moving_block_95pct_family_intervals"]["5"]
            for x in bounds:
                self.assertAlmostEqual(x, value)


if __name__ == "__main__":
    unittest.main()

