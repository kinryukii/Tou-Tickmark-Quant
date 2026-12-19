"""Synthetic preset, forecast handoff, full-scope guards and shared ledger integration."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tickmark import (account, layout, pipeline, storage, t3_backtest as bt, t3_backtest_rules as rules,
                      t3_backtest_sources as sources, t3_backtest_delivery as delivery,
                      t7_position as t7, t8_portfolio as t8)
from tickmark.__main__ import main

AT = "2025-02-04T21:05:00Z"
ENTRY = "2025-02-05T14:30:00Z"
END = "2025-02-07T21:00:00Z"
DAY = AT[:10]
REF = dict(cash_supplement="a"*64, industry="b"*64, daily_report="c"*64)


def data(group="XLK", n=4):
    # The input deliberately has no y, own, label availability or realized return.
    chart = SimpleNamespace(days=[DAY], clocks=[AT], starts=[0])
    g = SimpleNamespace(name=group, day=np.zeros(n, int), decision=np.array([AT]*n), rank=np.arange(1, n+1),
                        entry=np.array([ENTRY]*n), end=np.array([END]*n), fit=np.ones(n, bool),
                        shadow=np.zeros(n, bool), trade=np.ones(n, bool), asset=np.array(list("ABCD")[:n]))
    scores = {k: np.arange(n, dtype=float) + .5 for k in rules.routes()[group]["fields"]}
    return chart, g, scores


def empty_record():
    record = {}
    for n, policy in rules.routes().items():
        item = rules.select(n, policy, [])
        if n in rules.FUNDED:
            item["universe"] = []
        record[n] = item
    return record


def synthetic_record():
    rec = empty_record()
    chart, g, s = data(n=3)
    s.update(AB34=np.array([.01, .03, .02]), H32=np.array([2., 1., 0.]), extra=np.array([0., 0., 10.]),
             AB8=np.array([.07, .02, .01]), rs20=np.array([.01, .03, .09]))
    rec["XLK"] = next(delivery.summarize(chart, g, s, rules.routes()["XLK"]))[1]
    return dict(as_of=AT, groups=rec)


def synthetic(project):
    return SimpleNamespace(project=project, summary=dict(reference=REF, source_dates=[DAY, DAY], decision_days=1,
        first_clock=AT, last_clock=AT, first_oof=DAY, oof_sessions=1, theme_start=DAY,
        fits={"controls": "d"*64}, fit_identity={"d"*64: "e"*64}), ready=(None, {"calendar": {DAY: AT}}))


class Routing(unittest.TestCase):
    def test_fixed_methods_and_costs(self):
        policy = rules.policy()
        self.assertEqual(set(rules.FUNDED), {"XLK", "XLC", "XLI", "XLP"})
        self.assertEqual(policy["groups"]["XLP"]["accounts"], {"candidate": "J", "base8": "rs20", "strength20": "rs20"})
        self.assertEqual(policy["models"]["AB34"], {"EN34": .5, "Tree34": .5})
        self.assertEqual(policy["comparisons"]["round_trip_bps"], dict(normal=12., high=44.))
        self.assertEqual([len(policy["inputs"][k]) for k in ("base","enhanced","adapted32","fund")], [8,34,32,10])
        self.assertEqual(len(policy["inputs"]["specialists"]["XLP"]["columns"]), 4)
        self.assertEqual(policy["review"]["minutes_from_open"], list(range(30, 361, 30)))
        self.assertFalse(policy["review"]["change_daily_selection"])
        self.assertFalse(policy["fits"]["refit"] or policy["live"] or policy["formal_test"])
        for name in rules.SEMIS:
            self.assertEqual(policy["groups"][name]["leader"], "AB34")
        self.assertEqual(policy["groups"]["ai_and_robotics"]["leader"], "fund")
        self.assertEqual(policy["groups"]["fund_WCLD"]["role"], "features_only")
        self.assertFalse(any(policy["groups"][g]["accounts"] for g in (*rules.THEMES, *rules.WATCH)))

    def test_finite_observed_only_stable_tie_and_physical_cutoff(self):
        chart, g, s = data()
        g.shadow[0] = True
        g.fit[0] = False
        g.trade[1] = False
        g.rank[1] = 151
        s["AB34"] = np.array([100., 100., .01, .01])
        s["H32"][-1] = np.nan
        item = next(delivery.summarize(chart, g, s, rules.routes()["XLK"]))[1]
        self.assertEqual(item["universe"], ["C", "D"])
        self.assertEqual(item["arms"]["AB34"]["top"], [("C", .01), ("D", .01)])
        self.assertFalse(item["arms"]["H32"]["top"])
        g.end[2] = "2026-01-01T00:00:00Z"
        with self.assertRaises(ValueError):
            list(delivery.summarize(chart, g, s, rules.routes()["XLK"]))
        g.end[2] = END
        g.rank[2] = 151
        with self.assertRaises(ValueError):
            list(delivery.summarize(chart, g, s, rules.routes()["XLK"]))

    def test_no_fallback_and_no_lookahead(self):
        chart, g, s = data()
        s["AB34"][:3] = np.nan
        key = rules.routes()["XLK"]
        x = next(delivery.summarize(chart, g, s, key))[1]
        self.assertFalse(x["arms"]["AB34"]["top"])
        self.assertTrue(x["arms"]["AB8"]["top"])
        self.assertFalse(x["matched"]["arms"]["AB8"]["top"])
        g.own = np.array([9900., -10., 1., 2.])
        g.y = -g.own
        self.assertEqual(x, next(delivery.summarize(chart, g, s, key))[1])
        s["AB34"][:] = -1
        r = synthetic_record()
        r["groups"]["XLK"] = next(delivery.summarize(chart, g, s, key))[1]
        self.assertEqual(rules.t7_request(r, "candidate", account_id="a", equity_budget=1)["cash_weight"], 1.)

    def test_only_the_parent_drives_weights(self):
        r = synthetic_record()
        for group in ("fund_SOXX", "fund_XSD", "fund_SOXQ", "ai_and_robotics"):
            r["groups"][group] = dict(arms=dict(AB34=dict(top=[("A", 999.)])))
        for book, winner in zip(rules.PORTFOLIOS, "BAC", strict=True):
            t = rules.t7_request(r, book, account_id="fixture", equity_budget=.5)
            self.assertEqual(t["asset_weights"][winner], .5)
            self.assertEqual(t["cash_weight"], .5)
            self.assertEqual(len(t["asset_weights"]), 3)
        r["groups"]["XLC"]["universe"] = ["A"]
        r["groups"]["XLC"]["eligible"] = 1
        with self.assertRaises(ValueError):
            rules.t7_request(r, "candidate", account_id="a", equity_budget=1)

    def test_independent_ai_exclusion_does_not_mutate_original(self):
        name = "ai_and_robotics"
        policy = rules.routes()[name]
        chart, g, s = data(name, 3)
        g.asset = np.array(["A", "B", rules.steps.EXCLUDE])
        original = next(delivery.summarize(chart, g, s, policy))[1]
        self.assertEqual(original["arms"]["fund"]["top"][0][0], rules.steps.EXCLUDE)
        self.assertEqual(original["without_excluded"]["arms"]["fund"]["top"][0][0], "B")
        g.trade[0] = False
        thin = next(delivery.summarize(chart, g, s, policy))[1]
        self.assertTrue(thin["arms"]["fund"]["top"])
        self.assertFalse(thin["without_excluded"]["arms"]["fund"]["top"])

    def test_independent_budgets_cash_and_missing_stock(self):
        record = synthetic_record()
        rec = record["groups"]
        c, g, v = data("XLC", 2)
        g.asset = np.array(["C1", "C2"])
        v["AB34"][0] = np.nan
        rec["XLC"] = next(delivery.summarize(c, g, v, rules.routes()["XLC"]))[1]
        target = rules.t7_request(record, "candidate", account_id="a", equity_budget=1.)
        self.assertEqual(target["asset_weights"]["B"], .5)
        self.assertEqual(target["asset_weights"]["C2"], 0.)
        self.assertEqual(target["cash_weight"], .5)
        other = rules.t7_request(record, "base8", account_id="a", equity_budget=1.)
        self.assertEqual(other["asset_weights"]["C2"], .5)
        self.assertEqual(other["asset_weights"]["A"], .5)

    def test_missing_input_duplicate_and_bad_grid(self):
        chart, g, s = data()
        g.asset[2] = "A"
        with self.assertRaises(ValueError):
            list(delivery.summarize(chart, g, s, rules.routes()["XLK"]))
        with self.assertRaises(ValueError):
            sources._check_dates([DAY, "2026-01-01", "terminal"], {DAY, "2026-01-01"})
        with self.assertRaises(ValueError):
            sources._check_dates(["terminal"], {DAY})
        with self.assertRaises(ValueError):
            rules.select("A", {"fields": ["x"]}, [rules.Score("A", {"x": float("inf")})])


class Integration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = layout.Layout(*(Path(tmp.name)/p for p in ("source","data","training","results","analysis","sealed")))
        self.enterContext(patch.object(pipeline, "LAYOUT", self.project))
        self.ctx = synthetic(self.project)
        self.enterContext(patch.object(sources, "resolve", return_value=self.ctx))

    def cli(self, *args):
        with patch.object(sys, "argv", ["tickmark", "t3-backtest", *args]):
            state, code = main()
            self.assertEqual(code, 0)
            return state

    def test_command_reuse_immutability_and_no_real_data_read(self):
        with patch.object(sources, "project_groups", side_effect=AssertionError("read forecasts")):
            args = ["configure", "--daily-report", REF["daily_report"], "--industry", REF["industry"],
                    "--cash-supplement", REF["cash_supplement"]]
            first = self.cli(*args)
            self.assertGreater(first["new_plan_bytes"], 0)
            key = first["plan"]
            self.assertEqual(self.cli(*args)["new_plan_bytes"], 0)
            account_state = self.cli("status", "--plan", key)["account"]
            self.assertFalse(account_state["ready"])
            self.assertEqual((account_state["active_t7"], account_state["active_t8"]), ("absent", "absent"))
            self.assertIn("no_T7_default", account_state["reasons"])
            self.assertFalse(self.project.results.exists() or self.project.formal.exists())
            saved = storage.read(first["file"])
            saved["policy"]["live"] = True
            Path(first["file"]).write_bytes(storage.encode(saved))
            with self.assertRaises(ValueError):
                self.cli("status", "--plan", key)
        with self.assertRaises(ValueError):
            bt.plan_root(self.project, "../file")

    def test_detached_registrations_are_not_implicitly_rebound(self):
        spec = bt.recipe(self.ctx)
        for tag, manifest in [("T7", t7.MANIFEST), ("T8", t8.MANIFEST)]:
            old = self.project.data / tag / "inactive-bindings" / ("f"*64)
            old.mkdir(parents=True)
            (old / manifest).write_bytes(b"never open an inactive registration")
        key = storage.digest(spec)
        state = bt.inspect_active(self.project, key, spec)
        self.assertFalse(state["ready"])
        self.assertEqual((state["active_t7"], state["active_t8"]), ("absent", "absent"))
        self.assertEqual(set(state["reasons"]), {"no_T7_default","no_T8_registration"})

    def test_reject_non_matching_portfolio_and_unfinished_fit(self):
        spec = bt.recipe(self.ctx)
        self.project.data.mkdir()
        wrong = dict(scope="development", kind="real", exclusive_cutoff=bt.li.END,
                     first_decision="2025-03-03T15:30:00Z", end_at="2025-03-12T21:00:00Z",
                     execution_inputs="1"*64, branches=[dict(components={"T3":"old"}, run_id="2"*64)])
        storage.write(self.project.data/t8.MANIFEST, wrong)
        state = bt.inspect_active(self.project, storage.digest(spec), spec)
        self.assertFalse(state["ready"])
        self.assertIn("window_mismatch", state["reasons"])
        self.assertIn("different_T3_version", state["reasons"])
        self.assertIn("missing_execution_bundle", state["reasons"])

    def test_projected_stream_reuse_and_tamper(self):
        key, ctx, spec, _ = bt.configure(self.project, REF)
        def fixture(ctx, groups):
            for n, policy in groups.items():
                chart, g, s = data(n=2)
                g.name = n
                g.asset = np.array([n+"A", n+"B"])
                s = {k:np.array([.1, .2]) for k in policy["fields"]}
                if n in rules.MONITORS:
                    g.names = {"enhanced":rules.MONITORS[n]}
                    g.x = {"enhanced":np.zeros((2,2))}
                yield n, chart, g, s
        with patch.object(sources, "project_groups", side_effect=fixture):
            state = self.cli("prepare", "--plan", key)
            self.assertEqual(state["signals"]["days"], 1)
        with patch.object(sources, "project_groups", side_effect=AssertionError("repeat")):
            self.assertEqual(self.cli("prepare", "--plan", key)["signals"]["incremental_bytes"], 0)
        for book in rules.PORTFOLIOS:
            rows = list(delivery.t7_rows(self.project, key, book, "fixture", .5))
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(rows[0]["scores"]), 8)
        (delivery.folder(self.project, key)/"decisions.jsonl").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            list(delivery.t7_rows(self.project, key, "candidate", "fixture", .5))

    def test_three_t7_versions_and_both_cost_scenarios_reach_native_t8(self):
        fixture = storage.read(t8._engineering_registration(self.project)/t8.MANIFEST)
        spec = bt.recipe(self.ctx)
        key = storage.digest(spec)
        rec = synthetic_record()
        common = dict.fromkeys(["T1", "T2", "T6"], "fixture-v1")
        versions = {}
        for book, source in bt.handoff(key).items():
            raw = rules.targets(AT, rules.routes(), rec["groups"], book)
            raw.update(account_id=fixture["account_id"], equity_budget=1.)
            dest = self.project.path("training", "engineering", "fixtures", book)
            dest.mkdir(parents=True)
            path = dest/"holdings.jsonl"
            path.write_bytes(storage.encode(raw)+b"\n")
            part = dict(first=DAY, last=DAY, last_knowledge_date=DAY, sha256=storage.file_hash(path))
            inputs = dict(schema=t7.SCHEMA, kind="synthetic", exclusive_cutoff=bt.li.END, fixed_equity_budget=1.,
                          sources=dict(common, account="fixture-v1", universe="fixture-v1", T3=source), partitions=[part])
            versions[book] = t7._publish(self.project, "engineering", inputs, [(path, part)], bt.li.END)["run_id"]
        span = dict(plan=key, first=AT, last=AT, days=1, scope="engineering", cutoff_exclusive=bt.li.END)
        options = dict(t7_runs=versions, common=common, account_id=fixture["account_id"],
                       execution_inputs=fixture["execution_inputs"], end_at=END, scope="engineering")
        self.assertEqual(len(set(versions.values())), 3)
        with self.assertRaises(ValueError):
            bt.registrations(key, spec, dict(span, days=0), **options)
        with self.assertRaises(ValueError):
            bt.registrations(key, spec, dict(span, first=DAY+"T20:05:00Z"), **options)
        with self.assertRaises(ValueError):
            bt.registrations(key, spec, span, **dict(options, end_at="2026-01-01T00:00:00Z"))
        plans = bt.registrations(key, spec, span, **options)
        self.assertEqual(len(plans), 4)
        self.assertEqual({r["scenario"] for r in plans}, {"normal", "high"})
        old, families = set(), set()
        for proposal in plans:
            self.assertEqual(proposal["paired_component"], "T3")
            verified = t8._settings(self.project, proposal, "engineering")
            result = t8._run(self.project, "engineering", proposal, verified)
            report = storage.read(result["report_path"])
            self.assertEqual(report["tested_component_replacements"], ["T3"])
            self.assertEqual(report["comparison_family"]["size"], 4)
            families.add(report["comparison_family"]["id"])
            pair, = report["comparisons"].values()
            self.assertEqual(pair["nomination_changes"]["status"], "diagnostic_only")
            self.assertTrue(report["branches"]["candidate"]["allocation_audit"]["leg_reasons"])
            self.assertTrue(next(iter(report["comparisons"].values()))["first_plan_divergence"])
            self.assertNotIn(proposal["study_id"], old)
            old.add(proposal["study_id"])
            self.assertEqual(t8._run(self.project, "engineering", proposal, verified)["replay_count"], 0)
        self.assertEqual(len(families), 1)
        self.assertFalse(self.project.formal.exists())
