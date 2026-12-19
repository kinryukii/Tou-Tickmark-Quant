"""Synthetic-only T4 execution, horizon and integration checks."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tickmark import (account, m4_intraday, pipeline, replay, storage, t4_backtest,
                      t4_routing as route, t4_v3_component as core, t7_position, t7_review,
                      t8_portfolio as t8)
from tickmark.layout import Layout


OPEN = datetime(2025, 2, 5, 14, 30, tzinfo=timezone.utc)
CUTOFF = "2025-02-06"


def at(minutes):
    return (OPEN + timedelta(minutes=minutes)).isoformat()


def day(asset, price=10):
    return dict(asset=asset, currency="USD", price_basis="as_traded", open_at=at(0),
                close_at=at(390), settle_at=at(1440),
                bars={str(k): dict(price=price, volume=100000, fill_report_at=at(k + 2))
                      for k in range(390)})


def late_report(intraday, report):
    row = dict(sample_id="s", asset="A", decision_at=at(-20), available_at=at(0),
               end_at=at(390), fold=1)
    info = dict(trade_eligible=True, sector="XLK")
    tape = [dict(asset="A", currency="USD", price_basis="as_traded", at=at(k), known_at=at(k),
                 kind=kind, price=10, volume=10000, split_ratio=1, dividend_per_share=0)
            for k, kind in ((-30, "close"), (0, "open"), (390, "close"))]
    policy = None
    if intraday:
        info["execution_day"] = day("A")
        info["execution_day"]["bars"]["30"]["fill_report_at"] = report
        policy = m4_intraday.policy(route.IMMEDIATE, t7_review.OFF, {}, CUTOFF)
    else:
        tape[1]["fill_report_at"] = report
    target = t7_position.make_target("f", at(-20), {"A": 1}, equity_budget=.5)
    return replay.replay_scores([row], {"s": info}, tape, initial_cash=200, scenario="normal",
                                 position_targets=[dict(target, variant="fixed_equal")], account_id="f",
                                 target_variant="fixed_equal", execution=policy,
                                 cutoff=None if intraday else CUTOFF)


class Reports(TestCase):
    def test_non_position_replay_obeys_earlier_delivery_cutoff(self):
        row = dict(sample_id="unit", asset="A", decision_at=at(-20), available_at=at(0), end_at=at(390),
                   benchmark="ETF", sector="XLK", market="US", trade_eligible=True, baseline=1, rank=1)
        tape = [dict(asset="A", currency="USD", price_basis="as_traded", at=at(k), known_at=at(k),
                     price=10, volume=1000, kind=kind, split_ratio=1, dividend_per_share=0)
                for k, kind in ((-30, "close"), (0, "open"), (390, "close"))]
        tape[1]["fill_report_at"] = CUTOFF + "T00:00:00Z"
        with TemporaryDirectory() as tmp:
            project = Layout(*(Path(tmp)/s for s in ("src", "data", "training", "results", "analysis", "sealed")))
            scores = {"A": [dict(row, fold=1, model_ready=True, prediction=1)]}
            with patch.object(pipeline, "LAYOUT", project), patch.object(
                    pipeline.methods, "evaluate_methods", return_value=dict(predictions=scores, fit_count=0)), patch.object(
                    pipeline.evaluation, "prediction_report", return_value={}):
                admission = dict(scope="engineering", kind="synthetic", delivery_id="unit", cutoff=CUTOFF)
                key, _ = pipeline._bundle("engineering", [row], tape, admission=admission)
                with self.assertRaisesRegex(ValueError, "execution report reaches the exclusive cutoff"):
                    pipeline._evaluate(dict(execution_inputs=key, run_id="unit"), "engineering", None, .5, None)

    def test_last_report_at_after_and_beyond_horizon(self):
        for minute in (True, False):
            with self.subTest(intraday=minute):
                confirmed = late_report(minute, at(390))["metrics"]
                self.assertEqual((confirmed["evaluation_status"], confirmed["trade_fill_count"]), ("evaluable", 1))
                late = late_report(minute, at(391))
                m = late["metrics"]
                self.assertEqual((m["evaluation_status"], m["trade_fill_count"]), ("not_evaluable", 0))
                self.assertIn("unconfirmed_execution_state", m["evaluation_issues"])
                order, = m["unconfirmed_orders"]
                book = account.Account.replay(200, late["journal"])
                self.assertEqual(book.orders[order].open_quantity, 10)
                self.assertLess(book.available_cash, 100)
                self.assertEqual([e["type"] for e in late["journal"]], ["order"])
                self.assertEqual(next(e["confirmed_at"] for e in late["trace"] if e["order_id"] == order), at(391))
                with self.assertRaisesRegex(ValueError, "exclusive cutoff"):
                    late_report(minute, CUTOFF + "T00:00:00Z")


class Head:
    def __init__(self, start):
        self.start = start

    def predict(self, features, assets):
        return np.asarray([1 if self.start else -1])


def runtime(start=True, missing=False):
    def read(asset, label, side, when):
        if not missing:
            return dict(history=np.ones(5), live=np.zeros(9), available_at=when.isoformat(),
                        last_bar=(when - OPEN) // route.MINUTE - 2)
    key = ("gaming", "buy", core.BUY["gaming"])
    model = core.Parameters(Head(start), "unit-model", "2025-02-04", at(0))
    return core.Runtime({key: model}, read, parameters_sha256=storage.digest(["unit-model", start]),
                        features_sha256=storage.digest(["unit-features", missing]))


def paired(project):
    spec = storage.read(t8._engineering_registration(project) / t8.MANIFEST)
    folder = project.path("results", "engineering", "execution_inputs", spec["execution_inputs"])
    rows = storage.read_lines(folder / "roster.jsonl")
    tape = storage.read_lines(folder / "tape.jsonl")
    schema = dict(stock_fund_bits=[f"F{i:02d}" for i in range(27)], stock_theme_bits=t4_backtest.describe()["themes"])
    # The T7 fixture assigns $20k/$20k/$40k. These prices produce three ten-share releases.
    prices = {"A": 2000, "B": 2000, "C": 4000}
    for event in tape:
        event["price"] = prices[event["asset"]]
    for i, row in enumerate(rows):
        asset = row["asset"]
        member = dict(asset=asset, day=OPEN.date().isoformat(), available_at=at(-10), rank=i+1,
                      member_mask=0, industry_or_etf="XLK", theme_mask=1 << schema["stock_theme_bits"].index("gaming"))
        rows[i] = t4_backtest.bind_core(row, day(asset, prices[asset]), schema=schema, member=member, source_id="unit")
        t4_backtest.verify(rows[i], spec["exclusive_cutoff"])
    bundle, _ = pipeline._bundle("engineering", rows, tape, admission=storage.read(folder / "manifest.json")["admission"])
    base = spec["branches"][0]
    base["components"]["T4"] = route.IMMEDIATE
    full = dict(base, name="grouped", role="complete", components=dict(base["components"], T4=route.GROUPED))
    return dict(spec, branches=[base, full], execution_inputs=bundle, paired_component="T4")


class RuntimeIntegration(TestCase):
    def test_grouped_model_wait_fallback_and_replay_identity(self):
        with TemporaryDirectory() as tmp:
            project = Layout(*(Path(tmp)/s for s in ("src", "data", "training", "results", "analysis", "sealed")))
            with patch.object(pipeline, "LAYOUT", project):
                spec = paired(project)

                def compare(name, live):
                    comparison = dict(spec, study_id=name)
                    releases = t8._settings(project, comparison, "engineering")
                    result = t8._run(project, "engineering", comparison, releases, t4_runtime=live)
                    report = storage.read(result["report_path"])
                    branch = report["branches"]["grouped"]
                    usage = branch["metrics"]["t4_usage"]
                    use = report["comparisons"]["grouped_vs_baseline"]["component_use"]
                    self.assertEqual(use["usage"], usage)
                    self.assertEqual(use["count"], usage["inferred_batches"])
                    return branch["replay_id"], usage, result["replay_count"]

                plain, absent, _ = compare("no_model", None)
                self.assertEqual(absent["fallbacks"], {"missing_parameters": 3})
                launched, used, count = compare("trigger", runtime())
                self.assertEqual((used["starts"], used["inferred_batches"], used["inferences"]), (3, 3, 3))
                self.assertEqual(count, 1)
                self.assertEqual(compare("trigger", runtime())[2], 0)
                deferred, waiting, _ = compare("wait", runtime(False))
                self.assertEqual((waiting["waited_to_deadline"], waiting["starts"]), (3, 0))
                self.assertGreater(waiting["inferences"], 3)
                incomplete, fallback, _ = compare("missing", runtime(missing=True))
                self.assertEqual(fallback["fallbacks"], {"missing_features": 3})
                self.assertEqual(fallback["inferences"], 0)
                self.assertEqual(len({plain, launched, deferred, incomplete}), 4)
                with self.assertRaisesRegex(ValueError, "registration"):
                    compare("trigger", runtime(False))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    compare("unidentified", core.Runtime({}, lambda *args: None))
                self.assertFalse(project.formal.exists())
