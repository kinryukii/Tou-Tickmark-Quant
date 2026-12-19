"""Synthetic regression checks for the common T1/T2 handoff."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tickmark import (layout, pipeline, registry, storage, t1_anchor, t12_backtest as bt,
                      t12_backtest_signals as signal)
from tickmark.__main__ import main

DAYS = ("2018-01-02", "2018-01-03", "2018-01-04")
CAL = {d: d + "T21:05:00+00:00" for d in DAYS}
AT = CAL[DAYS[1]]
POLICY = bt.policy()
MODELS = tuple(POLICY["T2"][k] for k in ("primary", "control"))
ROUTE = dict(funds=dict(A="a", B="b", C="c", D="c"), anchors=dict(a="A", b="B", c="C"))


def panel():
    for i, (symbol, theme) in enumerate(ROUTE["funds"].items()):
        yield dict(session=DAYS[1], decision_at=AT, target_etf=symbol, theme=theme, theme_anchor=symbol != "D",
                   market_age=0, fold_start=CAL[DAYS[0]], execution_start="2018-01-04T14:30:00+00:00",
                   end_at="2018-01-10T21:00:00+00:00", **{MODELS[0]: i, MODELS[1]: -i})


def markets():
    for d in DAYS:
        for s in ("SPY", "QQQ"):
            yield dict(session=d, decision_at=CAL[d], asset=s, official_calendar=True,
                       market=dict.fromkeys(signal.MARKET, 1.0))


class AsOf(unittest.TestCase):
    def test_alias_and_settings_do_not_change_fit_specs(self):
        for target in ("T1", "T2"):
            self.assertEqual(registry.component(target)["backtest_preset"]["policy"], POLICY)
            self.assertNotIn("backtest_preset", registry.describe(target))
        self.assertFalse(POLICY["T2"]["active_tilt"])
        self.assertFalse(POLICY["formal_test"] or POLICY["live"])

    def test_strict_maturity(self):
        history = [dict(decision_at=CAL[d], asset="SPY", y=i + 1, label_available_at=AT)
                   for i, d in enumerate(DAYS)]
        self.assertEqual([v for _, v in t1_anchor.object_means(history)], [None, None, 1.5])
        history[2]["y"] = -50
        self.assertEqual([v for _, v in t1_anchor.object_means(history)], [None, None, 1.5])

    def test_shared_clock_and_no_future_backfill(self):
        rows = list(markets())
        rows[3]["decision_at"] = DAYS[1] + "T23:59:59+00:00"
        first = list(signal.environment(rows, DAYS, CAL))
        self.assertEqual(first[1]["age_sessions"], 1)
        self.assertEqual(first[1]["session"], DAYS[0])
        rows[3]["market"]["trend_20"] = 12.0
        rows[-1]["market"]["trend_20"] = 13.0
        self.assertEqual(list(signal.environment(rows, DAYS, CAL))[:2], first[:2])
        self.assertIsNone(list(signal.environment(rows[2:], DAYS, CAL))[1])
        self.assertIsNone(list(signal.environment(rows[:2], DAYS, CAL))[2])

    def test_industry_late_and_missing(self):
        rows = [dict(session=d, decision_at=CAL[d], state={"A": {"vs_spy_20": 2.0}}) for d in DAYS]
        rows[1]["decision_at"] = DAYS[1] + "T23:59:59+00:00"
        actual = list(signal.industries(rows, ["A", "B"], DAYS, CAL))
        self.assertEqual(actual[1]["age_sessions"], 1)
        self.assertNotIn("B", actual[1]["strength_20"])
        self.assertEqual(actual[1]["ranks"], {})

    def test_separate_fund_and_single_anchor_ranks(self):
        self.assertEqual(signal.ranks({"A": 2, "B": 2, "C": 5}), {"A": -.5, "B": -.5, "C": 1})
        z = signal.technology(panel(), ROUTE, AT, 0, MODELS)
        self.assertEqual(z[MODELS[0]]["themes"], {"a": -1, "b": 0, "c": 1})
        self.assertEqual(z[MODELS[1]]["themes"], {"a": 1, "b": 0, "c": -1})
        self.assertEqual(z[MODELS[0]]["funds"]["D"], 1)
        rows = list(panel())
        rows[2]["decision_at"] = DAYS[1] + "T23:59:59+00:00"
        z = signal.technology(rows, ROUTE, AT, 0, MODELS)
        self.assertNotIn("C", z[MODELS[0]]["funds"])
        self.assertEqual(z[MODELS[0]]["themes"], {})
        self.assertIsNone(signal.technology([], ROUTE, AT, 0, MODELS))

    def test_duplicate_clock_and_route_fail_closed(self):
        rows = list(panel())
        for bad in [rows + rows[:1], [dict(rows[0], theme="c")], [dict(rows[0], fold_start=CAL[DAYS[2]])],
                    [dict(rows[0], market_age=1)], [dict(rows[0], end_at="2026-01-01T00:00:00+00:00")]]:
            with self.assertRaises(ValueError):
                signal.technology(bad, ROUTE, AT, 0, MODELS)
        with self.assertRaises(ValueError):
            signal._clock("2018-01-03T21:05:00")

    def test_t7_does_not_change_funding(self):
        request = dict(as_of=AT, available_at=AT, equity_budget=.43, scores={"abc": .15})
        state = dict(as_of=AT)
        self.assertEqual(list(bt.pair([request], [state])), [(request, state)])
        for states in ([], [state, state], [dict(as_of=CAL[DAYS[2]])]):
            with self.assertRaises(ValueError):
                list(bt.pair([request], states))


class Delivery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = layout.Layout(*(Path(tmp.name) / p for p in
                                      ("source", "data", "training", "results", "analysis", "sealed")))
        from types import SimpleNamespace
        from tickmark import t3_backtest as t3
        span = dict(first_clock=AT, last_clock=CAL[DAYS[-1]], oof_sessions=2, calendar_hash=storage.digest(CAL))
        t3_spec = t3.recipe(SimpleNamespace(summary=span))
        self.t3_key = storage.digest(t3_spec)
        ref = dict(t3_plan=self.t3_key, tech_run="b" * 64, industry_run="c" * 64)
        self.spec = dict(schema=bt.SCHEMA, policy=POLICY, reference=ref, grid=span, T1={},
                         sources={"T1": "1" * 64, "T2": "2" * 64}, books=t3.handoff(self.t3_key),
                         T2=dict(routing=ROUTE, sectors=["A", "B", "C"], fit=dict(run=ref["tech_run"])))
        self.enterContext(patch.object(pipeline, "LAYOUT", self.project))
        self.enterContext(patch.object(bt, "resolve", return_value=(self.spec, CAL, t3_spec)))
        self.args = ["configure", "--t3-plan", ref["t3_plan"], "--tech-run", ref["tech_run"],
                     "--industry-run", ref["industry_run"]]
        self.key = self.cli(*self.args)["plan"]

    def cli(self, *args):
        with patch.object(sys, "argv", ["tickmark", "t12-backtest", *args]):
            result, status = main()
            self.assertEqual(status, 0)
            return result

    def test_verified_cli_reuse_and_tampering(self):
        self.assertEqual(self.cli(*self.args)["new_plan_bytes"], 0)
        self.assertEqual(self.cli("status", "--plan", self.key)["status"], "configured")
        markets_by_date = list(signal.environment(markets(), DAYS, CAL))
        rows, matrices = [], []
        for i, day in enumerate(DAYS[1:], 1):
            matrix = dict(session=day, decision_at=CAL[day], reference="XLK",
                          symbols=["A", "B"], stable_updates=25, dcc=[1., .25, 1.])
            matrices.append(matrix)
            forecast = dict(decision_at=CAL[day], own_return_5d=.01,
                            execution_start="2018-01-05T14:30:00+00:00", end_at="2018-01-11T21:00:00+00:00")
            forecasts = dict(SPY=forecast, QQQ=forecast)
            tech = signal.technology(panel(), ROUTE, AT, 0, MODELS) if i == 1 else None
            broad = dict(session=day, decision_at=CAL[day], age_sessions=0, ranks=dict(A=-1, B=0, C=1))
            rows.append(dict(as_of=CAL[day], T1=dict(environment=markets_by_date[i], forecasts=forecasts, missing={}),
                             T2=dict(technology=tech, industry=broad, dcc_digest=storage.digest(matrix))))
        with patch.object(signal, "decisions", return_value=rows), patch.object(signal, "matrices", return_value=matrices):
            first = self.cli("prepare", "--plan", self.key)
            self.assertGreater(first["attempt"]["incremental_bytes"], 0)
            self.assertEqual(self.cli("prepare", "--plan", self.key)["attempt"]["incremental_bytes"], 0)
            self.assertEqual(self.cli("verify", "--plan", self.key)["checked_days"], 2)
            day = next(bt.iter_days(self.project, self.key))
            self.assertEqual(day["T1"]["forecasts"]["SPY"]["cash_relative_5d"], .01)
            self.assertEqual(day["T2"]["dcc"]["symbols"], ["A", "B"])
            self._check_books()
            matrices[0]["dcc"][1] = .3
            with self.assertRaises(ValueError):
                list(bt.iter_days(self.project, self.key))
        root = bt.folder(self.project, "results", self.key)
        (root / signal.PAYLOAD).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.cli("status", "--plan", self.key)
        self.assertFalse(self.project.path("training", "development", "t7").exists())

    def _check_books(self):
        from tickmark import t3_backtest as t3
        root = t3.delivery.folder(self.project, self.t3_key)
        root.mkdir(parents=True)
        span = dict(plan=self.t3_key, first=AT, last=CAL[DAYS[-1]], days=2,
                    scope="development", cutoff_exclusive=t3.li.END)
        args = dict(t6_source="6" * 64, account_id="fixture", end_at="2018-01-05T21:00:00+00:00",
                    execution_inputs="4" * 64, t7_runs={b: storage.digest(b) for b in self.spec["books"]})
        with self.assertRaises(FileNotFoundError):
            bt.registrations(self.project, self.key, **args)
        groups = {}
        for group in t3.rules.FUNDED:
            accounts = t3.rules.routes()[group]["accounts"]
            names = [group + str(i) for i in range(3)]
            arms = {method: dict(top=[[names[i], .1]], scored=3)
                    for i, method in enumerate(dict.fromkeys(accounts.values()))}
            groups[group] = dict(universe=names, eligible=len(names), arms=arms)
        rows = [dict(as_of=CAL[d], groups=groups) for d in DAYS[1:]]
        storage.write_lines(root / "decisions.jsonl", rows)
        storage.write(root / "receipt.json", dict(span, sha256=storage.file_hash(root / "decisions.jsonl")))
        for book in self.spec["books"]:
            paired = list(bt.t7_rows(self.project, self.key, book, "fixture", .45))
            self.assertEqual(len(paired), 2)
            for (request, state), record in zip(paired, rows, strict=True):
                self.assertEqual(request["as_of"], state["as_of"])
                self.assertEqual(request["equity_budget"], .45)
                self.assertEqual(request["scores"], t3.rules.targets(
                    record["as_of"], t3.rules.routes(), groups, book)["scores"])
                actual = t3.t7_position.make_target(request["account_id"], request["as_of"], request["scores"],
                               equity_budget=request["equity_budget"], sectors=request["sectors"])
                expected = t3.rules.t7_request(record, book, account_id="fixture", equity_budget=.45)
                self.assertEqual(actual, expected)
        proposals = bt.registrations(self.project, self.key, **args)
        self.assertEqual(len(proposals), 4)
        for proposal in proposals:
            self.assertEqual(proposal["paired_component"], "T3")
            for branch in proposal["branches"]:
                components = branch["components"]
                self.assertEqual(components["T3"], self.spec["books"][branch["name"]])
                for k, source in self.spec["sources"].items():
                    self.assertEqual(components[k], source)

    def test_wrong_clock_grid_and_immutable_plan(self):
        with self.assertRaises(ValueError):
            signal.grid(self.spec, dict(CAL, **{DAYS[1]: "2018-01-03T21:10:00+00:00"}))
        saved = copy.deepcopy(self.spec)
        saved["policy"]["live"] = True
        storage.write(bt.folder(self.project, "training", self.key) / "plan.json", saved)
        with self.assertRaises(ValueError):
            self.cli("status", "--plan", self.key)


if __name__ == "__main__":
    unittest.main()
