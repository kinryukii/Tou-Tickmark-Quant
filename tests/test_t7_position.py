"""Check the position rules, publication/reuse, and frozen data boundary."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tickmark import pipeline, storage, t7_position as position
from tickmark.layout import Layout


class PositionTests(unittest.TestCase):
    day = "2025-02-04T21:05:00Z"
    scores = {"A": 3, "B": 1, "C": 0, "D": None, "E": 3}
    sectors = {"A": "Tech", "B": "Tech", "C": "Utilities", "D": "Utilities", "E": "Tech"}

    def test_nomination_groups_keep_empty_sectors_and_signed_scores(self):
        row = dict(scores={"A": None, "C": 0, "B": -1, "D": 1},
                   sectors={"A": "X", "B": "Y", "C": "Y", "D": "Y"})
        self.assertEqual(position._nomination_groups(row),
                         {"X": [], "Y": [["B", False], ["C", False], ["D", True]]})

    def test_technology_assignments_and_clock(self):
        theme = "semiconductors"
        row = dict(as_of=self.day, available_at=self.day, technology_available_at=self.day,
                   technology_source="synthetic", technology_groups={"A": theme},
                   sectors={"A": "XLK", "B": "XLC", "C": "XLK"}, scores={"A": .1, "B": .2, "C": None})
        self.assertEqual(position.technology_assignments(row, [theme]), {"A": theme})
        for change in (dict(technology_groups={}), dict(technology_groups={"A": [theme]}),
                       dict(technology_groups={"B": theme, "A": theme}), dict(technology_source=""),
                       dict(technology_groups={"A": "other"}), dict(technology_available_at="2025-02-04T21:06:00Z")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                position.technology_assignments(dict(row, **change), [theme])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            position._unique_values([("A", theme), ("A", theme)])

    def test_rules_keep_the_candidates_and_sector_budgets(self):
        equal, tilt = [position.make_target("account", self.day, self.scores, method=method,
                      equity_budget=0.8, sectors=self.sectors) for method in position.METHODS]
        for target in (equal, tilt):
            self.assertAlmostEqual(target["equity_weight"], 0.4)
            self.assertAlmostEqual(target["cash_weight"], 0.6)
            self.assertEqual(target["asset_weights"]["D"], 0)
            self.assertEqual(target["asset_weights"]["C"], 0)
        self.assertAlmostEqual(equal["asset_weights"]["A"], 0.4 / 3)
        self.assertAlmostEqual(tilt["asset_weights"]["A"], 0.4 * 2.5 / 6)
        self.assertEqual(tilt["asset_weights"]["A"], tilt["asset_weights"]["E"])
        self.assertEqual(position.make_target("account", self.day, {})["cash_weight"], 1)

    def test_reject_clock_identity_and_unfunded_weights(self):
        valid = position.make_target("id", self.day, {"A": 1})
        for change in ({"schema": "volume-v1"}, {"cash_weight": 1}, {"asset_weights": {"A": -0.2}},
                       {"equity_weight": True}, {"as_of": "2025-02-04T21:10:00Z"}, {"account_id": "other"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                position.validate_target({**valid, **change}, account_id="id", decision_at=self.day)
        for kwargs in ({"equity_budget": 1.1}, {"sectors": {}}, {"method": "volume"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                position.make_target("id", self.day, {"A": 1}, **kwargs)
        with self.assertRaises(ValueError):
            position.make_target("id", "2025-02-04T21:05:00", {})
        with self.assertRaises(ValueError):
            position.make_target("id", self.day, {"A": float("nan")})

    def test_pressure_rule_uses_the_frozen_budget_and_rejects_ineligible_inputs(self):
        sources = {"account": "book-v1", "T6": "risk-v4"}
        policy = {"rule": position.STRESS_BUDGET, "nav_loss_budget": 0.04,
                  "max_equity_weight": 0.8, "stress_reference": "scenario-index-v1"}
        stress = dict(account_id="account", account_source="book-v1", t6_source="risk-v4",
                      stress_reference="scenario-index-v1", as_of="2025-02-04T19:00:00Z",
                      available_at="2025-02-04T20:00:00Z", loss_fraction=0.2)
        input_at = position._stamp("2025-02-04T21:00:00Z")
        row = dict(account_id="account", full_equity_stress=stress, equity_budget=0.99)

        def evaluate(rule, item):
            return float(position._dynamic_budget(position._budget_policy({"dynamic_budget_policy": rule}),
                                                  item, sources, input_at)[0])

        for loss, expected in ((0.2, 0.2), (0.01, 0.8), (0, 0.8), (1, 0.04)):
            with self.subTest(loss=loss):
                self.assertAlmostEqual(evaluate(policy, {**row, "full_equity_stress": {**stress, "loss_fraction": loss}}),
                                       expected)
        self.assertEqual(evaluate({**policy, "nav_loss_budget": 0},
                                  {**row, "full_equity_stress": {**stress, "loss_fraction": 0}}), 0)
        self.assertEqual(evaluate({**policy, "max_equity_weight": 0}, row), 0)
        for change in ({"available_at": "2025-02-04T21:01:00Z"}, {"as_of": "2025-02-04T22:00:00Z"},
                       {"loss_fraction": -0.1}, {"loss_fraction": 1.1}, {"loss_fraction": None},
                       {"account_id": "other"}, {"account_source": "other"}, {"t6_source": "other"},
                       {"stress_reference": "another-scenario"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate(policy, {**row, "full_equity_stress": {**stress, **change}})
        for change in ({"rule": "automatic"}, {"max_equity_weight": None}, {"nav_loss_budget": -0.01}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate({**policy, **change}, row)
        with self.assertRaises(ValueError):
            evaluate(policy, {"account_id": "account", "equity_budget": 0.99})

    def test_original_provided_budget_delivery_still_publishes_with_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Layout(*(Path(tmp) / n for n in ("src", "data", "fit", "results", "analysis", "sealed")))
            position._fixture(project.data)
            manifest = storage.read(project.data / position.MANIFEST)
            manifest.pop("dynamic_budget_policy")
            part = manifest["partitions"][0]
            path = project.data / part["path"]
            row, = storage.read_lines(path)
            row.pop("full_equity_stress")
            row["equity_budget"] = 0.35
            storage.write_lines(path, [row])
            part["sha256"] = storage.file_hash(path)
            storage.write(project.data / position.MANIFEST, manifest)
            delivery, parts, limit = position._delivery(project.data, "2026-01-01", "synthetic")
            result = position._publish(project, "engineering", delivery, parts, limit)
            self.assertEqual(result["dynamic_budget_policy"], {"rule": position.PROVIDED_BUDGET})
            for target in storage.read_lines(result["path"]):
                self.assertEqual((target["scope"], target["available_at"]), ("engineering", target["as_of"]))
                if target["variant"].startswith("fixed_"):
                    self.assertEqual(target["nomination_groups"], {"X": [["A", True], ["B", True]], "Y": [["C", True]]})
                if target["variant"].startswith("dynamic_"):
                    self.assertNotIn("nomination_groups", target)
                    self.assertEqual(target["budget_rule"], position.PROVIDED_BUDGET)
                    self.assertAlmostEqual(target["requested_equity_budget"], 0.35)
                    self.assertAlmostEqual(target["equity_weight"], 0.35)
                else:
                    self.assertEqual(target["budget_rule"], "fixed_equity_budget")
                    self.assertAlmostEqual(target["equity_weight"], 0.8)

    def test_entrypoints_publication_and_frozen_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Layout(*(Path(tmp) / n for n in ("src", "data", "fit", "results", "analysis", "sealed")))
            with patch.object(pipeline, "LAYOUT", project):
                status, code = position.command("status")
                self.assertEqual((status["status"], code), ("waiting_for_data", 0))
                self.assertEqual(position.command("train")[1], 2)
                passed, code = position.command("acceptance")
                self.assertEqual((passed["status"], code), ("synthetic_acceptance_passed", 0))
                self.assertEqual(passed["publication"]["targets"], 4)
                self.assertFalse(position.command("acceptance")[0]["publication"]["created"])
                fixture = next((project.training / "engineering" / "fixtures").iterdir())
                m = storage.read(fixture / position.MANIFEST)
                p = m["partitions"][0]
                original = dict(p)
                p.update(path="training-input/t7_position/2025-12-31_2026-01-01_2026-01-01.jsonl",
                         first="2025-12-31", last="2026-01-01", last_knowledge_date="2026-01-01")
                storage.write(fixture / position.MANIFEST, m)
                with self.assertRaisesRegex(ValueError, "split"):
                    position._delivery(fixture, "2026-01-01", "synthetic")
                p.clear()
                p.update(original)
                storage.write(fixture / position.MANIFEST, m)
                path = fixture / p["path"]
                rows = storage.read_lines(path)
                rows[0]["available_at"] = "2025-02-04T23:00:00Z"
                storage.write_lines(path, rows)
                with self.assertRaisesRegex(ValueError, "changed after freeze"):
                    position.command("acceptance")
                p["sha256"] = storage.file_hash(path)
                storage.write(fixture / position.MANIFEST, m)
                with self.assertRaisesRegex(ValueError, "input clock"):
                    position.command("acceptance")

