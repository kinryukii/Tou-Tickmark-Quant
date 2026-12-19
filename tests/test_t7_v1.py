"""Synthetic T7.4 target and release checks. No account or market files."""
from decimal import Decimal
from itertools import product
import json
import unittest

from tickmark.t7_v1 import batches, solve


def position(held, **options):
    return dict({"held": held, "price": 1, "step": 1}, **options)


def quantities(result, key="targets"):
    return {a: Decimal(v) for a, v in result[key].items()}


class FiniteTargets(unittest.TestCase):
    def test_reference_drag_breaks_nomination_tie_without_double_charging_values(self):
        rows = {"A":position(0, goal=1, upper=1, buy_drag="0.02"),
                "B":position(0, goal=1, upper=1, buy_drag="0.01")}
        pick = solve(rows,cash=1,equity_cap=1)
        self.assertEqual(quantities(pick),{"A":0,"B":1})
        rows["A"]["values"] = {0:0,1:"0.02"}
        rows["B"]["values"] = {0:0,1:"0.015"}
        self.assertEqual(quantities(solve(rows,cash=1,equity_cap=1)),{"A":1,"B":0})

    def test_value_grid_is_finite_and_obeys_permissions(self):
        row = position(100, suggested=60, goal=80, lower=60,
                       values={100: 10, 80: 15, 70: 20, 60: 12})
        result = solve({"A": row}, cash=0, equity_cap=100)
        self.assertEqual(result["status"], "optimal")
        self.assertEqual(result["combinations"], 3)
        self.assertEqual(quantities(result), {"A": 80})
        self.assertEqual(result["objective"], "after_tax_value")
        self.assertEqual(quantities(solve({"A": row}, cash=0, equity_cap=100, min_gain=5)), {"A": 100})
        row.update(goal=50, values={100: 10, 60: 12, 50: 20})
        locked = solve({"A": row}, cash=0, equity_cap=100)
        self.assertEqual(quantities(locked), {"A": 60})
        self.assertEqual(locked["candidates"]["A"]["excluded"], {"50": "permission"})
        row.update(lower=50)
        self.assertEqual(quantities(solve({"A": row}, cash=0, equity_cap=100)), {"A": 50})

    def test_exit_cash_and_replacement_have_one_common_value_basis(self):
        rows = {"old": position(1, lower=0, suggested=0, values={1: 1000, 0: 1006}),
                "new": position(0, upper=1, goal=1)}
        result = solve(rows, cash=1, equity_cap=1)
        self.assertEqual(quantities(result), {"old": 0, "new": 0})
        self.assertTrue(any("missing_value" in e["excluded"] for e in result["evaluations"]))
        rows["new"]["values"] = {0: 0, 1: -2}
        self.assertEqual(quantities(solve(rows, cash=1, equity_cap=1)), {"old": 0, "new": 0})
        rows["new"]["values"][1] = 2
        self.assertEqual(quantities(solve(rows, cash=0, equity_cap=1)), {"old": 0, "new": 0})
        self.assertEqual(quantities(solve(rows, cash=1, equity_cap=1)), {"old": 0, "new": 1})

    def test_joint_loss_and_penalty_after_aggregation(self):
        rows = {"A": position(10, lower=0, suggested=0, values={10: 3, 0: 0}),
                "B": position(5)}
        scenario = dict(id="spread", losses={"A": 1, "B": -1}, cap=10, cost_rate=1)
        result = solve(rows, cash=0, equity_cap=20, scenarios=[scenario])
        self.assertEqual(quantities(result), {"A": 0, "B": 5})
        self.assertEqual({e["risk_cost"] for e in result["evaluations"]}, {"0", "5"})
        self.assertEqual(quantities(solve(rows, cash=0, equity_cap=20)), {"A": 10, "B": 5})

    def test_precise_cash_direction_and_pending_buys_are_counted_once(self):
        rows = {"held": position(250, direction="A"),
                "working": position(0, pending_buy=30, direction="A"),
                "new": position(0, suggested=20, goal=30, upper=30, buy_cost="1.10", direction="B")}
        limits = dict(cash=22, equity_cap=300, direction_caps={"A": 280, "B": 20})
        result = solve(rows, **limits)
        self.assertEqual(quantities(result), {"held": 250, "working": 30, "new": 20})
        self.assertEqual(result["objective"], "allocation_distance")
        excess = next(e for e in result["evaluations"] if e["targets"]["new"] == "30")
        self.assertEqual(set(excess["gaps"]), {"equity", "cash", "direction:B"})
        self.assertEqual(quantities(batches(rows, result["targets"], **limits), "quantities"),
                         {"held": 0, "working": 0, "new": 20})
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_no_sales_invented_for_infeasible_grid_and_partial_repair(self):
        rows = {a: position(50, goal=50, suggested=50) for a in ("A", "B")}
        limits = dict(cash=10, equity_cap=110,
                      scenarios=[dict(id="common", losses={"A": 1, "B": 1}, cap=80)])
        result = solve(rows, **limits)
        self.assertEqual(result["status"], "infeasible")
        self.assertEqual(result["gaps"], {"scenario:common": "20"})
        self.assertEqual(quantities(result), {"A": 50, "B": 50})
        rows["A"].update(lower=40, suggested=40)
        repair = solve(rows, **limits)
        self.assertEqual(repair["status"], "reduce_only")
        self.assertEqual(repair["gaps"], {"scenario:common": "10"})
        self.assertEqual(quantities(repair), {"A": 40, "B": 50})
        rows["B"].update(lower=40, suggested=40)
        repaired = solve(rows, **limits)
        self.assertEqual(repaired["status"], "optimal")
        self.assertEqual(quantities(repaired), {"A": 40, "B": 40})

    def test_budgeted_search_retains_fixed_rows_and_checks_result(self):
        rows = {a: position(0, goal=2, upper=2) for a in "ABC"}
        rows["other"] = position(1)
        result = solve(rows, cash=6, equity_cap=5, max_combinations=2)
        self.assertEqual(result["status"], "fallback")
        self.assertFalse(result["exact"])
        self.assertEqual(result["combinations"], 8)
        self.assertEqual(quantities(result), {"other": 1, "A": 2, "B": 2, "C": 0})
        self.assertFalse(result["gaps"])
        self.assertEqual(result, solve(dict(reversed(list(rows.items()))), cash=6,
                                       equity_cap=5, max_combinations=2))

    def test_reject_uncovered_risk_and_invalid_evidence(self):
        scenario = dict(id="shock", losses={"A": 1}, cap=10)
        rows = {"A": position(3)}
        for overrides in (dict(scenarios=[dict(scenario, losses={})]),
                          dict(scenarios=[scenario, scenario]),
                          dict(direction_caps={"unmapped": 1}), dict(max_combinations=0)):
            with self.assertRaises(ValueError):
                solve(rows, cash=1, equity_cap=3, **overrides)
        for bad in (dict(pending_sell=4), dict(lower=3, upper=2), dict(values={3: 2, "3.0": 1})):
            with self.assertRaises(ValueError):
                solve({"A": position(3, **bad)}, cash=1, equity_cap=3)


class IndependentBatches(unittest.TestCase):
    def test_one_sided_fills_and_waiting_quantities_never_break_spread_cap(self):
        limits = dict(cash=0, equity_cap=200, scenarios=[
            dict(id="up", losses={"A": 1, "B": -1}, cap=20),
            dict(id="down", losses={"A": -1, "B": 1}, cap=20)])
        rows = {a: position(100, goal=50, lower=50) for a in "AB"}
        targets = solve(rows, **limits)["targets"]
        self.assertEqual(targets, {"A": "50", "B": "50"})
        for size in (20, 20, 10):
            result = batches(rows, targets, **limits)
            self.assertEqual(quantities(result, "quantities"), {"A": size, "B": size})
            self.assertEqual(result["status"], "ready" if size == 10 else "partial")
            for a, b in product(range(size + 1), repeat=2):
                self.assertLessEqual(abs((rows["A"]["held"] - a) - (rows["B"]["held"] - b)), 20)
            for row in rows.values():
                row["pending_sell"] = size
            rows["A"].update(held=rows["A"]["held"] - size, pending_sell=0)
            waiting = batches(rows, targets, **limits)
            self.assertEqual(quantities(waiting, "quantities")["A"], 0)
            rows["B"].update(held=rows["B"]["held"] - size, pending_sell=0)
        self.assertEqual(batches(rows, targets, **limits)["status"], "idle")

    def test_buy_waits_for_confirmed_exposure_room_and_conflicts_block(self):
        rows = {"A": position(10, lower=0, pending_sell=5, upper=20),
                "B": position(0, upper=10)}
        result = batches(rows, {"A": 0, "B": 10}, cash=10, equity_cap=10)
        self.assertEqual(quantities(result, "quantities"), {"A": 5, "B": 0})
        self.assertEqual(result["barriers"]["B"], ["equity"])
        conflict = batches(rows, {"A": 10, "B": 0}, cash=10, equity_cap=20)
        self.assertEqual(conflict["status"], "blocked")
        self.assertIn("pending_conflict", conflict["barriers"]["A"])
        rows["A"].update(held=5, pending_sell=0)
        later = batches(rows, {"A": 0, "B": 10}, cash=10, equity_cap=10)
        self.assertEqual(quantities(later, "quantities"), {"A": 5, "B": 5})

    def test_over_limit_only_deleverages_and_respects_fractional_lots(self):
        rows = {"A": position(10, lower=0), "B": position(0, upper=4, step="0.25", buy_cost="1.1")}
        result = batches(rows, {"A": 8, "B": 4}, cash=3, equity_cap=9)
        self.assertEqual(quantities(result, "quantities"), {"A": 2, "B": 0})
        self.assertIn("reduce_only", result["barriers"]["B"])
        rows["A"]["held"] = 8
        result = batches(rows, {"A": 8, "B": 4}, cash=3, equity_cap=12)
        self.assertEqual(quantities(result, "quantities")["B"], Decimal("2.50"))
        self.assertLessEqual(Decimal(result["worst_case"]["cash"]), 3)
        with self.assertRaises(ValueError):
            batches(rows, {"A": 8}, cash=3, equity_cap=12)
