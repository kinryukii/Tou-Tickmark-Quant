"""Check decision-time T7 subject, sizing, execution constraints and release modes."""
import tempfile
import unittest
from pathlib import Path

from tickmark import account, storage, t7_plan, t7_position
from tickmark.layout import Layout


class PlanTests(unittest.TestCase):
    clock = "2025-02-04T21:05:00Z"

    def target(self, scores, budget=1):
        return {**t7_position.make_target("acct", self.clock, scores, equity_budget=budget),
                "variant": "fixed_equal", "scope": "engineering", "run_id": "fixture-run"}

    def plan(self, book, target, references=None, **options):
        if references is None:
            references = {a: dict(price=10, available_at=self.clock) for a in ("A", "B", "C")}
        return t7_plan.make_plan(target, book, account_id="acct", decision_at=self.clock,
                                 references=references, **{"account_available_at": self.clock, **options})

    def test_pending_orders_cash_constraints_and_lots(self):
        book = account.Account(100)
        book.order_for_target("buy-A", "A", 5, 10)
        book.simulate_fill("fill-A", "buy-A", 10, 100, 2025, slippage_bps=0, fee_bps=0)
        book.order_for_target("working-sell", "A", 3, 10)
        book.order_for_target("working-buy", "B", 1, 10)
        before = book.events
        target = self.target({"A": 0, "B": 1})
        limits = {"A": dict(available_at=self.clock, max_sell_qty=2),
                  "B": dict(available_at=self.clock, max_buy_qty=3.25, precision=0.5)}
        plan = self.plan(book, target, execution_limits=limits)
        a, b = (plan["legs"][k] for k in ("A", "B"))
        self.assertEqual((a["held_quantity"], a["pending_sell"], a["side"], account.number(a["planned_quantity"])),
                         ("5", "2", "sell", 2))
        self.assertEqual((b["pending_buy"], b["side"], account.number(b["planned_quantity"])), ("1", "buy", 3))
        self.assertEqual(account.number(plan["remaining_planning_cash"]), 10)
        self.assertEqual(book.events, before)
        self.assertEqual(self.plan(book, target, execution_limits=limits)["plan_id"], plan["plan_id"])
        unrestricted = self.plan(book, target)
        self.assertEqual(account.number(unrestricted["legs"]["B"]["planned_quantity"]), 4)
        self.assertNotEqual(unrestricted["plan_id"], plan["plan_id"])
        opposite = self.plan(book, self.target({"A": 1, "B": 0}))
        self.assertEqual(opposite["legs"]["A"]["reason"], "opposite_order_working")
        self.assertEqual(opposite["legs"]["B"]["reason"], "opposite_order_working")

    def test_cash_is_reserved_across_buys_no_assumed_proceeds_and_missing_inputs(self):
        book = account.Account(100)
        book.order_for_target("a", "A", 10, 10)
        book.simulate_fill("fill", "a", 10, 100, 2025, slippage_bps=0, fee_bps=0)
        target = self.target({"B": 1})
        plan = self.plan(book, target)
        self.assertEqual(plan["legs"]["A"]["side"], "sell")
        self.assertEqual(plan["legs"]["B"]["side"], "hold")
        self.assertEqual(account.number(plan["legs"]["B"]["target_quantity"]), 10)
        missing = self.plan(book, target, references={"B": dict(price=10, available_at=self.clock)})
        self.assertEqual(missing["status"], "missing_holdings_reference")
        self.assertTrue(all(leg["side"] == "hold" for leg in missing["legs"].values()))
        liquid = account.Account(100)
        both = self.plan(liquid, self.target({"B": 1, "C": 1}), fee_bps=100, precision=1)
        self.assertLessEqual(sum(account.number(row["planned_quantity"]) * 10 * account.D("1.01")
                                 for row in both["legs"].values()), 100)
        halt = self.plan(liquid, target, execution_limits={"B": dict(available_at=self.clock, tradable=False)})
        self.assertEqual(halt["legs"]["B"]["reason"], "not_tradable")
        with self.assertRaisesRegex(ValueError, "reference"):
            self.plan(book, target, references={"B": dict(price=10, available_at="2025-02-04T21:06:00Z")})
        with self.assertRaisesRegex(ValueError, "execution limit"):
            self.plan(book, target, execution_limits={"B": dict(available_at="2025-02-04T21:06:00Z")})
        with self.assertRaisesRegex(ValueError, "after the decision"):
            self.plan(book, target, account_available_at="2025-02-04T21:06:00Z")

    def test_release_needs_frozen_account_for_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Layout(*(Path(tmp) / n for n in ("src", "data", "fit", "results", "analysis", "sealed")))
            t7_position._fixture(project.data)
            manifest = storage.read(project.data / t7_position.MANIFEST)
            part = manifest["partitions"][0]
            path = project.data / part["path"]
            row, = storage.read_lines(path)
            row["plan_inputs"]["reference_source"] = "unfrozen"
            with self.assertRaisesRegex(ValueError, "frozen account and sources"):
                t7_plan.read_inputs(row, manifest["planning"], t7_position._stamp(row["available_at"]))
            row.pop("plan_inputs")
            manifest.pop("planning")
            storage.write_lines(path, [row])
            part["sha256"] = storage.file_hash(path)
            storage.write(project.data / t7_position.MANIFEST, manifest)
            frozen, parts, limit = t7_position._delivery(project.data, "2026-01-01", "synthetic")
            result = t7_position._publish(project, "engineering", frozen, parts, limit)
            self.assertEqual(result["plan_status"], "target_only_no_account_inputs")
            self.assertEqual(result["plans"], 0)
            self.assertIsNone(result["plans_path"])
