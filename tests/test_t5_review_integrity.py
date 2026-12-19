"""No files or market data. Exercise the T5 contract through normal T7 planning."""
from datetime import datetime, timezone
from unittest import TestCase

from tickmark import account, t5_continuation, t7_plan, t7_position, t7_review


def stamp(minute):
    return datetime(2025, 2, 4, 15, minute, tzinfo=timezone.utc)


class InventoryReview(TestCase):
    def setUp(self):
        self.book = account.Account(10000)
        self.inventory = t7_review.Inventory()
        self.trade(1, 100, 10)

    def trade(self, minute, goal, price, volume=20000):
        order = self.book.order_for_target(str(minute), "A", goal, price)
        self.assertIsNotNone(order)
        fill = self.book.simulate_fill("f"+str(minute), str(minute), price, volume, 2025,
                                       fee_bps=0, slippage_bps=0)
        self.inventory.fill(self.book, fill, stamp(minute))

    def advice(self, minute, target):
        cycle = self.inventory.cycles["A"]
        held = self.book.positions["A"]
        snapshot = t7_review.holding_snapshot("test", "A", self.book, cycle)
        return dict(id="r"+str(minute), held=held, available_at=stamp(minute).isoformat(),
                    snapshot_id=snapshot,
                    values=[dict(remaining=q, net_value_usd=v) for q,v in ((0,0),(target,30),(held,10))])

    def plan(self, minute, advice, account_id="test", commitments=None, price=12):
        at = stamp(minute)
        clock = at.isoformat()
        info = dict(available_at=clock, holding=advice)
        review = t7_review.Review(self.inventory, at, dict(rebalance=False,allow_add=True),
                                  t7_review.VALUE, {"A":info}, commitments=commitments)
        target = t7_position.make_target(account_id, clock, {"A":1}, equity_budget=1)
        result = t7_plan.make_plan(target, self.book, account_id=account_id, decision_at=clock,
                                   account_available_at=clock, references={"A":dict(available_at=clock,price=price)},
                                   review=review)
        return result["legs"]["A"]

    def test_same_share_count_different_basis_requires_new_valuation(self):
        old = self.advice(2, 40)
        self.trade(3, 50, 11)
        self.trade(4, 100, 12)
        self.assertEqual((self.book.positions["A"], self.book.basis["A"],
                          self.inventory.cycles["A"]["acquired"], self.book.realized_by_year[2025]),
                         (100, 1100, 150, 50))
        with self.assertRaisesRegex(ValueError,"acquisition cycle"):
            self.plan(5, old)
        # Merely refreshing the timestamp must not repair a stale economic snapshot.
        old["available_at"] = stamp(5).isoformat()
        with self.assertRaisesRegex(ValueError,"snapshot"):
            self.plan(6, old)
        fresh = self.plan(7, self.advice(6, 40))
        self.assertEqual(fresh["side"], "sell")
        self.assertEqual(account.number(fresh["planned_quantity"]), 60)

    def test_partial_fill_and_open_remainder_are_not_sold_twice(self):
        first = self.advice(2, 30)
        self.assertEqual(account.number(self.plan(3, first)["planned_quantity"]), 70)
        # 50 filled, 20 live. A second copy cannot reduce the remaining position.
        self.trade(4, 30, 11, volume=500)
        repeated = self.plan(5, first)
        self.assertEqual((repeated["side"], repeated["review"]["holding_review"]), ("hold",None))
        with self.assertRaisesRegex(ValueError,"Changed repeated"):
            self.plan(6, dict(first, held=50))
        fresh = self.advice(6, 30)
        leg = self.plan(7, fresh)
        self.assertEqual(leg["side"], "hold")
        self.assertEqual(account.number(leg["pending_sell"]), 20)
        self.assertEqual(account.number(leg["planned_quantity"]), 0)
        view = leg["review"]["holding_review"]
        self.assertEqual(account.number(view["actual_cumulative_exit"]), account.number("0.5"))
        self.assertEqual(account.number(view["suggested_cumulative_exit"]), account.number("0.7"))
        self.assertEqual(account.number(view["exit_fraction"]), account.number("0.4"))
        self.assertEqual(view["snapshot_id"], fresh["snapshot_id"])

    def test_order_revision_settlement_and_account_identity(self):
        old = self.advice(2, 30)
        with self.assertRaisesRegex(ValueError,"snapshot"):
            self.plan(3, old, account_id="other")
        with self.assertRaisesRegex(ValueError,"snapshot"):
            self.plan(3, dict(old, snapshot_id=None))
        self.trade(4, 30, 11, volume=500)
        after_partial = self.advice(5,30)
        self.book.apply(dict(type="cancel_request", id="request", order_id="4"))
        with self.assertRaisesRegex(ValueError,"snapshot"):
            self.plan(6, after_partial)
        self.book.apply(dict(type="cancel_confirm", id="cancel", order_id="4", final_filled=50))
        before_settle = self.advice(7,30)
        self.book.apply(dict(type="settle", id="settled", fill_id="f4"))
        with self.assertRaisesRegex(ValueError,"snapshot"):
            self.plan(8, before_settle)
        after = self.plan(10, self.advice(9,30))
        self.assertEqual((after["side"],account.number(after["planned_quantity"])),("sell",20))

    def test_h1_wait_and_reduce_use_same_continuation_on_distinct_ledgers(self):
        # Common decision at 15:03, next review 15:33, both cash by 15:40.
        # Freeze continuation: sell half the *remaining* position, then close.
        initial = self.book.snapshot({"A":12})["nav_after_tax"]
        self.assertEqual(initial, 10200)
        start = self.book, self.inventory

        def approve_and_fill(minute, price, target):
            fresh = self.advice(minute - 1, target)
            leg = self.plan(minute, fresh, price=price)
            self.assertEqual(leg["side"], "sell")
            quantity = account.number(leg["planned_quantity"])
            self.assertEqual(self.book.positions["A"] - quantity, target)
            self.trade(minute + 1, target, price)
            self.assertEqual(self.book.positions["A"], target)

        def adjust(book, inventory, pending):
            self.book, self.inventory = book, inventory
            approve_and_fill(3, 12, 60)

        def advance(book, inventory, pending, end):
            self.book, self.inventory = book, inventory
            reduce_now = book.positions["A"] == 60
            before = self.book.snapshot({"A":11})
            held = before["positions"]["A"]
            self.assertEqual(before["cost_basis"]["A"], held*10)
            self.assertEqual(before["unsettled_sales"], 480 if reduce_now else 0)
            self.assertEqual(before["capital_tax"], 16 if reduce_now else 0)
            self.assertEqual(self.inventory.cycles["A"]["acquired"], 100)
            approve_and_fill(33, 11, held/2)
            self.assertEqual(self.book.basis["A"], 300 if reduce_now else 500)
            self.trade(40, 0, 9)
            self.assertNotIn("A", self.inventory.cycles)
            result = self.book.snapshot({})
            self.assertEqual(result["cash"], 9000)  # All sales still receivable.
            self.assertEqual(result["capital_tax"], 16 if reduce_now else 0)
            return dict(policy_id="half_then_exit", end_at=end, evaluation_status="evaluable",
                        available_at=stamp(42 if reduce_now else 41))

        label = t5_continuation.paired_h1(*start, {}, account_id="test", asset="A",
                decision_at=stamp(3), inputs_available_at=stamp(2), end_at=stamp(40), marks={"A":12}, terminal_marks={},
                terminal_available_at=stamp(40), cutoff="2025-03-01", fit_at=stamp(43),
                policy_id="half_then_exit", action_id="reduce_40", adjust=adjust, advance=advance)
        self.assertEqual(label["paths"]["wait"]["terminal"]["nav_after_tax"],10000)
        self.assertEqual(label["paths"]["adjust"]["terminal"]["nav_after_tax"],10064)
        self.assertEqual(label["difference_usd"],dict(nav_gross=80,nav_after_cost=80,nav_after_tax=64))
        self.assertEqual(label["gseq_bps"], account.number(640000)/10200)
        self.assertEqual(label["available_at"],stamp(42).isoformat())
        self.assertEqual(start[0].positions["A"],100)

    def test_h1_retains_pending_and_refuses_late_or_unequal_paths(self):
        self.book.order_for_target("working","A",80,12)
        pending = {"A":dict(waiting=10)}
        def adjust(book,state,p):
            self.assertEqual(book.orders["working"].open_quantity,20)
            p["A"]["waiting"] = 0
            book.apply(dict(type="cancel_request",id="req",order_id="working"))
            book.apply(dict(type="cancel_confirm",id="done",order_id="working",final_filled=0))
        def evaluate(available=stamp(3),limit="2025-03-01",**changes):
            def advance(book,state,p,end):
                if p["A"]["waiting"]:
                    self.assertEqual(book.orders["working"].open_quantity,20)
                rc = dict(policy_id="policy",end_at=end,available_at=stamp(41),evaluation_status="evaluable")
                return rc if p["A"]["waiting"] else dict(rc,**changes)
            return t5_continuation.paired_h1(self.book,self.inventory,pending,account_id="test",asset="A",
                   decision_at=stamp(3),inputs_available_at=available,end_at=stamp(40),marks={"A":12},terminal_marks={"A":11},
                   terminal_available_at=stamp(40),cutoff=limit,fit_at=stamp(43),
                   policy_id="policy",action_id="cancel",adjust=adjust,advance=advance)
        self.assertEqual(evaluate()["gseq_bps"],0)
        with self.assertRaisesRegex(ValueError,"boundary"):
            evaluate(available=stamp(4))
        with self.assertRaisesRegex(ValueError,"boundary"):
            evaluate(limit="2025-02-04")
        for change in (dict(policy_id="other"),dict(end_at=stamp(39)),dict(available_at=stamp(43)),
                       dict(evaluation_status="not_evaluable")):
            with self.assertRaisesRegex(ValueError,"continuation"):
                evaluate(**change)
        self.assertEqual(pending["A"]["waiting"],10)
        self.assertEqual(self.book.orders["working"].open_quantity,20)

    def test_waiting_plan_must_be_in_snapshot(self):
        advice = self.advice(2,30)
        waiting = dict(side="sell", waiting=account.number(70), plan_id="approved", limit=10)
        with self.assertRaisesRegex(ValueError,"snapshot"):
            self.plan(3, advice, commitments={"A":waiting})
        advice["snapshot_id"] = t7_review.holding_snapshot(
            "test", "A", self.book, self.inventory.cycles["A"], waiting)
        leg = self.plan(3, advice, commitments={"A":waiting})
        self.assertEqual((leg["side"], leg["review"]["source"]), ("hold","continue_existing_plan"))
        self.assertEqual(account.number(leg["review"]["approved"]),30)
