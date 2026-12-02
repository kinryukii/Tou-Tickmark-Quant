import unittest

from tickmark.account import Account
from tickmark.replay import replay_scores


def time(day, hour):
    return f"2025-03-{day:02}T{hour}:00+00:00"


def pred(asset, day, score, fold=1):
    return dict(sample_id=f"{asset}-{day}", asset=asset, prediction=score, fold=fold,
                decision_at=time(day, "21:00"), available_at=time(day + 1, "14:30"),
                end_at=time(10, "21:00"), missing_reason="" if score is not None else "no_features")


def bar(asset, day, kind, price, volume=100000):
    return dict(asset=asset, at=time(day, "14:30" if kind == "open" else "21:00"),
                kind=kind, known_at=time(day, "14:30" if kind == "open" else "21:00"),
                price=price, volume=volume, price_basis="as_traded", currency="USD",
                settle_at=time(day + 1, "14:30"), split_ratio=1, dividend_per_share=0,
                ex_at=None, pay_at=None)


def run(rows, tape, scenario="normal", passive=None, excluded=(), sectors=None):
    meta = {r["sample_id"]: {"trade_eligible": r["asset"] not in excluded,
                             "sector": (sectors or {}).get(r["asset"])} for r in rows}
    return replay_scores(rows, meta, tape, initial_cash=100, scenario=scenario, passive=passive,
                         sector_neutral=sectors is not None)


class ReplayTests(unittest.TestCase):
    def test_fold_continuity_settlement_eligibility_and_trace(self):
        rows = [pred("A", 2, 6, 0), pred("A", 3, 1), pred("B", 3, -1), pred("C", 3, 99),
                pred("B", 4, 1, 2), pred("C", 4, None, 2)]
        tape = [bar("A", 3, "close", 10), bar("B", 3, "close", 5), bar("A", 4, "open", 10), bar("A", 4, "close", 11),
                bar("A", 5, "open", 12), bar("B", 5, "open", 5),
                bar("A", 5, "close", 12), bar("B", 5, "close", 5),
                bar("B", 6, "open", 5), bar("B", 10, "close", 5)]
        result = run(rows, tape, excluded=("C",))
        self.assertTrue(result["metrics"]["replay_verified"])
        actions = result["trace"]
        buys_a = [t for t in actions if t["asset"] == "A" and t.get("side") == "buy"]
        sells_a = [t for t in actions if t["asset"] == "A" and t.get("side") == "sell"]
        self.assertEqual(len(buys_a), 1)
        self.assertEqual(buys_a[0]["sample_id"], "A-3")
        self.assertEqual(len(sells_a), 1)
        self.assertEqual(sells_a[0]["at"], time(5, "14:30"))
        self.assertFalse(any(t["order_id"] for t in actions if t["asset"] == "C"))
        significant_b = [t for t in actions if t["asset"] == "B" and t.get("filled_quantity", 0) > 1]
        self.assertEqual(significant_b[0]["at"], time(6, "14:30"))
        a = Account.replay(100, result["journal"])
        self.assertGreater(a.positions["B"], 0)
        self.assertEqual(a.positions["A"], 0)
        self.assertEqual(float(a.snapshot({"B": 5})["nav_after_tax"]), result["metrics"]["nav_after_tax"])

    def test_missing_score_and_asynchronous_quote_cannot_force_early_sale(self):
        rows = [pred("A", 3, 1), pred("A", 4, None)]
        tape = [bar("A", 3, "close", 10), bar("B", 3, "close", 5), bar("A", 4, "open", 10), bar("B", 5, "open", 999),
                bar("A", 6, "open", 12), bar("A", 10, "close", 12)]
        result = run(rows, tape)
        sale = next(t for t in result["trace"] if t.get("side") == "sell")
        self.assertEqual(sale["at"], time(6, "14:30"))
        before_sale = next(c for c in result["curve"] if c["at"] == time(5, "14:30"))
        self.assertIn("A", before_sale["stale_held_assets"])
        self.assertLess(before_sale["nav_after_tax"], 100)
        self.assertTrue(any(t["status"] == "missing_score_cash" for t in result["trace"]))
        self.assertEqual(sale["prediction"], None)

    def test_corporate_action_cash_and_transaction_cost_comparison(self):
        rows = [pred("A", 3, 1), pred("A", 5, -1)]
        tape = [bar("A", 3, "close", 10), bar("B", 3, "close", 5), bar("A", 4, "open", 10), bar("A", 5, "open", 5),
                bar("A", 6, "open", 5), bar("A", 10, "close", 5)]
        tape[3].update(split_ratio=2, dividend_per_share="0.5", ex_at=tape[3]["at"],
                       pay_at=time(8, "14:30"), dividend_category="us_ordinary_treaty")
        n = run(rows, tape)
        h = run(rows, tape, "high")
        self.assertGreater(n["metrics"]["nav_after_tax"], h["metrics"]["nav_after_tax"])
        self.assertGreater(n["metrics"]["withholding"], 0)
        self.assertGreater(n["metrics"]["fees"], 0)
        event = {e["type"]: e["at"] for e in n["journal"]}
        self.assertEqual(event["dividend_right"], time(5, "14:30"))
        self.assertEqual(event["dividend_pay"], time(8, "14:30"))
        self.assertTrue(n["metrics"]["replay_verified"])

    def test_passive_uses_earliest_executable_price_and_capacity(self):
        rows = [pred("A", 3, None)]
        tape = [bar("SPY", 3, "open", 10), bar("SPY", 4, "open", 10, None),
                bar("SPY", 5, "open", 10, 20), bar("SPY", 6, "open", 10),
                bar("SPY", 10, "close", 11)]
        r = run(rows, tape, passive="SPY")
        m = r["metrics"]
        self.assertEqual(m["missing_volume_windows"], 1)
        self.assertGreater(m["capacity_shortfall_notional"], 0)
        fills = [t for t in r["trace"] if t["fill_id"]]
        self.assertEqual(fills[0]["filled_quantity"], 2)
        self.assertEqual(fills[0]["at"], time(5, "14:30"))
        self.assertTrue(all(t["asset"] == "SPY" for t in fills))
        self.assertTrue(all(t["side"] == "buy" for t in fills))
        self.assertGreater(m["nav_after_tax"], 100)

    def test_backdated_actions_and_unsupported_currency_fail(self):
        rows = [pred("A", 3, 1)]
        b = bar("A", 4, "open", 10)
        with self.assertRaises(ValueError):
            run(rows, [dict(b, currency="JPY")])
        with self.assertRaisesRegex(ValueError, "known_at"):
            run(rows, [dict(b, known_at=None)])
        with self.assertRaises(ValueError):
            run(rows, [dict(b, split_ratio=2, ex_at=time(3, "14:30"))])

    def test_sector_budget_reserves_cash_and_uses_only_published_prices(self):
        rows = [pred("A", 3, 1), pred("B", 3, -1), pred("C", 3, 1)]
        tape = [bar("A", 2, "close", 20), dict(bar("A", 3, "close", 50), known_at=time(4, "14:31")),
                bar("B", 3, "close", 10), bar("C", 3, "close", 10), bar("A", 4, "open", 10),
                bar("C", 4, "open", 10)]
        neutral = run(rows, tape, excluded=("C",), sectors={"A": "Tech", "B": "Bank", "C": "Energy"})
        buy = next(t for t in neutral["trace"] if t["fill_id"])
        self.assertEqual(buy["decision_reference_price"], 20)
        self.assertLess(buy["target"], 2.5)
        self.assertGreater(buy["target"], 2.4)
        self.assertGreater(neutral["metrics"]["available_cash"], 74)
        normal = run(rows, tape, excluded=("C",))
        normal_buy = next(t for t in normal["trace"] if t["fill_id"])
        self.assertGreater(normal_buy["target"], 4.9)

    def test_model_unready_folds_do_not_advance_either_account(self):
        rows = [dict(pred("A", 3, None), model_ready=False), dict(pred("A", 4, 1, 2), model_ready=True)]
        tape = [bar(asset, day, kind, price) for asset in ("SPY", "QQQ", "A")
                for day, kind, price in ((3,"close",20), (4,"open",2), (4,"close",15), (5,"open",10))]
        for passive in (None, "SPY", "QQQ"):
            result = run(rows, tape, passive=passive)
            first = next(t for t in result["trace"] if t["fill_id"])
            self.assertEqual(result["metrics"]["first_decision"], time(4, "21:00"))
            self.assertEqual(first["at"], time(5, "14:30"))
            self.assertEqual(first["decision_reference_price"], 15)
            self.assertEqual(result["curve"][-1]["at"], time(10, "21:00"))

    def test_cash_and_missing_data_are_distinct_from_an_observed_nonfill(self):
        rows = [pred("A", 3, 1)]
        tape = [bar("A", 3, "close", 10), bar("A", 4, "open", 10, 0), bar("A", 10, "close", 12)]
        m = run(rows, tape)["metrics"]
        self.assertEqual(m["evaluation_status"], "evaluable_unfilled")
        self.assertEqual(m["evaluation_issues"], [])
        cash = run([pred("A", 3, -1)], tape)["metrics"]
        self.assertEqual(cash["evaluation_status"], "evaluable_cash")
        for blocked, reason in (([tape[0]], "missing_execution_quote"),
                                ([tape[0], dict(tape[1], volume=None)], "missing_execution_volume"),
                                ([tape[1]], "missing_decision_reference"),
                                ([tape[0], dict(tape[1], volume=9999)], "missing_terminal_mark")):
            m = run(rows, blocked)["metrics"]
            self.assertEqual(m["evaluation_status"], "not_evaluable")
            self.assertIn(reason, m["evaluation_issues"])
            self.assertTrue(m["replay_verified"])
        etf = run(rows, [bar("SPY", 3, "close", 10)], passive="SPY")["metrics"]
        self.assertEqual(etf["evaluation_status"], "not_evaluable")
        self.assertIn("passive_no_fills", etf["evaluation_issues"])

    def test_all_unavailable_or_unpriced_remains_cash_and_records_reason(self):
        rows = [pred("A", 3, None), pred("B", 3, 2)]
        res = run(rows, [bar("X", 4, "open", 8)])
        self.assertEqual(res["metrics"]["nav_after_tax"], 100)
        self.assertEqual(res["journal"], [])
        self.assertEqual(res["metrics"]["status_counts"], {"missing_score_cash": 1, "missing_decision_reference": 1})



    def test_same_open_orders_are_committed_before_realized_capacity(self):
        rows = [pred("A", 3, 1), pred("B", 3, 1)]
        tape = [bar("A", 3, "close", 10), bar("B", 3, "close", 10),
                bar("A", 4, "open", 20), bar("B", 4, "open", 10),
                bar("A", 10, "close", 10), bar("B", 10, "close", 10)]
        def batch(volume):
            changed = [dict(r, volume=volume) if r is tape[2] else r for r in tape]
            return run(rows, changed)
        results = [batch(v) for v in (100000, 0, None)]
        submissions = [[(e["asset"], e["target"], e["quantity"], e["limit_price"])
                        for e in out["journal"] if e["type"] == "order"] for out in results]
        self.assertTrue(submissions[0])
        self.assertEqual(submissions[0], submissions[1])
        self.assertEqual(submissions[0], submissions[2])
        for res in results:
            types = [e["type"] for e in res["journal"] if e["at"] == time(4, "14:30")]
            self.assertTrue(types[0] == "order")
            if "fill" in types:
                self.assertLess(max(i for i,k in enumerate(types) if k == "order"), types.index("fill"))

    def test_future_shocks_future_members_and_labels_preserve_prefix_orders_and_fills(self):
        rows = [pred("A", 3, 2), pred("A", 4, -1)]
        tape = [bar("A", 2, "close", 12),
                dict(bar("A", 3, "close", 50), known_at=time(4, "21:01")),
                bar("A", 4, "open", 10, 10000), bar("A", 4, "close", 11),
                bar("A", 5, "open", 10), bar("A", 10, "close", 10)]
        res = run(rows, tape)
        shocked = [dict(b) for b in tape]
        shocked[1]["price"] = 600
        shocked[3].update(price=99, volume=999999999)
        shocked[4].update(price=1, volume=0)
        shocked[5]["price"] = 999
        # The future member's historical dividend and split cannot create events in today's account.
        extra = dict(bar("LATER", 4, "open", 11), split_ratio=3, dividend_per_share=1,
                     ex_at=time(4, "14:30"), pay_at=time(5, "14:30"), dividend_category="us_ordinary_treaty")
        future = [dict(rows[0], y=-99999, label_missing_reason="new realization"),
                  dict(rows[1], prediction=100000, y=12345), pred("LATER", 5, 9)]
        changed = run(future, shocked + [extra])
        cutoff = time(4, "14:30")
        prefix = lambda group, k: [v for v in group[k] if v["at"] <= cutoff]
        self.assertEqual(prefix(res, "journal"), prefix(changed, "journal"))
        a = next(t for t in res["trace"] if t["fill_id"])
        b = next(t for t in changed["trace"] if t["fill_id"])
        self.assertEqual(a, b)
        self.assertEqual(a["decision_reference_price"], 12)
        self.assertEqual(a["at"], time(4, "14:30"))

    def test_missing_prediction_row_fails_instead_of_reallocating_other_sleeves(self):
        rows = [pred("A", 3, 2), pred("B", 3, 1)]
        meta = {r["sample_id"]: {"trade_eligible": True} for r in rows}
        with self.assertRaisesRegex(ValueError, "coverage"):
            replay_scores(rows[:1], meta, [], initial_cash=100, scenario="normal")

    def test_intraday_earliest_never_fills_at_earlier_open_or_from_closing_volume(self):
        r = dict(pred("A", 3, 1), available_at=time(4, "15:30"))
        tape = [bar("A", 3, "close", 10), bar("A", 4, "open", 7, 999999),
                bar("A", 4, "close", 8, 99999999), bar("A", 5, "open", 12, None),
                bar("A", 5, "close", 12, 99999999), bar("A", 6, "open", 9, 10),
                bar("A", 10, "close", 9)]
        out = run([r], tape)
        fills = [t for t in out["trace"] if t["fill_id"]]
        self.assertEqual([(v["at"], v["filled_quantity"]) for v in fills], [(time(6, "14:30"), 1)])
        self.assertIn("missing_execution_quote", out["metrics"]["evaluation_issues"])
        self.assertIn("missing_execution_volume", out["metrics"]["evaluation_issues"])


    def test_unreported_window_outcomes_cannot_fund_an_intraday_decision(self):
        rows = [pred("A", 3, 1), pred("B", 3, -1),
                dict(pred("A", 4, -1), decision_at=time(4, "15:00")),
                dict(pred("B", 4, 1), decision_at=time(4, "15:00"))]
        tape = [bar("A", 3, "close", 10), bar("B", 3, "close", 10),
                dict(bar("A", 4, "open", 10), known_at=time(4,"16:00")),
                bar("B", 4, "open", 10), bar("A", 5, "open", 12), bar("B", 5, "open", 9)]
        for volume in (0,1000):
            tape[2]["volume"] = volume
            out = run(rows, tape)
            self.assertIn("unconfirmed_execution_state", out["metrics"]["evaluation_issues"])
            self.assertFalse(any(t["order_id"] for t in out["trace"] if t["decision_at"] == time(4,"15:00")))
            self.assertEqual({t["asset"] for t in out["trace"] if t["status"] == "unconfirmed_execution_state"}, {"A","B"})

    def test_held_unpublished_mark_cannot_resize_the_next_panel(self):
        rows = [pred("A", 3, 1), pred("A", 4, 1), pred("B", 4, 1)]
        tape = [bar("A", 3, "close", 10), bar("B", 3, "close", 10),
                bar("A", 4, "open", 10),
                dict(bar("A", 4, "close", 20), known_at=time(5, "19:00")),
                bar("A", 5, "open", 10), bar("B", 5, "open", 10),
                bar("A", 10, "close", 10), bar("B", 10, "close", 10)]
        original = run(rows, tape)
        tape[3]["price"] = 500
        shocked = run(rows, tape)
        get_orders = lambda r: [(t["asset"], t["target"], t["ordered_quantity"], t.get("filled_quantity"))
                                for t in r["trace"] if t["order_id"] and t["decision_at"] == time(4,"21:00")]
        self.assertTrue(get_orders(original))
        self.assertEqual(get_orders(original), get_orders(shocked))

if __name__ == "__main__":
    unittest.main()
