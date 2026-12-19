"""Synthetic T5 producer checks using exact account flows and a common terminal clock."""
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tickmark import labels, storage, t5, t5_data, t5_fixture, t5_replay
from tickmark.account import Account


START = "2024-01-08T15:30:00+00:00"
END = "2024-01-09T15:30:00+00:00"
OPENED = "2024-01-05T15:30:00+00:00"


def example(*, start=START, end=END):
    sources = {name: "fixture-" + name for name in t5_data.SOURCES}
    ledger = t5_replay.OpeningLedger("frozen-portfolio", 2000, sources["account"])
    history = [
        dict(type="order", id="entry", asset="A", side="buy", quantity="10", limit_price="100", fee_bps="0"),
        dict(type="fill", id="purchase", order_id="entry", quantity="10", price="100", reference_price="100",
             fee="0", year=2024),
    ]
    ledger.advance([dict(event, at=OPENED, known_at=OPENED) for event in history], as_of=start)
    terms = dict(policy=sources["policy"], cost_version=sources["cost"], tax_version=sources["tax"],
                 fee_bps="10", slippage_bps="0", precision="0.000001", participation="1",
                 sell_floor="0.01", cash_rule="unremunerated_usd", capital_tax_rule="annual_net_realized_20pct")
    def quote(at, price):
        return dict(asset="A", at=at, available_at=at, capacity_through=at, window_id=at,
                    source=sources["minute"], evidence="trade-" + at, settle_at=at,
                    price=price, volume=10)
    return ledger, dict(asset="A", decision_at=start, end_at=end, sources=sources, terms=terms,
                        fixed_exit=dict(at=end, known_at=OPENED, evidence="entry-schedule"),
                        now_quote=quote(start, "110"), next_quote=quote(end, "120"), marks={}, events=[],
                        coverage=dict(start_at=start, end_at=end, available_at=end,
                                      source=sources["account"], evidence="complete-event-set"))


class ReplayTest(unittest.TestCase):
    def test_equal_account_reuses_order_rules_and_confirms_before_review(self):
        from test_replay import bar, pred, run, time
        rows = [pred("A", 3, 1), pred("B", 3, -1), pred("A", 5, -1)]
        tape = [bar("A", 3, "close", 10), bar("A", 4, "open", 10), bar("A", 6, "open", 12)]
        tape[1]["fill_report_at"] = "2025-03-04T14:32:00+00:00"
        meta = [(r, {"trade_eligible": True, "sector": None}) for r in rows]
        actual, confirmed = t5_replay.replay_equal_opening_account(
            meta, tape, cutoff="2026-01-01", initial_cash=100)
        self.assertEqual(actual["journal"], run(rows, tape)["journal"])
        events = list(confirmed)
        self.assertTrue(any(r["type"] == "fill" for r in events))
        self.assertEqual(events[0]["known_at"], tape[1]["fill_report_at"])
        book = t5_replay.OpeningLedger("historical", 100, "simulated-account")
        review = labels.timestamp(time(4, "15:00"))
        book.advance((r for r in events if labels.timestamp(r["known_at"]) <= review), as_of=review)
        state = book.state("A", {"baseline_missing_reason": "normal_equal_has_no_fixed_exit"}, review)
        self.assertGreater(Decimal(state["cost_basis_usd"]), 0)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            t5_replay.replay_equal_opening_account(meta, tape, cutoff="2025-03-09", initial_cash=100)

    def test_simple_cost_seed_fills_and_imported_cost_basis(self):
        from test_replay import bar, pred, time
        cost = t5_replay.SIMPLE_COST_VERSION
        rows = [(pred("A", 3, 1), {"trade_eligible": True, "sector": None})]
        tape = [bar("A", 3, "close", 10), bar("A", 4, "open", 10)]
        tape[1]["fill_report_at"] = time(4, "14:32")
        result, confirmed = t5_replay.replay_equal_opening_account(
            rows, tape, cutoff="2026-01-01", initial_cash=100, cost_version=cost)
        fill, = [event for event in result["journal"] if event["type"] == "fill"]
        gross = Decimal(fill["quantity"]) * Decimal(fill["price"])
        self.assertEqual(Decimal(fill["fee"]), gross * Decimal("0.00132"))
        events = list(confirmed)
        as_of = time(4, "15:00")
        book = t5_replay.OpeningLedger("seed", 100, "seed-source", cost_version=cost)
        book.advance(events, as_of=as_of)
        self.assertEqual(book.book.basis["A"], gross + Decimal(fill["fee"]))

        for kind, field, wrong_value in (("order", "fee_bps", "1"), ("fill", "fee", "0")):
            with self.subTest(event=kind), self.assertRaises(ValueError):
                invalid = [dict(event, **{field: wrong_value}) if event["type"] == kind else event
                           for event in events]
                t5_replay.OpeningLedger("seed", 100, "seed-source", cost_version=cost).advance(invalid, as_of=as_of)

    def test_simple_cost_partial_fills_average_basis_and_year_end_pair(self):
        start = "2024-12-31T15:30:00+00:00"
        end = "2025-01-02T15:30:00+00:00"
        legacy, args = example(start=start, end=end)
        cost, tax = t5_replay.SIMPLE_COST_VERSION, t5_replay.SIMPLE_TAX_VERSION
        rate = t5_replay.SIMPLE_FEE_BPS
        args["sources"].update(cost=cost, tax=tax)
        args["terms"].update(cost_version=cost, tax_version=tax, fee_bps=rate, slippage_bps="100")
        args["now_quote"]["price"], args["next_quote"]["price"] = "100", "90"
        history = Account(3000)
        execution = dict(participation=1, slippage_bps=0, fee_bps=rate)
        for order, target, price, volumes in (("first", 10, 90, (4, 6)), ("second", 20, 110, (10,)),
                                              ("trim", 10, 120, (10,))):
            history.order_for_target(order, "A", target, price, fee_bps=rate)
            for index, volume in enumerate(volumes):
                history.simulate_fill(f"{order}-{index}", order, price, volume, 2024, **execution)
        history.apply(dict(id="cash-from-trim", type="settle", fill_id="trim-0"))
        partial_fees = [Decimal(e["fee"]) for e in history.events
                        if e["type"] == "fill" and e["order_id"] == "first"]
        self.assertEqual(partial_fees, [Decimal("0.4752"), Decimal("0.7128")])
        self.assertEqual(sum(partial_fees), Decimal("1.188"))

        book = t5_replay.OpeningLedger("year-end", 3000, args["sources"]["account"], cost_version=cost)
        book.advance((dict(e, at=OPENED, known_at=OPENED) for e in history.events), as_of=start)
        pair = t5_replay.review_pair(book, **args)
        self.assertEqual(Decimal(pair["state"]["cost_basis_usd"]), Decimal("1001.32"))
        self.assertEqual(Decimal(pair["state"]["realized_ytd_usd"]), Decimal("197.096"))
        # December's loss reduces the tax on the earlier gain. January's loss stays in its own year.
        for action, fee, nav in (("sell", "1.3068", "3147.57536"), ("hold", "1.17612", "3046.18068")):
            with self.subTest(action=action):
                branch = pair["paths"][action]
                self.assertEqual((branch["cost_version"], branch["tax_version"]), (cost, tax))
                self.assertEqual(Decimal(branch["sale_fee_usd"]), Decimal(fee))
                self.assertEqual(Decimal(branch["nav_after_tax_usd"]), Decimal(nav))
        with self.assertRaises(ValueError):
            t5_replay.review_pair(legacy, **args)
        for terms, sources in (({"fee_bps": "1"}, {}),
                               ({"cost_version": "legacy-cost"}, {"cost": "legacy-cost"}),
                               ({"tax_version": "legacy-tax"}, {"tax": "legacy-tax"})):
            with self.subTest(terms=terms), self.assertRaises(ValueError):
                t5_replay.review_pair(book, **{**args, "terms": {**args["terms"], **terms},
                                               "sources": {**args["sources"], **sources}})

    def test_import_native_t3_ledger_requires_its_tape_and_distinguishes_execution_and_confirmation(self):
        _, args = example()
        report = "2024-01-05T16:00:00+00:00"
        journal = [dict(type="order", id="entry", asset="A", side="buy", quantity="10",
                        limit_price="100", fee_bps="0", at=OPENED),
                   dict(type="fill", id="purchase", order_id="entry", quantity="10", price="100",
                        reference_price="100", fee="0", year=2024, window_id=OPENED,
                        market_volume="100", participation="1", at=OPENED)]
        quote = dict(kind="open", currency="USD", price_basis="as_traded", asset="A", at=OPENED,
                     known_at="2024-01-05T21:10:00+00:00", fill_report_at=report, price=100, volume=100)
        imported = list(t5_replay.confirmed_t3_events(journal, lambda asset, at: quote))
        self.assertEqual([e["known_at"] for e in imported], [report, report])
        ledger = t5_replay.OpeningLedger("portfolio", 2000, args["sources"]["account"])
        with self.assertRaisesRegex(ValueError, "point-in-time"):
            ledger.advance(imported, as_of=OPENED)
        ledger = t5_replay.OpeningLedger("portfolio", 2000, args["sources"]["account"])
        ledger.advance(imported, as_of=START)
        self.assertEqual(ledger.book.basis["A"], 1000)
        with self.assertRaisesRegex(ValueError, "original opening window"):
            list(t5_replay.confirmed_t3_events(journal, lambda asset, at: dict(quote, volume=99)))

    def test_historical_orders_use_only_post_submission_minutes(self):
        ledger, args = example()
        def bar(at, price):
            start = labels.timestamp(at)
            end = start + timedelta(minutes=1)
            return dict(asset="A", session=start.date().isoformat(), source=args["sources"]["minute"],
                        status="observed", start_at=at, end_at=end.isoformat(), open=price, volume=10,
                        published_at=(end + timedelta(seconds=8)).isoformat(),
                        settle_at=end.isoformat(), evidence="minute-" + at)
        args.update(now_quote=bar(START, 110), next_quote=bar(END, 120))
        terminal = (labels.timestamp(END) + timedelta(minutes=1)).isoformat()
        args["coverage"].update(end_at=terminal, available_at=terminal)
        pair = t5_replay.review_pair(ledger, historical_replay=True, **args)
        hold = pair["paths"]["hold"]
        self.assertEqual(hold["sell_review_at"], END)
        self.assertEqual(hold["execution_end_at"], terminal)
        self.assertEqual(hold["end_at"], terminal)
        self.assertEqual(hold["available_at"], args["next_quote"]["published_at"])
        self.assertEqual(Decimal(hold["nav_after_tax_usd"]), Decimal("2159.04"))
        raw = dict(pair, session=START[:10], asset="A", market="SPY", sector="IT", decision_at=START,
                   missing_reason="upstream_outage")
        part = dict(first="2024-01-01", last=END[:10], last_knowledge_date=END[:10])
        sessions = {d: tuple(labels.timestamp(d + t) for t in ("T14:30:00Z", "T21:00:00Z"))
                    for d in (START[:10], END[:10])}
        manifest = dict(sources=args["sources"], upstream={}, evidence_mode=pair["evidence_mode"],
                        label_version=pair["label_version"])
        row = t5_data._project(raw, part, manifest, sessions, {START[:10]: END[:10]}, "sample")
        self.assertEqual(row["end_at"], terminal)
        self.assertAlmostEqual(row["y"], 79.92)
        with self.assertRaisesRegex(ValueError, "mixed"):
            t5_data._project(raw, part, dict(sources=args["sources"]), sessions, {START[:10]: END[:10]}, "sample")
        early = dict(args["now_quote"], start_at="2024-01-08T15:29:00+00:00", end_at=START)
        with self.assertRaisesRegex(ValueError, "post-submission"):
            t5_replay.review_pair(ledger, historical_replay=True, **{**args, "now_quote": early})
        zero = dict(args["next_quote"], open=None, volume=0, status="zero")
        unfilled = t5_replay.review_pair(ledger, historical_replay=True, **{**args, "next_quote": zero})
        self.assertIsNone(unfilled["paths"])
        self.assertEqual(unfilled["label_missing_reason"], "execution_minute_zero")

    def test_separate_historical_manifest_and_walkforward_fit(self):
        mode, version, _ = t5_data.label_contract(True)
        def adapt(rows):
            for raw in rows:
                raw.update(evidence_mode=mode, label_version=version)
                for path in raw["paths"].values():
                    stop = labels.timestamp(path["sell_review_at"]) + timedelta(minutes=1)
                    terminal = labels.timestamp(path["end_at"]) + timedelta(minutes=1)
                    path.update(evidence_mode=mode, label_version=version, execution_start_at=path["sell_review_at"],
                                execution_end_at=stop.isoformat(), end_at=terminal.isoformat())
        with TemporaryDirectory() as temp:
            root = Path(temp) / "data"
            manifest = t5_fixture.write_fixture(root, count=10, mutate=adapt)
            self.assertFalse(t5_data.preflight(root, historical_replay=True)["ready"])
            storage.write(root / t5_data.HISTORICAL_MANIFEST, dict(manifest, evidence_mode=mode, label_version=version))
            state = t5_data.preflight(root, historical_replay=True)
            self.assertEqual(state["evidence_mode"], mode)
            def load():
                return t5_data.iter_t5(root, historical_replay=True, delivery_id=state["delivery_id"])
            args = dict(upstream=state["upstream"], delivery_id=state["delivery_id"], cutoff=state["cutoff"],
                        min_train_dates=2, fold_dates=2)
            fitted = t5.fit(load, Path(temp) / "training", Path(temp) / "results",
                            historical_replay=True, **args)
            self.assertGreater(fitted["fitted_folds"], 0)
            self.assertGreater(fitted["paired_review"]["paired_rows"], 0)
            with self.assertRaisesRegex(ValueError, "registered identity"):
                t5.fit(load, Path(temp) / "training", Path(temp) / "results", **args)

    def test_tax_fees_matched_and_input_state_unchanged(self):
        ledger, args = example()
        pair = t5_replay.review_pair(ledger, **args)
        sell, hold = (pair["paths"][a] for a in ("sell", "hold"))
        self.assertEqual(Decimal(sell["nav_after_tax_usd"]), Decimal("2079.12"))
        self.assertEqual(Decimal(hold["nav_after_tax_usd"]), Decimal("2159.04"))
        self.assertEqual(Decimal(hold["nav_after_tax_usd"]) - Decimal(sell["nav_after_tax_usd"]), Decimal("79.92"))
        self.assertEqual(ledger.book.positions["A"], 10)
        self.assertEqual(len(ledger.book.events), 2)
        self.assertEqual(pair, t5_replay.review_pair(ledger, **args))
        self.assertEqual(pair["state"]["quantity"], "10")

    def test_split_and_dividend_follow_the_holding(self):
        ledger, args = example()
        at = "2024-01-09T14:30:00+00:00"
        args["events"] = [
            dict(at=at, available_at=at, evidence="split", event=dict(type="split", id="split", asset="A", ratio="2")),
            dict(at=at, available_at=at, evidence="div", event=dict(type="dividend_right", id="div", asset="A",
                 per_share="1", category="us_ordinary_treaty", withholding_rate="0.10")),
        ]
        args["next_quote"].update(volume=20, price="60")
        pair = t5_replay.review_pair(ledger, **args)
        self.assertEqual(Decimal(pair["paths"]["hold"]["executed_quantity"]), 20)
        self.assertEqual(Decimal(pair["paths"]["hold"]["nav_after_tax_usd"]), Decimal("2177.04"))
        self.assertEqual(Decimal(pair["paths"]["sell"]["nav_after_tax_usd"]), Decimal("2079.12"))

    def test_reject_future_capacity_and_opening_publication(self):
        ledger, args = example()
        args["next_quote"]["capacity_through"] = "2024-01-09T15:31:00+00:00"
        with self.assertRaisesRegex(ValueError, "capacity"):
            t5_replay.review_pair(ledger, **args)
        ledger = t5_replay.OpeningLedger("account", 100, "source")
        with self.assertRaisesRegex(ValueError, "point-in-time"):
            ledger.advance([dict(id="split", type="split", at=OPENED, known_at=END)], as_of=START)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            ledger.advance([], as_of=END)

    def test_failed_exit_retains_holding_without_fabricated_wealth(self):
        ledger, args = example()
        args["next_quote"]["volume"] = 3
        pair = t5_replay.review_pair(ledger, **args)
        self.assertEqual(pair["label_missing_reason"], "deferred_exit_not_fully_executable")
        self.assertIsNone(pair["paths"])
        self.assertEqual(Decimal(pair["state"]["cost_basis_usd"]), 1000)

    def test_late_opening_event_invalidates_rather_than_rewriting_confirmed_state(self):
        ledger, args = example()
        late = dict(id="retroactive-split", type="split", asset="A", ratio=2, at=OPENED, known_at=END)
        with self.assertRaisesRegex(ValueError, "point-in-time"):
            ledger.advance([late], as_of=END)
        with self.assertRaisesRegex(ValueError, "confirmed"):
            ledger.state("A", args["fixed_exit"], labels.timestamp(START))

    def test_missing_baseline_preserves_tax_paid_outcome_and_rejects_ambiguous_metadata(self):
        ledger, args = example()
        known = t5_replay.review_pair(ledger, **args)
        args["fixed_exit"] = {"at": None, "baseline_missing_reason": "no_committed_exit_in_T3"}
        unavailable = t5_replay.review_pair(ledger, **args)
        self.assertIsNone(t5_data.fixed_exit_clock(unavailable["state"]))
        for action in ("sell", "hold"):
            self.assertEqual(unavailable["paths"][action]["nav_after_tax_usd"],
                             known["paths"][action]["nav_after_tax_usd"])
        for inconsistent in ({"at": END, "baseline_missing_reason": "missing"},
                             {"at": None, "baseline_missing_reason": False}, {"at": False}, {}):
            with self.subTest(inconsistent=inconsistent), self.assertRaises(ValueError):
                t5_replay.review_pair(ledger, **{**args, "fixed_exit": inconsistent})

    def test_late_confirmation_cannot_consume_quote_payload(self):
        ledger, args = example()
        args["next_quote"].update(available_at="2026-01-01T00:00:00Z", price=object())
        pair = t5_replay.review_pair(ledger, **args)
        self.assertEqual(pair["label_missing_reason"], "label_immature_at_cutoff")
        self.assertIsNone(pair["paths"])

    def test_projection_reader_accepts_reconstructed_pair(self):
        ledger, args = example()
        pair = t5_replay.review_pair(ledger, **args)
        raw = dict(pair, session=START[:10], asset="A", market="SPY", sector="IT",
                   decision_at=START, missing_reason="no-upstream-delivery")
        part = dict(first="2024-01-01", last=END[:10], last_knowledge_date=END[:10])
        sessions = {day: tuple(labels.timestamp(day + t) for t in ("T14:30:00+00:00", "T21:00:00+00:00"))
                    for day in (START[:10], END[:10])}
        row = t5_data._project(raw, part, dict(sources=args["sources"], upstream={}),
                               sessions, {START[:10]: END[:10]}, "frozen-fixture")
        self.assertIsNone(row["features"])
        self.assertAlmostEqual(row["y"], 79.92)

