"""Synthetic-only T6 releases and continuous T7/M4/T8 paths, including a real T7 fixture publication."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tickmark import (account, data, m4_intraday, pipeline, registry, replay, storage, t4_backtest,
                      t4_routing as t4, t6_backtest as t6, t7_position, t7_review, t8_portfolio as t8)
from tickmark.layout import Layout

CAP = data.HARD_STOP
BASE = datetime(2025, 2, 3, 14, 30, tzinfo=timezone.utc)


def stamp(d, minute=0):
    weeks, day = divmod(d, 5)
    return (BASE + timedelta(days=7*weeks+day, minutes=minute)).isoformat()


def key(d):
    return "A", stamp(d)[:10]


def daily(d, op=9.5, close=10, ratio=1, **extra):
    return dict(open=op, close=close, currency="USD", price_basis="as_traded", split_ratio=ratio,
                published_at=stamp(d, 390), **extra)


def auth(d, **changes):
    return dict(dict(rule_id="approved-a", trigger="open", available_at=stamp(d, 395),
                     limit_price="4", quantity="all"), **changes)


def forecast(d, **changes):
    return dict(dict(kind="oof", method="D", model_id="D-model", source_id="synthetic-fold",
                     asset="A", decision_at=stamp(d, 395), available_at=stamp(d, 395), fold_id="fold-a",
                     trained_through=stamp(-5)[:10], q05=-.08), **changes)


class Fixture:
    def __init__(self, opens=(10, 9.5), *, closes=None, volumes=None, delays=None, splits=None, reviews=None):
        n = len(opens)
        days = range(-120, n+1)
        self.calendar = {key(d)[1]: (stamp(d), stamp(d, 390), stamp(d, 395)) for d in days}
        self.prices = {key(d): [daily(d)] for d in days if d <= 0}
        self.rows, self.tape = [], []
        schema = dict(stock_fund_bits=[f"F{i:02d}" for i in range(27)],
                      stock_theme_bits=t4_backtest.describe()["themes"])

        def quote(d, kind, price, ratio=1, delay=0):
            minute = 390 if kind == "close" else 0
            self.tape.append(dict(asset="A", kind=kind, at=stamp(d, minute), known_at=stamp(d, minute+delay),
                                  currency="USD", price_basis="as_traded", price=price, volume=10000000,
                                  split_ratio=ratio, ex_at=stamp(d) if ratio != 1 else None,
                                  dividend_per_share=0, pay_at=None, settle_at=stamp(d+1)))

        quote(0, "close", 10)
        for d, op in enumerate(opens, 1):
            close, ratio = (closes or {}).get(d, 10), (splits or {}).get(d, 1)
            quote(d, "open", op, ratio, (delays or {}).get(d, 0))
            quote(d, "close", close)
            self.prices[key(d)] = [daily(d, op, close, ratio)]
            row = dict(asset="A", sample_id=f"A{d}", decision_at=stamp(d-1, 395), available_at=stamp(d),
                       end_at=stamp(n, 390), benchmark="SPY", sector="XLK", market="US", rank=1,
                       trade_eligible=True, baseline=None)
            if reviews and d in reviews:
                row["review"] = reviews[d]
            minute = {str(i): dict(price=op, volume=(volumes or {}).get(d, 1000000),
                                   fill_report_at=stamp(d, i+2)) for i in range(43)}
            day = dict(asset="A", currency="USD", price_basis="as_traded", open_at=stamp(d),
                       close_at=stamp(d, 390), settle_at=stamp(d+1), bars=minute)
            member = dict(asset="A", day=key(d)[1], rank=1, member_mask=1, theme_mask=1,
                          available_at=stamp(d-1, 390), industry_or_etf="XLK")
            self.rows.append(t4_backtest.bind(row, day, member=member, schema=schema, forecasts=[], source_id="s"))

    def history(self):
        return t6.History(self.calendar, self.prices, source_id="daily-release")

    def bound(self, *, pooled=False, **changes):
        h = self.history()
        return [h.bind(row, authorization=auth(i, **changes), pooled=forecast(i) if pooled else None)
                for i, row in enumerate(self.rows)]

    def run(self, mode=t6.Q05, *, rows=None, scenario="normal", rules=None, weights=None):
        rows = rows or self.bound()
        opts = m4_intraday.policy(t4.IMMEDIATE, t7_review.OFF, {"rebalance": False, **(rules or {})},
                                  CAP, protection=mode)
        targets = [dict(t7_position.make_target("acct", r["decision_at"], {"A": 1},
                                                equity_budget=weights[i] if weights else .5),
                        variant="fixed_equal") for i, r in enumerate(rows)]
        return replay.replay_scores([dict(r, fold=1) for r in rows], {r["sample_id"]: r for r in rows},
                                    self.tape, initial_cash=200, scenario=scenario, account_id="acct",
                                    position_targets=targets, target_variant="fixed_equal", execution=opts)


def fills(out, side="sell"):
    return [e for e in out["trace"] if e["fill_id"] and e["side"] == side]


def events(out, status):
    return [e for e in out["trace"] if e["status"] == status]


class ReleaseTests(unittest.TestCase):
    def test_registry_history_and_late_revision_invariance(self):
        self.assertEqual(registry.component("T6")["backtest_preset"], t6.describe())
        f = Fixture()
        before = f.bound()[0]
        r = before["t6"]
        self.assertEqual((r["pairs"], r["stop"], r["rms"], r["returns"]), (120, "9.5", 0, 20))
        # Unavailable payloads must not even be parsed.
        f.prices[key(-1)].append(dict(published_at=stamp(0, 396), close="late"))
        f.prices[key(1)] = [dict(published_at=stamp(1, 390), open="future")]
        after = f.history().bind(f.rows[0], authorization=auth(0))
        self.assertEqual(before, after)
        self.assertNotIn("t6", f.rows[0])
        self.assertNotIn("next_gap", r)

    def test_no_stale_reference_and_pair_coverage(self):
        f = Fixture()
        f.prices.pop(key(0))
        self.assertEqual(f.bound()[0]["t6"]["missing"], "missing_adjacent_close")
        f = Fixture()
        for d in range(-4, 1):
            f.prices[key(d)][0]["open"] = None
        self.assertEqual(f.bound()[0]["t6"]["missing"], "no_verified_pair_in_last_five_sessions")
        f = Fixture()
        for d in range(-120, -60):
            f.prices.pop(key(d))
        self.assertEqual(f.bound()[0]["t6"]["pairs"], 60)
        f.prices.pop(key(-60))
        self.assertEqual(f.bound()[0]["t6"]["missing"], "insufficient_verified_pairs")

    def test_adjacent_unit_conversion_short_session_and_decision_boundary(self):
        f = Fixture()
        # Reconstruct the same gap after a two-for-one split at a historical open.
        for d in range(-120, -10):
            f.prices[key(d)][0].update(open=19, close=20)
        f.prices[key(-10)][0]["split_ratio"] = 2
        f.calendar[key(0)[1]] = stamp(0), stamp(0, 210), stamp(0, 215)
        f.prices[key(0)][0]["published_at"] = stamp(0, 215)
        row = dict(f.rows[0], decision_at=stamp(0, 215))
        r = f.history().bind(row, authorization=auth(0, available_at=row["decision_at"]))["t6"]
        self.assertEqual((r["stop"], r["rms"]), ("9.5", 0))
        with self.assertRaises(ValueError):
            f.history().bind(dict(row, end_at=CAP + "T00:00:00Z"), authorization=None)

    def test_reject_bad_clock_units_authorization_and_forecast(self):
        f = Fixture()
        h = f.history()
        row = f.rows[0]
        for a in (auth(0, available_at=stamp(1)), auth(0, trigger="intraday"),
                  auth(0, quantity=0), auth(0, loss_floor=10)):
            with self.assertRaises(ValueError):
                h.bind(row, authorization=a)
        for item in (forecast(0, kind="in_sample"), forecast(0, trained_through=key(0)[1]),
                     forecast(0, asset="B"), forecast(0, next_gap=-.4), forecast(0, available_at=stamp(1))):
            with self.assertRaises(ValueError):
                h.bind(row, authorization=auth(0), pooled=item)
        with self.assertRaises(ValueError):
            t6.History(f.calendar, f.prices, source_id="x", cutoff=key(1)[1])
        with self.assertRaises(ValueError):
            h.bind(dict(row, decision_at=stamp(0, 394)), authorization=auth(0))
        f.prices[key(0)][0]["price_basis"] = "adjusted"
        with self.assertRaises(ValueError):
            h.bind(row, authorization=auth(0))

    def test_integrity_no_manual_event_injection_or_cross_session(self):
        f = Fixture()
        rows = f.bound()
        rows[1]["t6"]["stop"] = "9.99"
        with self.assertRaisesRegex(ValueError, "Changed T6"):
            f.run(rows=rows)
        rows = f.bound()
        rows[1]["execution_day"]["risk_events"] = [dict(rule_id="fake")]
        with self.assertRaisesRegex(ValueError, "manual"):
            f.run(rows=rows)
        f = Fixture()
        rows = f.bound()
        rows[1]["t6"] = rows[0]["t6"]
        with self.assertRaisesRegex(ValueError, "instrument"):
            f.run(rows=rows)
        rows = f.bound()
        f.tape[2]["price"] = 11
        with self.assertRaisesRegex(ValueError, "adjacent close"):
            f.run(rows=rows)

class AccountTests(unittest.TestCase):
    def test_off_equality_price_gap_and_confirmation_delay(self):
        f = Fixture()
        out = f.run()
        self.assertFalse(fills(f.run(t6.OFF)))
        sell, = fills(out)
        self.assertEqual((sell["at"], sell["method"], sell["filled_quantity"]), (stamp(2, 1), "t6_emergency", 10))
        self.assertEqual(out["metrics"]["t6_protection"]["under_observation"], 1)
        late = Fixture((10, 8), delays={2: 3})
        result = late.run(scenario="high")
        trigger, = events(result, "t6_open_trigger")
        sell, = fills(result)
        self.assertEqual((trigger["at"], sell["at"]), (stamp(2, 3), stamp(2, 5)))
        self.assertLess(sell["execution_price"], 8)
        self.assertEqual(sell["event_id"], trigger["event_id"])
        self.assertEqual(out["plans"], late.run()["plans"])

    def test_open_only_no_high_open_pause_or_intraday_breach(self):
        f = Fixture((10, 9.501))
        f.rows[1]["execution_day"]["bars"]["2"]["price"] = 3
        out = f.run()
        self.assertFalse(events(out, "t6_open_trigger"))
        self.assertEqual(out["metrics"]["t6_protection"]["counts"]["expired_untriggered"], 1)
        first = Fixture((12, 10))
        normal = first.run()
        self.assertEqual(normal["trace"], first.run(t6.OFF)["trace"])
        self.assertEqual([e["at"] for e in fills(normal, "buy")], [stamp(2, 30)])

    def test_t7_loss_floor_and_explicit_pooled_comparator(self):
        f = Fixture((10, 9.6))
        self.assertFalse(fills(f.run()))
        rows = f.bound(loss_floor="9.7", quantity="3")
        for mode in (t6.OFF, t6.Q05):
            sell, = fills(f.run(mode, rows=rows))
            self.assertEqual(sell["filled_quantity"], 3)
        g = Fixture()
        self.assertFalse(fills(g.run(t6.POOLED, rows=g.bound(pooled=True))))
        with self.assertRaisesRegex(ValueError, "OOF"):
            g.run(t6.POOLED)

    def test_split_and_terminal_capacity_are_not_assumed_fills(self):
        f = Fixture((10, 4.75), splits={2: 2}, closes={2: 5})
        out = f.run(rows=f.bound(quantity="4"))
        sell, = fills(out)
        self.assertEqual(sell["filled_quantity"], 8)
        self.assertEqual(events(out, "t6_open_trigger")[0]["stop_price"], "4.75")
        missing = Fixture()
        missing.tape[3].pop("split_ratio")
        out = missing.run()
        self.assertFalse(fills(out))
        self.assertIn("missing_t6_open", out["metrics"]["evaluation_issues"])
        stuck = Fixture((10, 3))
        out = stuck.run()
        self.assertFalse(fills(out))
        self.assertEqual(out["metrics"]["t6_protection"]["pending_exits"], 1)

    def test_partial_exit_keeps_original_target_across_another_bad_open(self):
        f = Fixture((10, 9, 8), volumes={2: 100})
        out = f.run()
        sells = fills(out)
        self.assertEqual([e["filled_quantity"] for e in sells], [1]*5+[5])
        self.assertEqual(len({e["event_id"] for e in sells}), 1)
        self.assertEqual(len(events(out, "t6_open_trigger")), 1)
        self.assertEqual(out["metrics"]["t6_protection"]["pending_exits"], 0)
        self.assertEqual(out["metrics"]["t6_protection"]["counts"]["carried_exits"], 1)

    def test_recovery_requires_later_review_and_fresh_entry(self):
        def entry(d):
            return dict(available_at=stamp(d, 394),
                        reentry=dict(available_at=stamp(d, 393), evidence_id=f"new-{d}"))
        f = Fixture((10, 9, 10, 10), reviews={3: entry(2), 4: entry(3)})
        out = f.run()
        recovery, = events(out, "t6_eligibility_restored")
        self.assertEqual(recovery["at"], stamp(2, 395))
        self.assertEqual([x["at"] for x in fills(out, "buy")], [stamp(1, 30), stamp(4, 30)])
        self.assertEqual(out["plans"][2]["legs"]["A"]["review"]["source"], "await_independent_review")
        f.rows[3]["review"] = entry(2)
        self.assertEqual(len(fills(f.run(), "buy")), 1)

    def test_partial_reduction_requires_post_recovery_evidence_to_add(self):
        for at, evidence, allowed in ((2, None, False), (3, 2, False), (3, 3, True)):
            info = dict(available_at=stamp(at, 394), entry_evidence_id="additional")
            if evidence is not None:
                info["entry_evidence_at"] = stamp(evidence, 393)
            f = Fixture((10, 9, 10, 10), reviews={4: info})
            out = f.run(rows=f.bound(quantity=4), rules=dict(allow_add=True))
            self.assertEqual(len(fills(out, "buy")), 2 if allowed else 1)
            self.assertEqual(out["plans"][-1]["legs"]["A"]["review"]["source"],
                             "new_funds" if allowed else "add_not_reviewed_after_recovery")

    def test_unapproved_holding_stays_on_ordinary_path(self):
        f = Fixture()
        rows = [f.history().bind(row, authorization=None) for row in f.rows]
        result = f.run(rows=rows)
        self.assertEqual(result["metrics"]["t6_protection"]["counts"]["no_authorization"], 1)
        self.assertFalse(fills(result))
        self.assertEqual(result["trace"], f.run(t6.OFF, rows=rows)["trace"])

    def test_sales_before_delayed_confirmation_reduce_authorized_exposure(self):
        f = Fixture((10, 9), delays={2: 32}, volumes={2: 100})
        # A routine sell fills twice before the opening announcement. The second report is due at +33.
        for minute in range(30, 36):
            f.rows[1]["execution_day"]["bars"][str(minute)]["price"] = 10
        for amount in (2, 4):
            out = f.run(rows=f.bound(quantity=amount), rules={"rebalance": True}, weights=[.5, 0])
            sales = fills(out)
            self.assertEqual(sum(e["filled_quantity"] for e in sales), amount)
            self.assertEqual([e["at"] for e in sales[:2]], [stamp(2, 30), stamp(2, 31)])
            self.assertTrue(all(e["at"] >= stamp(2, 33) for e in sales[2:]))
            self.assertEqual(out["metrics"]["t6_protection"]["under_observation"], 1)

    def test_gap_in_monitoring_requires_a_fresh_confirmed_session(self):
        f = Fixture((10, 9, 10, 10, 10))
        rows = f.bound()
        rows[2] = f.history().bind(f.rows[2], authorization=None)
        out = f.run(rows=rows)
        self.assertEqual(out["metrics"]["t6_protection"]["counts"]["unverified_recovery"], 1)
        restore, = events(out, "t6_eligibility_restored")
        self.assertEqual(restore["at"], stamp(4, 395))

    def test_unknown_open_and_last_minute_gap_do_not_create_early_fills(self):
        unknown = Fixture((10, 9), delays={2: 390})
        result = unknown.run()
        self.assertIn("missing_t6_open", result["metrics"]["evaluation_issues"])
        self.assertFalse(fills(result))
        late = Fixture((10, 9), delays={2: 389})
        result = late.run()
        self.assertEqual(result["metrics"]["t6_protection"]["pending_exits"], 1)
        self.assertEqual(len(events(result, "protective_exit_pending")), 1)
        self.assertFalse(fills(result))

    def test_observation_resets_on_repeat_without_duplicate_sale(self):
        f = Fixture((10, 9, 8, 10), closes={2: 9})
        out = f.run()
        self.assertEqual(len(fills(out)), 1)
        first, second = events(out, "t6_open_trigger")
        self.assertTrue(second["repeated"])
        self.assertNotEqual(first["event_id"], second["event_id"])
        self.assertEqual(len(events(out, "t6_no_additional_quantity")), 1)
        self.assertFalse(events(out, "t6_eligibility_restored"))
        self.assertEqual(len(fills(out, "buy")), 1)
        self.assertTrue(events(f.run(t6.EARLY), "t6_eligibility_restored"))

    def test_no_history_no_auto_release_and_cancel_conflicting_buy(self):
        f = Fixture((10, 9, 10))
        for d in range(-18, -10):
            f.prices.pop(key(d))
        out = f.run()
        self.assertEqual(out["metrics"]["t6_protection"]["counts"]["unverified_recovery"], 1)
        self.assertFalse(events(out, "t6_eligibility_restored"))
        g = Fixture((10, 9), volumes={1: 100}, reviews={2: dict(available_at=stamp(1, 395),
                                                                entry_evidence_id="additional")})
        result = g.run(rules=dict(allow_add=True))
        self.assertEqual(len(events(result, "t6_preempted")), 1)
        self.assertEqual([e["filled_quantity"] for e in fills(result)], [5])
        self.assertEqual(sum(x["filled_quantity"] for x in fills(result, "buy")), 5)

class PortfolioTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.project = Layout(*(Path(tmp)/s for s in ("src", "data", "training", "results", "analysis", "sealed")))
        self.root = self.project.path("training", "engineering", "fixtures", "t6")
        self.enterContext(patch.object(pipeline, "LAYOUT", self.project))

    def publish(self):
        fixture = Fixture((10, 9.5, 10, 10), closes={2: 9.5},
                          reviews={4: dict(available_at=stamp(3, 395),
                                           reentry=dict(available_at=stamp(3, 394), evidence_id="new"))})
        rows = fixture.bound(pooled=True)
        for row in rows:
            t4_backtest.verify(row, CAP)
        start = rows[0]["decision_at"][:10]
        last = rows[-1]["decision_at"][:10]
        part = Path("training-input", t7_position.ROLE, f"{start}_{last}_{last}.jsonl")
        path = self.root / part
        path.parent.mkdir(parents=True)
        storage.write_lines(path, [dict(account_id="acct", as_of=r["decision_at"], available_at=r["decision_at"],
                                        scores={"A": 1}, sectors={"A": "XLK"}, equity_budget=.5) for r in rows])
        storage.write(self.root / t7_position.MANIFEST, dict(schema=t7_position.SCHEMA, kind="synthetic",
                      fixed_equity_budget=.5, exclusive_cutoff=CAP, sources={k:"frozen" for k in t7_position.SOURCES},
                      partitions=[dict(path=part.as_posix(), first=start, last=last,
                                       last_knowledge_date=last, sha256=storage.file_hash(path))]))
        publication = t7_position._publish(self.project, "engineering",
                                          *t7_position._delivery(self.root, CAP, "synthetic"))
        admission = dict(scope="engineering", kind="synthetic", cutoff=CAP, delivery_id="fixture-a")
        bundle, _ = pipeline._bundle("engineering", rows, fixture.tape, admission=admission)
        components = {k:"frozen" for k in t8.COMPONENTS}
        components.update(T4=t4.IMMEDIATE, T5=t7_review.OFF, T7="fixed_equal")
        branch = dict(role="complete", name="full", replaced=None, run_id=publication["run_id"],
                      variant="fixed_equal", components=components)
        template = dict(schema=t8.SCHEMA, scope="engineering", kind="synthetic", study_id="fixture",
                        exclusive_cutoff=CAP, first_decision=rows[0]["decision_at"], end_at=rows[0]["end_at"],
                        account_id="acct", execution_inputs=bundle, scenario="normal", account_rules=dict(rebalance=False),
                        initial_cash_usd=pipeline.CONFIG["initial_cash_usd"], branches=[branch])
        return t6.registrations(template, include_pooled=True)

    def test_only_t6_changes_and_shared_accounts_are_reused(self):
        specs = self.publish()

        def run(spec):
            storage.write(self.root / t8.MANIFEST, spec)
            with patch.object(t8, "_engineering_registration", return_value=self.root):
                result, code = t8.command("acceptance")
            self.assertEqual(code, 0, result.get("missing"))
            self.assertEqual(result["fit_count"], 0)
            return result, storage.read(result["report_path"])

        first, report = run(specs[0])
        self.assertEqual(first["replay_count"], 2)
        pair, = report["comparisons"].values()
        self.assertEqual(pair["component_use"]["count"], 1)
        self.assertEqual(pair["component_use"]["evidence"], "observed")
        self.assertGreater(pair["decisions"]["changed_fills"], 0)
        self.assertEqual(report["tested_component_replacements"], ["T6"])
        self.assertNotEqual(report["branches"][t6.OFF]["replay_id"], report["branches"][t6.Q05]["replay_id"])
        self.assertEqual(report["branches"][t6.Q05]["components"]["T6"]["field"], "identity.execution.protection")
        self.assertEqual(report["branches"][t6.Q05]["metrics"]["evaluation_status"], "evaluable")
        again, same = run(specs[0])
        self.assertEqual(same, report)
        self.assertEqual((again["evaluation_count"], again["replay_count"], again["incremental_bytes"]), (0, 0, 0))
        for spec in specs[1:]:
            other, comparison = run(spec)
            self.assertEqual(other["replay_count"], 1)
            item, = comparison["comparisons"].values()
            if item["complete"] == t6.POOLED:
                self.assertEqual(item["component_use"]["evidence"], "no_open_trigger")
            self.assertEqual(comparison["branches"][t6.Q05]["replay_id"], report["branches"][t6.Q05]["replay_id"])
        self.assertFalse(self.project.formal.exists())

    def test_wrong_t7_source_and_mixed_execution_are_rejected(self):
        spec = self.publish()[0]
        with self.assertRaisesRegex(ValueError, "budget source"):
            t8._settings(self.project, {k:v for k,v in spec.items() if k != "t6_budget_source"}, "engineering")
        changed = deepcopy(spec)
        changed["branches"][0]["run_id"] = "0"*64
        with self.assertRaisesRegex(ValueError, "same frozen T7"):
            t8._settings(self.project, changed, "engineering")
        changed = dict(spec, t6_budget_source="another")
        with self.assertRaisesRegex(ValueError, "family membership"):
            t8._settings(self.project, changed, "engineering")
        releases = t8._settings(self.project, spec, "engineering")
        branch = changed["branches"][0]
        with self.assertRaisesRegex(ValueError, "versions differ"):
            t8._registered_sources(self.project, "engineering", changed, branch, releases[branch["run_id"]])
        with self.assertRaises(ValueError):
            t8._settings(self.project, dict(spec, execution_model=account.PRICE_ONLY), "engineering")
