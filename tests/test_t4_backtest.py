"""Synthetic account cases. No developer data, fitted weights or exposed outcomes."""
from datetime import datetime, timedelta, timezone
import copy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from tickmark import (account, evaluation, m4_intraday, pipeline, replay, storage, t4_routing as t4, t7_review,
                      t4_backtest, t7_plan, t7_position, t8_portfolio as t8)
from tickmark.layout import Layout

DAY = datetime(2025, 2, 5, 14, 30, tzinfo=timezone.utc)
CAP = "2026-01-01"


def stamp(minutes, offset=0):
    return (DAY + timedelta(days=offset, minutes=minutes)).isoformat()


def candidate(quantity="10", group="hold_F", side="buy", strength=2.):
    return dict(group=group, side=side, quantity=quantity, method="test.linear",
                through="2025-01-31", trained_through="2025-01-29", days=61, orders=201,
                savings_bps=[strength]*4, fill_deltas=[-.005]*4,
                scores={str(k): dict(last_bar=k-2, available_at=stamp(k), advantage_bps=k-31)
                        for k in range(29, 32)})


def session(asset="A", day=0):
    return dict(asset=asset, currency="USD", price_basis="as_traded", open_at=stamp(0, day),
                close_at=stamp(390, day), membership_at=stamp(27, day), settle_at=stamp(0, day+1),
                groups=["hold_F", "test_theme", "XLK"], candidates=[candidate()],
                bars={str(i): dict(price=9 if i == 32 and not day else 10, volume=1000000,
                                   fill_report_at=stamp(i+2, day))
                      for i in range(390)})


def example(days, mode=t4.GROUPED, *, reviews=None, options=None, scenario="normal", weights=None):
    decisions, targets, meta, quotes = [], [], {}, []
    for day, info in enumerate(days):
        key = "A" + str(day)
        at = stamp(395, day-1)
        r = dict(sample_id=key, decision_at=at, available_at=stamp(0, day), fold=1,
                 end_at=stamp(390, len(days)-1), asset="A")
        decisions.append(r)
        meta[key] = dict(trade_eligible=True, sector="X", execution_day=info,
                         review=(reviews or {}).get(day, {}))
        target = t7_position.make_target("fixture", at, {"A": 1}, equity_budget=(weights or [.5]*len(days))[day])
        targets.append(dict(target, variant="fixed_equal"))
        for when, kind in [(stamp(390,day-1),"close"),(stamp(0,day),"open")]:
            quotes.append(dict(asset="A", kind=kind, at=when, known_at=when, price=10, volume=1000,
                               currency="USD", price_basis="as_traded"))
    quotes.append(dict(quotes[0], at=stamp(390,day), known_at=stamp(390,day)))
    return replay.replay_scores(decisions, meta, quotes, initial_cash=200, scenario=scenario,
        account_id="fixture", position_targets=targets, target_variant="fixed_equal",
        execution=m4_intraday.policy(mode, t7_review.VALUE, options or {}, CAP))


def trades(result):
    return [row for row in result["trace"] if row.get("order_id")]


class RoutingTests(unittest.TestCase):
    def test_layers_and_size_side_gates(self):
        row = dict(industry_or_etf="XLK", member_mask=3, theme_mask=1, asset="X")
        groups = t4.memberships(row, ["F","G"], ["abc"], ["XLK","XX"])
        self.assertEqual(groups, ("hold_F","hold_G","abc","XLK"))
        self.assertEqual(t4.memberships(dict(row, industry_or_etf="XX"), ["F","G"], ["abc"], ["XLK","XX"]),
                         ("hold_F","hold_G","XX"))
        fund = dict(row, industry_or_etf="etf_F", asset="F", member_mask=0, theme_mask=0)
        self.assertEqual(t4.memberships(fund, ["F"], [], []), ("etf_F",))
        def pick(rows):
            return t4.select(groups, "sell", "10", "2025-02-05", rows)
        win = candidate(group="hold_G", side="sell")
        self.assertIs(pick([candidate(), candidate("1000"), candidate(group="abc", side="sell", strength=8.), win]), win)
        self.assertIsNone(pick([candidate(), candidate(side="sell", strength=.99)]))
        self.assertIsNone(pick([dict(win, fill_deltas=[0.,0.,-.006,0.])]))
        with self.assertRaises(ValueError):
            pick([dict(win, through="2025-02-05")])
        with self.assertRaises(ValueError):
            pick([win, win])

    def test_release_clock_short_session_and_future_bar(self):
        day = session()
        def when(mode, minute=0, stress=False):
            return t4.timing(mode, DAY, DAY+210*t4.MINUTE, DAY+minute*t4.MINUTE,
                             DAY, "buy", 10, day, stress=stress)
        self.assertEqual(when(t4.GROUPED)["start"].isoformat(), stamp(32))
        self.assertEqual(when(t4.IMMEDIATE,stress=True)["start"].isoformat(), stamp(31))
        self.assertEqual(when(t4.WAIT,201)["start"].isoformat(), stamp(204))
        self.assertIsNone(when(t4.IMMEDIATE,204))
        day["candidates"][0]["scores"]["29"]["last_bar"] = 28
        with self.assertRaises(ValueError):
            when(t4.GROUPED)
        self.assertEqual(when(t4.GROUPED,31)["start"].isoformat(), stamp(32))

    def test_replay_control_and_minute_prefix(self):
        day = session()
        selected = example([day])
        immediate = example([day], t4.IMMEDIATE)
        self.assertEqual(trades(selected)[0]["at"], stamp(32))
        self.assertEqual(trades(immediate)[0]["at"], stamp(30))
        self.assertGreater(selected["metrics"]["nav_after_tax"], immediate["metrics"]["nav_after_tax"])
        self.assertEqual(selected["plans"], immediate["plans"])
        self.assertEqual(trades(example([day], scenario="high"))[0]["at"], stamp(33))
        day["bars"]["33"]["price"] = 500
        self.assertEqual(example([day])["journal"], selected["journal"])
        day["candidates"][0]["quantity"] = 1000
        self.assertEqual(trades(example([day]))[0]["timing_reason"], "no_supported_route")

    def test_window_limit_partial_and_no_next_open_retry(self):
        day = session()
        for bar in day["bars"].values():
            bar["volume"] = 100
        result = example([day])
        items = trades(result)
        self.assertEqual((len(items),len({r["order_id"] for r in items})), (5,1))
        self.assertEqual(float(items[-1]["remaining_quantity"]),5)
        self.assertEqual(result["metrics"]["batch_outcomes"], {"partial":1})
        del day["bars"]["34"]
        self.assertIn("missing_minute_proof", example([day])["metrics"]["evaluation_issues"])
        self.assertEqual(len(trades(example([day]))), 3)

    def test_batches_withdrawals_and_funds(self):
        units = [dict(quantity=4, release_at=stamp(29)),
                 dict(quantity=6, release_at=stamp(50), require_previous_fill=True)]
        review = {0: dict(available_at=stamp(390,-1), releases=units)}
        result = example([session()], reviews=review)
        self.assertEqual([v["at"] for v in trades(result)], [stamp(30),stamp(51)])
        self.assertEqual([v["filled_quantity"] for v in trades(result)], [4,6])
        units[1]["withdraw_at"] = stamp(50)
        result = example([session()], reviews=review)
        self.assertEqual(len(trades(result)), 1)
        self.assertEqual(result["trace"][-1]["status"], "release_withdrawn")
        units[1]["quantity"] = 7
        with self.assertRaises(ValueError):
            example([session()], reviews=review)
        self.assertEqual(len(trades(example([session()], options={"equity_limit":0}))),0)

    def test_inventory_advice_costs_shadow_and_emergency(self):
        book, inv = account.Account(200), t7_review.Inventory()
        for event in example([session()])["journal"]:
            book.apply(event)
            if event["type"] == "fill":
                inv.fill(book, event, t4.instant(event["at"]))
        snapshot = t7_review.holding_snapshot("fixture", "A", book, inv.cycles["A"])
        holding = dict(id="review-1", held=10, available_at=stamp(390), snapshot_id=snapshot,
                       values=[dict(remaining=q,net_value_usd=v) for q,v in [(0,0),(4,4),(10,3)]])
        review = dict(available_at=stamp(390), holding=holding)
        r = example([session(),session(day=1),session(day=2)], reviews={1:review,2:review},
                    options={"rebalance":False})
        self.assertEqual([v["filled_quantity"] for v in trades(r)], [10,6])
        self.assertEqual(r["plans"][2]["legs"]["A"]["review"]["source"],"previously_reviewed")
        advice = r["plans"][1]["legs"]["A"]["review"]["holding_review"]
        self.assertEqual(float(advice["suggested_cumulative_exit"]),.6)
        stop = dict(available_at=stamp(390),risk=dict(state="emergency",available_at=stamp(390)))
        result = example([session(),session(day=1),session(day=2)],reviews={1:stop})
        self.assertEqual([v["at"] for v in trades(result)],[stamp(32),stamp(0,1)])
        self.assertEqual(result["plans"][2]["legs"]["A"]["review"]["risk"], "observe")
        cost = dict(available_at=stamp(390,-1),side="buy",minimum=1,maximum=10,
                    fill_fraction=1,fill_probability=1,total_cost_bps=200)
        rejected = example([session()],reviews={0:dict(available_at=stamp(390,-1),reference_gain_usd=1,
                                                       costs={"buy":cost})})
        self.assertEqual(rejected["journal"], [])
        self.assertEqual(rejected["plans"][0]["legs"]["A"]["review"]["shadow"]["side"], "buy")


class T8Integration(unittest.TestCase):
    def test_single_t7_run_different_t4_bindings_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Layout(*(Path(tmp)/s for s in ("src","data","training","results","analysis","sealed")))
            with patch.object(pipeline, "LAYOUT",project):
                spec = storage.read(t8._engineering_registration(project)/t8.MANIFEST)
                root = project.path("results","engineering","execution_inputs",spec["execution_inputs"])
                rows = storage.read_lines(root/"roster.jsonl")
                for r in rows:
                    day = session(r["asset"])
                    day["candidates"] = [candidate(2000 if r["asset"] != "C" else 4000)]
                    r["execution_day"] = day
                bundle,_ = pipeline._bundle("engineering",rows,storage.read_lines(root/"tape.jsonl"),
                                            admission=storage.read(root/"manifest.json")["admission"])
                base = spec["branches"][0]
                full = copy.deepcopy(base)
                base["components"]["T4"] = t4.IMMEDIATE
                full["components"]["T4"] = t4.GROUPED
                full.update(name="grouped",role="complete")
                spec.update(branches=[base,full],execution_inputs=bundle,paired_component="T4",study_id="paired-t4")
                releases = t8._settings(project,spec,"engineering")
                result = t8._run(project,"engineering",spec,releases)
                self.assertEqual(result["replay_count"],2)
                output = storage.read(result["report_path"])
                pair = output["comparisons"]["grouped_vs_baseline"]
                self.assertIsNone(pair["first_plan_divergence"])
                self.assertEqual(pair["decisions"]["changed_starts"],3)
                self.assertGreater(pair["after_tax_delta"],0)
                self.assertEqual(output["branches"]["grouped"]["metrics"]["timing_methods"],{"test.linear":3})
                self.assertEqual(t8._run(project,"engineering",spec,releases)["incremental_bytes"],0)
                self.assertFalse(project.formal.exists())


class ComponentTests(unittest.TestCase):
    """One decision or a single event per case. No files or accounting runs."""

    def test_bound_stock_fund_and_individual_routes(self):
        schema = dict(stock_fund_bits=[f"F{i:02d}" for i in range(27)],
                      stock_theme_bits=t4_backtest.describe()["themes"])
        self.assertEqual(len(set(t4_backtest.catalog(schema))), 74)
        member = dict(asset="A", day="2025-02-05", available_at=stamp(25), member_mask=1,
                      industry_or_etf="XLK", theme_mask=1, rank=15)
        row = dict(asset="A", available_at=stamp(0), decision_at=stamp(-60))
        f = dict(candidate(group="hold_F00"), asset="A", day=member["day"], kind="oof",
                 source_id="v1", fold_id="fold-1", model_id="model-1")
        def bind(record, forecast):
            return t4_backtest.bind(row, session(), schema=schema, member=record, forecasts=[forecast], source_id="v1")
        bound = bind(member, f)
        t4_backtest.verify(bound, CAP)
        groups = bound["execution_day"]["groups"]
        self.assertEqual(groups, ["asset_A", "hold_F00", schema["stock_theme_bits"][0], "XLK"])
        individual = dict(f, group="asset_A")
        self.assertIs(t4.select(groups, "buy", 10, member["day"], [f, individual]), individual)
        for bad in (dict(f, kind="in_sample"), dict(f, source_id="other"), dict(f, group="etf_F00"),
                    dict(f, through=member["day"]), dict(f, day="2025-02-06"), dict(f, asset="B")):
            with self.assertRaises(ValueError):
                bind(member, bad)
        with self.assertRaises(ValueError):
            bind(dict(member, rank=151), f)
        with self.assertRaises(ValueError):
            bind(dict(member, available_at=stamp(30)), f)
        groups.append("hold_F03")
        with self.assertRaises(ValueError):
            t4_backtest.verify(bound, CAP)
        member.update(asset="F00", industry_or_etf="etf_F00", member_mask=0, theme_mask=0, segment="s1")
        row["asset"] = "F00"
        fund = t4_backtest.bind(row, session("F00"), schema=schema, member=member,
                                forecasts=[dict(f, group="etf_F00", asset="F00", segment="s1")], source_id="v1")
        self.assertEqual(fund["execution_day"]["groups"], ["etf_F00"])

    def test_decide_only_on_visible_prefix(self):
        day = session()
        day["candidates"][0]["scores"]["30"]["last_bar"] = 30
        plan = t4.schedule(t4.GROUPED, DAY, DAY+390*t4.MINUTE, DAY, DAY)
        self.assertIsNone(t4.consider(plan, DAY+29*t4.MINUTE, "buy", 10, day))
        self.assertEqual(plan["next_at"], DAY+30*t4.MINUTE)
        with self.assertRaises(ValueError):
            t4.consider(plan, plan["next_at"], "buy", 10, day)
        with self.assertRaises(ValueError):
            t4.session(stamp(0),stamp(390),"2025-02-05")
        with self.assertRaises(ValueError):
            m4_intraday.policy(t4.IMMEDIATE, t7_review.OFF, {}, "2027-01-01")

    def test_cost_probability_constraints(self):
        term = dict(side="buy", minimum=1, maximum=10, available_at=stamp(0), fill_probability=.8,
                    fill_fraction=.7, full=.5, partial=.3, zero=.2, total_cost_bps=20)
        self.assertEqual(t4.estimate(term,"buy",10,DAY), 20)
        self.assertIsNone(t4.estimate(term,"buy",11,DAY))
        for bad in (dict(term, zero=.5), dict(term, fill_fraction=.95), dict(term, available_at=stamp(1))):
            with self.assertRaises(ValueError):
                t4.estimate(bad,"buy",10,DAY)

    def test_t7_cost_replacement_and_shadow(self):
        inv = t7_review.Inventory()
        book = account.Account(1000)
        term = dict(side="buy", minimum=1, maximum=100, available_at=stamp(-1), fill_probability=.9,
                    fill_fraction=.8, total_cost_bps=60)
        info = dict(costs={"buy":term}, reference_gain_usd=3, included_cost_delta_usd=2, available_at=stamp(-1))
        review = t7_review.Review(inv, DAY, {}, t7_review.OFF, {"A":info})
        target = t7_position.make_target("acct", stamp(0), {"A":1})
        plan = t7_plan.make_plan(target, book, account_id="acct", decision_at=stamp(0), account_available_at=stamp(0),
                                 references={"A":dict(price=10, available_at=stamp(0))}, review=review)
        leg = plan["legs"]["A"]
        self.assertEqual(leg["side"],"hold")
        self.assertEqual(float(leg["review"]["estimated_gain_usd"]),-1.)
        self.assertEqual(leg["review"]["shadow"]["forecast"],term)
        self.assertEqual(book.available_cash,1000)
        self.assertFalse(book.orders)

    def test_v1_conflict_and_pending_sell(self):
        inv = t7_review.Inventory()
        inv.cycles["A"] = dict(first_fill=stamp(-40), acquired=account.number(100),deadline=stamp(90))
        book = account.Account(2000)
        for target in (100,70,50):
            name = str(target)
            book.order_for_target(name,"A",target,10)
            if target != 50:
                book.simulate_fill("fill-"+name,name,10,2000,2025,slippage_bps=0,fee_bps=0)
        snapshot = t7_review.holding_snapshot("fixture", "A", book, inv.cycles["A"])
        holding = dict(id="x",held=70,available_at=stamp(-1),snapshot_id=snapshot,
                       values=[dict(remaining=q,net_value_usd=v) for q,v in ((0,1),(50,3),(70,2))])
        info = dict(available_at=stamp(-1),holding=holding)
        review = t7_review.Review(inv, DAY, {"rebalance":False}, t7_review.VALUE, {"A":info})
        review.bind_account("fixture", book)
        goal, record = review.proposal("A", 0, account.number(70), account.number(50), account.ONE)
        self.assertEqual(goal,50)
        self.assertEqual(float(record["holding_review"]["actual_cumulative_exit"]),.3)
        opts = [dict(remaining=q, available_at=stamp(-1), after_tax_value_usd=v, risk_cost_usd=r)
                for q,v,r in ((0,1005,0),(50,1004,4),(70,1002,0))]
        self.assertEqual(review.compare(opts,70,50,0,False)[:2], (70,"retain_existing"))
        self.assertEqual(review.compare(opts,70,50,0,True)[:2], (0,"allocation"))
        no_candidate = t7_review.Review(inv,DAY,{},t7_review.OFF,{})
        self.assertEqual(no_candidate.proposal("A",0,70,70,1,nominated=False)[0],70)

    def test_emergency_deduplication_and_recovery(self):
        book = account.Account(2000)
        inv = t7_review.Inventory()
        book.order_for_target("entry","A",100,10)
        fill = dict(id="b",type="fill",order_id="entry",quantity=100,price=10,reference_price=10,fee=0,year=2025)
        book.apply(fill)
        inv.fill(book,fill,DAY-t4.MINUTE)
        binding = dict(rule_id="r",trigger="open",quantity="40",limit_price=7,available_at=stamp(-1))
        leg = dict(review=dict(protection=binding),precision="1")
        event = dict(asset="A", event_id="stop-1", rule_id="r", available_at=stamp(0))
        protect = t7_review.protective_leg(inv,book,"A",leg,event,DAY,account.ONE)
        self.assertEqual((protect["side"],protect["planned_quantity"],protect["limit_price"]),("sell","40","7"))
        with self.assertRaises(ValueError):
            t7_review.protective_leg(inv,book,"A",leg,event,DAY,account.ONE)
        book.order_for_target("exit","A",60,7)
        partial = dict(fill,id="sell-1",order_id="exit",quantity=15)
        book.apply(partial)
        inv.fill(book,partial,DAY)
        review = t7_review.Review(inv, DAY, {}, t7_review.OFF, {})
        goal, record = review.proposal("A",100,85,60,1)
        self.assertEqual((goal,record["risk"]), (60,"emergency"))
        self.assertEqual(book.feasible_order("A",goal,7), (None,0))
        last = dict(partial,id="sell-2",quantity=25)
        book.apply(last)
        inv.fill(book,last,DAY)
        self.assertEqual(inv.risk["A"],"observe")
        with self.assertRaises(ValueError):
            inv.state("A",dict(state="recover",available_at=stamp(0)),60,DAY)
        unlock = dict(state="recover",available_at=stamp(2),evidence_id="ok")
        self.assertEqual(inv.state("A",unlock,60,DAY+2*t4.MINUTE),"normal")

    def test_budget_split_preserves_cash_and_clocks(self):
        theme = t4_backtest.describe()["themes"][0]
        policy = t7_position._budget_policy(dict(dynamic_budget_policy=dict(
            rule=t7_position.DIRECTION_BUDGET, market_asset="SPY", market_threshold=.02,
            max_equity_weight=.8, directions=["XLK","XLC"], sector_scale=.5, themes=[theme])))
        sources = dict(T1="market-v1", T2="directions-v1")
        forecast = dict(decision_at=stamp(0),execution_start=stamp(1),end_at=stamp(60),own_return_5d=.015)
        industry = dict(decision_at=stamp(-1),age_sessions=0,ranks={"XLK":0,"XLC":0})
        tech = dict(forecast,hier_excess_xlk=dict(themes={theme:.25}))
        state = dict(as_of=stamp(0),sources=sources,T1=dict(forecasts={"SPY":forecast}),
                     T2=dict(industry=industry,technology=tech))
        row = dict(as_of=stamp(0), allocation_context=state, sectors={"A":"XLK","B":"XLC"},
                   technology_groups={"A":theme})
        def directions():
            return t7_position._directions(policy,row,sources,stamp(0))
        equity, proof, sectors, funds = directions()
        self.assertEqual(float(equity),.75)
        self.assertEqual(float(funds[theme]),.375)
        self.assertEqual(proof["parent_budgets"]["XLK"],.375)
        target = t7_position.make_target("acct",stamp(0),{"A":1,"B":None},sectors=sectors,
                                         direction_budgets=funds,equity_budget=equity)
        self.assertEqual(target["cash_weight"],.625)
        self.assertEqual(target["unavailable_assets"],["B"])
        industry["ranks"].pop("XLC")
        self.assertEqual(directions()[3],{})
        forecast["decision_at"] = stamp(1)
        with self.assertRaises(ValueError):
            directions()

    def test_registration_and_economic_identity(self):
        components = {"T4":t4.OPEN,"T5":t7_review.OFF}
        template = dict(schema=t8.SCHEMA, exclusive_cutoff=CAP, branches=[
            dict(role="complete",name="x",variant="fixed_equal",run_id="same",components=components)])
        specs = t4_backtest.registrations(template)
        self.assertEqual(len(specs),3)
        for spec in specs:
            left, right = spec["branches"]
            self.assertNotEqual(t8._key(spec,left),t8._key(spec,right))
        self.assertEqual(template["branches"][0]["components"]["T4"],t4.OPEN)
        key = (stamp(0),"A")
        def branch(oid):
            return dict(legs={key:("id",dict(side="sell", planned_quantity="2",limit_price="10"))},
                        events={key:[dict(at=stamp(30),side="sell",order_id=oid,batch=0,window_minute=0)]})
        self.assertEqual(evaluation.decision_differences(branch("x"),branch("y"))["changed_starts"],0)

    def test_prior_release_reserves_waiting_only(self):
        book = account.Account(1000)
        book.order_for_target("working", "A", 3, 10)
        leg = dict(side="buy", limit_price="10", review=dict(risk="normal"))
        intent = dict(asset="A", plan_id="prior", leg=leg, split_factor=account.ONE, closed=False,
                      batches=[dict(done=False, order_id="working", unit=dict(quantity=3)),
                               dict(done=False, unit=dict(quantity=5))])
        options = m4_intraday.policy(t4.GROUPED, t7_review.OFF, {}, CAP)
        w = m4_intraday.Windows(options, {}, book, {}, "normal", DAY+60*t4.MINUTE, None,None,None,None,{})
        kept = w.retain({"A":intent}, [], DAY)
        self.assertIs(kept["A"],intent)
        review = w.review([], DAY, kept)
        self.assertEqual(review.funds(book,account.number(1000),{}),920)
        self.assertEqual(book.available_cash,970)
        self.assertEqual(review.proposal("A",100,0,3,1)[0],3)
        self.assertEqual(review.commitments["A"]["waiting"],5)
        target = t7_position.make_target("acct",stamp(0),{"A":1})
        plan = t7_plan.make_plan(target,book,account_id="acct",decision_at=stamp(0),account_available_at=stamp(0),
                                 fee_bps=10,review=review,references={"A":dict(price=10,available_at=stamp(0))})
        self.assertEqual(account.number(plan["planning_budget"]),account.number("919.95"))
        self.assertEqual(plan["legs"]["A"]["review"]["continued_plan"],"prior")
        self.assertEqual(plan["legs"]["A"]["planned_quantity"],"0")
        w.meta["new"] = dict(review=dict(replace_plan_id="elsewhere",available_at=stamp(-1)))
        with self.assertRaises(ValueError):
            w.retain(kept,[dict(asset="A",sample_id="new")], DAY)

    def test_single_check_then_withdraw_before_invalid_future_score(self):
        day = session()
        day["candidates"][0]["scores"]["30"]["last_bar"] = 30
        row = dict(asset="A", sample_id="x", plan_id="p", earliest=DAY, split_factor=account.ONE,
                   leg=dict(side="buy", review=dict(risk="normal")), closed=False, remaining=account.number(10))
        options = m4_intraday.policy(t4.GROUPED, t7_review.OFF, {}, CAP)
        notes = []
        w = m4_intraday.Windows(options, {"x":dict(execution_day=day)}, account.Account(1000), {}, "normal",
                                DAY+60*t4.MINUTE, lambda intent,status,**kw: notes.append(status),
                                None,None,None,{})
        row["leg"]["releases"] = [dict(quantity=10, release_at=stamp(29), withdraw_at=stamp(30))]
        w.submit(row,DAY)
        stream = w.timeline([])
        w.execute(next(stream), {"A":row})
        self.assertFalse(row["closed"])
        self.assertNotIn("start",row["batches"][0])
        w.execute(next(stream), {"A":row})
        self.assertEqual(notes,["release_withdrawn"])
        self.assertFalse(w.ledger.orders)
        self.assertTrue(row["closed"])

    def test_cyclic_or_invalid_lots_rejected_before_approval(self):
        for amount in ("1", ".5"):
            inv = t7_review.Inventory()
            inputs = {a:dict(available_at=stamp(-1),releases=[dict(quantity=amount,release_at=stamp(0),
                             after_asset=b)]) for a,b in (("A","B"),("B","A"))}
            review = t7_review.Review(inv, DAY, {},t7_review.OFF,inputs)
            target = t7_position.make_target("fixture",stamp(0),{"A":1,"B":1})
            with self.assertRaises(ValueError):
                t7_plan.make_plan(target,account.Account(1000),account_id="fixture",decision_at=stamp(0),
                    account_available_at=stamp(0),precision=1,
                    references={a:dict(price=10,available_at=stamp(-1)) for a in inputs},review=review)
            self.assertFalse(inv.approved)

    def test_static_cli_is_descriptive_only(self):
        import argparse
        parser = argparse.ArgumentParser()
        t4_backtest.register(parser.add_subparsers())
        args = parser.parse_args(["t4-backtest","describe"])
        info = t4_backtest.execute(None,args)
        self.assertEqual((info["first_check"],info["earliest_fill"],info["window"]),(29,30,5))
        self.assertFalse(info["trade_authority"])

    def test_open_alert_preempts_waiting_buy_and_never_revives_it(self):
        protection = dict(trigger="open",rule_id="stop",available_at=stamp(-2),quantity="all",limit_price=5)
        event = dict(trigger="open",asset="A",event_id="e",rule_id="stop",observed_at=stamp(0),available_at=stamp(1))
        day = dict(session(),risk_events=[event])
        row = dict(asset="A",sample_id="x",earliest=DAY,plan_id="p",split_factor=account.ONE,
                   leg=dict(side="buy",precision="1",review=dict(protection=protection,risk="normal")),
                   remaining=account.number(10),closed=False)
        opts = m4_intraday.policy(t4.GROUPED,t7_review.OFF,{},CAP)
        notes = []
        w = m4_intraday.Windows(opts,{"x":dict(execution_day=day)},account.Account(1000),{},"normal",
            DAY+90*t4.MINUTE,lambda intent,status,**extra:notes.append(status),None,None,None,{})
        w.monitor(row, DAY-t4.MINUTE)
        w.submit(row, DAY-t4.MINUTE)
        self.assertTrue(w.alerts)
        w.protect(DAY+t4.MINUTE, {"A":row})
        self.assertTrue(row["closed"])
        self.assertFalse(w.ledger.orders)
        self.assertEqual(notes,["t6_preempted","t6_no_additional_quantity"])
        self.assertEqual(w.inventory.risk["A"],"observe")
        signal = dict(state="recover",available_at=stamp(1),evidence_id="stale")
        with self.assertRaises(ValueError):
            w.inventory.state("A",signal,0,DAY+2*t4.MINUTE)
        info = dict(available_at=stamp(3),risk=dict(signal,available_at=stamp(3),evidence_id="approval"))
        now = t7_review.Review(w.inventory,DAY+3*t4.MINUTE,{},t7_review.OFF,{"A":info})
        self.assertEqual(now.proposal("A",10,0,0,1)[0],0)
        later = t7_review.Review(w.inventory,DAY+4*t4.MINUTE,{},t7_review.OFF,{})
        self.assertEqual(later.proposal("A",10,0,0,1)[0],10)
        self.assertTrue(row["closed"])
        bad = dict(event,observed_at=stamp(1))
        day["risk_events"] = [bad]
        with self.assertRaises(ValueError):
            w.monitor(row,DAY-t4.MINUTE)

    def test_no_add_or_reentry_without_new_basis(self):
        inv = t7_review.Inventory()
        def goal(held, **info):
            review = t7_review.Review(inv,DAY,{"allow_add":True},t7_review.OFF,
                                      {"A":dict(info,available_at=stamp(-1))})
            return review.proposal("A",10,held,held,1)[0]
        self.assertEqual(goal(5),5)
        self.assertEqual(goal(5,entry_evidence_id="new"),10)
        inv.exits["A"] = DAY-5*t4.MINUTE
        self.assertEqual(goal(0),0)
        self.assertEqual(goal(0,reentry=dict(evidence_id="old",available_at=stamp(-6))),0)
        self.assertEqual(goal(0,reentry=dict(evidence_id="new",available_at=stamp(-1))),10)
