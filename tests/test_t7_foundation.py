"""Synthetic scheduled-account cases with no market archives or shared registrations."""
from copy import deepcopy
import unittest
from tickmark import account, replay, storage, t7_foundation, t7_position, t7_theory
from test_replay import bar, pred, time


def simulate(*, skip=(), carrying=(), shock=None, variant="v1_equal", scenario="normal", last_price=10, proxy=False):
    rows, tape, targets = [], [], []
    groups = {"A":"XLK", "B":"XLC", "C":"XLI"}
    p = t7_foundation.policy()
    for day in range(3,11):
        for asset in groups:
            value = 8 if shock == (asset,day) else 10
            if day > 3:
                tape.append(dict(bar(asset,day,"open",10), carry_only=(asset,day,"open") in carrying))
            if (asset,day) not in skip:
                tape.append(dict(bar(asset,day,"close",value if day < 10 else last_price),
                                 carry_only=(asset,day,"close") in carrying))
        if day == 10:
            break
        scores = {"A":1 if day==3 else None, "B":1 if day==3 else None, "C":1 if day>=8 else None}
        rows.extend(pred(a,day,None) for a in groups)
        proposal = t7_position.make_target("test", time(day,"21:00"), scores, sectors=groups, equity_budget=".8",
                                          direction_budgets=p["budgets"])
        targets.append(dict(proposal,variant=variant,directions=groups,theory=p,equity_limit=p["equity_limit"]))
    if proxy:
        for event in tape:
            if event["kind"] == "open":
                event.update(volume=1000000, volume_admission=False)
    return replay.replay_scores(rows, {r["sample_id"]:dict(trade_eligible=True) for r in rows},tape,
                                initial_cash=10000,scenario=scenario,position_targets=targets,
                                account_id="test",target_variant=variant,
                                execution_model=account.VOLUME_CAPPED if proxy else account.PRICE_ONLY)


class FoundationTests(unittest.TestCase):
    def test_hold_to_fifth_close_and_reuse_capital(self):
        for variant in t7_position.THEORY_VARIANTS:
            for costs in t7_foundation.COSTS:
                v = simulate(variant=variant,scenario=costs)
                self.assertTrue(v["metrics"]["replay_verified"])
                self.assertEqual(v["metrics"]["evaluation_status"], "evaluable")
                self.assertEqual(v["plans"][1]["legs"]["A"]["side"], "hold")
                leg = v["plans"][5]["legs"]["A"]
                self.assertEqual((leg["review"]["age"],leg["review"]["source"],leg["side"]),(5,"scheduled_exit","sell"))
                self.assertTrue(any(e["type"]=="settle" for e in v["journal"]))
                self.assertEqual(v["plans"][5]["legs"]["C"]["side"],"buy")
                self.assertEqual(v["metrics"]["fees"]>0,costs=="normal")

    def test_complete_proxy_tape_cannot_pass_an_economic_comparison(self):
        out = simulate(proxy=True)
        self.assertGreater(out["metrics"]["trade_fill_count"], 0)
        self.assertEqual(out["metrics"]["evaluation_status"], "not_evaluable")
        self.assertIn("unverified_opening_volume", out["metrics"]["evaluation_issues"])
        self.assertEqual(out["metrics"]["missing_volume_windows"], 0)

    def test_missing_mark_does_not_disable_other_exits(self):
        out = simulate(skip={("A",8)})
        plan = out["plans"][5]
        self.assertEqual(plan["portfolio_review"]["mode"],"priced_exits_only")
        self.assertEqual(plan["legs"]["B"]["side"],"sell")
        self.assertEqual(plan["legs"]["C"]["side"],"hold")
        self.assertIn("missing_decision_reference",out["metrics"]["evaluation_issues"])

    def test_carry_only_allows_exit_but_never_entry(self):
        for evidence in [{("A",3,"close")},{("A",4,"open")}]:
            out = simulate(carrying=evidence)
            self.assertFalse(any(e["type"]=="order" and e["asset"]=="A" for e in out["journal"]))
        out = simulate(carrying={("A",8,"close"),("A",9,"open")})
        self.assertEqual(out["plans"][5]["legs"]["A"]["side"],"sell")
        self.assertTrue(any(e["type"]=="order" and e["side"]=="sell" and e["asset"]=="A"
                            for e in out["journal"]))

    def test_preapproved_stop_during_an_unrelated_gap(self):
        out = simulate(skip={("B",4)},shock=("A",4))
        leg = out["plans"][1]["legs"]["A"]
        self.assertEqual(leg["review"]["source"],"t6_emergency")
        self.assertEqual(leg["side"],"sell")
        self.assertEqual(out["plans"][2]["legs"]["A"]["review"]["risk"],"observe")

    def test_prefix_invariance_and_replay_determinism(self):
        first = simulate()
        for name in ("journal","plans","trace"):
            self.assertEqual(storage.digest(first[name]),storage.digest(simulate()[name]))
        later = simulate(last_price=100)
        self.assertEqual(first["plans"],later["plans"])
        self.assertEqual(first["journal"],later["journal"])

    def test_unfilled_last_plan_is_not_reused_by_later_open(self):
        at = time(3,"21:00")
        row = pred("A",3,None)
        p = t7_foundation.policy()
        target = t7_position.make_target("test",at,{"A":1},equity_budget=".2")
        target.update(variant="v1_equal",directions={"A":"XLK"},theory=p,equity_limit=p["equity_limit"])
        for first in ([],[bar("A",4,"open",15)]):
            bars = [bar("A",3,"close",10),*first,bar("A",5,"open",9),bar("A",10,"close",9)]
            result = replay.replay_scores([row],{row["sample_id"]:dict(trade_eligible=True)},bars,
                       initial_cash=1000,scenario="normal",position_targets=[target],account_id="test",
                       target_variant="v1_equal",execution_model=account.PRICE_ONLY)
            self.assertFalse(any(event["type"]=="fill" for event in result["journal"]))
            self.assertEqual(sum(e["type"]=="order" for e in result["journal"]),len(first))

    def test_two_tariffs_two_branches_full_chain(self):
        # Bind the actual production T7 publisher to a temporary engineering layout.
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from tickmark import pipeline, t8_portfolio, t7_theory_audit
        from tickmark.layout import Layout
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = Layout(*(Path(tmp.name)/n for n in ("src","data","training","results","analysis","sealed")))
        self.enterContext(patch.object(pipeline,"LAYOUT",project))
        sector = dict(A="XLK",B="XLC")
        rows, roster, tape = [], [], []
        for day in range(3,11):
            for a in sector:
                tape.append(bar(a,day,"close",10))
                if day>3:
                    tape.append(bar(a,day,"open",10))
            if day==10:
                break
            stamp = time(day,"21:00")
            rows.append(dict(account_id=t7_foundation.ACCOUNT, as_of=stamp,available_at=stamp,
                             equity_budget=".8",sectors=sector,scores=dict(A=1,B=1 if day>4 else None)))
            for a in sector:
                roster.append(dict(pred(a,day,None),benchmark="SPY",sector=sector[a],market="US",
                                   trade_eligible=True,baseline=None,rank=None))
        scope = "engineering"
        sources = {k:"fixture" for k in t7_position.SOURCES}
        sources["T6"] = t7_theory.STOP
        protocol = dict(schema=t7_position.SCHEMA,kind="synthetic",sources=sources,
                        fixed_equity_budget=".8",theory=t7_foundation.policy())
        t7_theory.validate(protocol)
        fixture = project.path("training",scope,"fixtures","acct")
        fixture.mkdir(parents=True)
        path = fixture/"inputs.jsonl"
        storage.write_lines(path,rows)
        part = dict(first="2025-03-03",last="2025-03-09",last_knowledge_date="2025-03-09",
                    sha256=storage.file_hash(path))
        protocol.update(partitions=[part])
        release = t7_position._publish(project,scope,protocol,[(path,part)],pipeline.CUTOFF)
        evidence = dict(scope=scope,kind="synthetic",cutoff=pipeline.CUTOFF,delivery_id="frozen")
        bundle,_ = pipeline._bundle(scope,roster,tape,admission=evidence)
        binding = dict(sources=sources,first_decision=rows[0]["as_of"],end_at=time(10,"21:00"),execution_inputs=bundle)
        specs = t7_foundation._registrations(project,binding,release["run_id"],scope=scope)
        self.assertEqual({x["scenario"] for x in specs}, set(t7_foundation.COSTS))
        for spec in specs:
            refs = t8_portfolio._settings(project,spec,scope)
            result = t8_portfolio._run(project,scope,spec,refs)
            report = storage.read(result["report_path"])
            self.assertEqual(report["comparison_family"]["size"], len(t7_foundation.COSTS))
            diag = report["branches"]["joint"]["allocation_audit"]
            self.assertGreater(diag["risk_source_decisions"]["common_down"],0)
            self.assertGreater(diag["tax_basis_decisions"]["allocation_proxy"],0)
            audit = t7_theory_audit.audit(result["report_path"],dict(action_gaps={}))
            self.assertTrue(audit["ledger_verified"] and audit["all_branches_traded"])
            self.assertTrue(audit["common_coverage"]["common_account_return_available"])
            self.assertEqual(audit["branches"]["joint"]["t5_exit_fills"],1)
            second = t8_portfolio._run(project,scope,spec,refs,reproduce=True)
            self.assertEqual((second["incremental_bytes"],second["replay_count"]),(0,0))

    def test_budget_or_temporal_drift_rejected(self):
        delivery = dict(theory=t7_foundation.policy(),fixed_equity_budget=".8",sources=dict(T6=t7_theory.STOP))
        t7_theory.validate(delivery)
        for k,v in [("hold_sessions",4),("equity_limit",.7),("rebalance",1),("direction_limit",.1)]:
            changed = deepcopy(delivery)
            changed["theory"][k] = v
            with self.assertRaises(ValueError):
                t7_theory.validate(changed)

if __name__ == "__main__":
    unittest.main()
