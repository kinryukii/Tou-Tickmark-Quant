"""Synthetic checks for release integrity, attribution and statistical units."""
import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from tickmark import pipeline, storage, t7_position, t8_portfolio as t8, t8_diagnostics as diag
from tickmark.layout import Layout


class ComparisonControls(unittest.TestCase):
    def test_t3_different_budget_rejected_before_account_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            proj = Layout(*(Path(folder)/p for p in ("source","data","training","results","analysis","sealed")))
            with patch.object(pipeline, "LAYOUT", proj):
                spec = storage.read(t8._engineering_registration(proj) / t8.MANIFEST)
                ref, other, _ = spec["branches"]
                other.update(variant="fixed_equal",components=dict(ref["components"],T3="alternative"))
                spec.update(study_id="test-budget",paired_component="T3",branches=[ref,other])
                root = proj.path("training","engineering","fixtures","different-budget")
                t7_position._fixture(root)
                header = storage.read(root / t7_position.MANIFEST)
                header["sources"]["T3"] = "alternative"
                header["fixed_equity_budget"] = .60
                storage.write(root / t7_position.MANIFEST, header)
                delivery,parts,limit = t7_position._delivery(root,pipeline.CUTOFF,"synthetic")
                other["run_id"] = t7_position._publish(proj,"engineering",delivery,parts,limit)["run_id"]
                releases = t8._settings(proj,spec,"engineering")
                with patch.object(pipeline, "evaluate_position") as execute:
                    with self.assertRaisesRegex(ValueError,"ex-ante"):
                        t8._run(proj,"engineering",spec,releases)
                    execute.assert_not_called()
                self.assertFalse(proj.formal.exists())

    def test_decision_inputs_not_realized_outcomes(self):
        row = dict(as_of="2025-01-03", budget_rule="fixed", requested_equity_budget=.8,
                   direction_budgets={"X":.2},equity_weight=.6)
        self.assertEqual(diag.budget_signature(row),diag.budget_signature(dict(row,equity_weight=.1)))
        self.assertNotEqual(diag.budget_signature(row),diag.budget_signature(dict(row,direction_budgets={"X":.1})))
        self.assertNotEqual(diag.budget_signature(dict(row,direction_membership_id="one")),
                            diag.budget_signature(dict(row,direction_membership_id="two")))
        left = dict(X=[["A",True]],Y=[["B",False]],Z=[["C",True]],W=[])
        right = dict(X=[["A",False]],Y=[["D",False]],Z=[["B",True]],W=[["F",True]])
        self.assertEqual(diag.nomination_changes(left,right)["counts"],dict(
            same_name_different_entry=1,both_abstain=1,different_name_both_enter=1,missing_nomination=1))

    def test_correlated_daily_returns_and_failed_family_member(self):
        spec = dict(initial_cash_usd=100,study_id="one",
                    branches=[dict(name="a",role="complete"),dict(name="b",role="baseline")])
        studies = t8.bind_family([spec, dict(spec,study_id="failed")],delta_log_bps=0.)
        self.assertEqual(diag.family(studies[0]),diag.family(studies[1]))
        with self.assertRaises(ValueError):
            diag.family(dict(studies[0],study_id="unknown"))
        with self.assertRaises(ValueError):
            diag.family(dict(studies[0],initial_cash_usd=101))
        days = [(date(2025,1,1)+timedelta(days=i)).isoformat() for i in range(80)]
        def branch(name, returns):
            navs, value = {}, 100.
            for day,r in zip(days,returns):
                value *= 1+r
                navs[day] = value
            return dict(name=name,navs=navs,covered={"A"},coverage={"full_eligible":1},
                        clocks=days,legs={},events={},metrics=dict(nav_after_tax=value,nav_after_cost=value,
                        nav_gross=value,evaluation_status="evaluable"))
        data = {"a":branch("a",[.10,-.095]*40),"b":branch("b",[0]*80)}
        pair = t8._comparisons(studies[0],data)["a_vs_b"]
        screen = pair["growth_screen"]
        self.assertAlmostEqual(pair["mean_daily_net_difference_bps"],25.)
        self.assertAlmostEqual(screen["mean_daily_log_difference_bps"],5000*math.log(1.1*.905))
        self.assertAlmostEqual(pair["relative_wealth_growth"],(1.1*.905)**40-1)
        self.assertEqual(screen["family"]["size"],2)
        self.assertEqual(screen["status"],"below_or_at_threshold")
        self.assertLess(screen["one_sided_95_lower_bps"]["20"],0)
        data["a"] = branch("a",[.001]*80)
        self.assertEqual(t8._comparisons(studies[0],data)["a_vs_b"]["growth_screen"]["status"],"above_threshold")
        data["a"]["covered"] = set()
        self.assertEqual(t8._comparisons(studies[0],data)["a_vs_b"]["growth_screen"]["status"],"incomplete_coverage")
        data["a"]["covered"] = {"A"}
        data["a"]["metrics"]["evaluation_status"]="not_evaluable"
        self.assertFalse(t8._comparisons(studies[0],data)["a_vs_b"]["coverage"]["common_account_return_available"])
        self.assertEqual(t8._comparisons(studies[0],data)["a_vs_b"]["growth_screen"]["status"],"not_evaluable")

    def test_matched_two_way_interaction_requires_coverage(self):
        spec=dict(branches=[dict(name=n,role=r,replaced=c,components=dict(T4=x,T5=y))
            for n,r,c,x,y in [("base","baseline",None,0,0),("both","complete",None,1,1),
                            ("only5","replacement","T4",0,1),("only4","replacement","T5",1,0)]])
        paths={name:dict(name=name,metrics=dict(nav_after_tax=nav,evaluation_status="evaluable"),
                         coverage=dict(blocked=0,missing_trace=0))
               for name,nav in zip(["base","both","only4","only5"],[100,115,105,107])}
        self.assertEqual(diag.interactions(spec,paths)["T4_T5"]["after_tax_usd"],3)
        amb = dict(branches=spec["branches"]+[dict(spec["branches"][-1],name="extra")])
        self.assertEqual(diag.interactions(amb,paths)["T4_T5"]["status"],"ambiguous_replacements")
        paths["only5"]["coverage"]["blocked"]=1
        self.assertEqual(diag.interactions(spec,paths)["T4_T5"]["status"],"incomplete_evidence")
