"""Discrete target, joint risk and tax counterexamples. All data are synthetic."""
from decimal import Decimal
import unittest
from tickmark.t7_v1 import solve


class JointReview(unittest.TestCase):
    def test_relabel_and_compare_small_exact_oracle(self):
        for cheap in (0,1,7):
            rows = {str(i):dict(held=0,price=9 if i==cheap else 10,goal=1,upper=1,preferred=1)
                    for i in range(8)}
            rows["Z"]=dict(held=1,price=7,lower=0,suggested=0,preferred=0)
            a,b = [solve(rows,cash=10,equity_cap=90,max_combinations=n) for n in (256,512)]
            self.assertEqual((a["status"],b["status"]),("fallback","optimal"))
            def value(r):
                return sum(Decimal(q)*rows[k]["price"] for k,q in r["targets"].items())
            self.assertEqual(value(a), value(b))
            self.assertEqual(value(a), 10)

    def test_pair_required_for_switch(self):
        rows = dict(A=dict(held=1,price=1,lower=0,suggested=0,values={1:0,0:-1}),
                    B=dict(held=0,price=1,goal=1,upper=1,values={0:0,1:3}))
        result = solve(rows,cash=1,equity_cap=1,max_combinations=1)
        self.assertEqual(result["targets"],{"A":"0","B":"1"})
        self.assertEqual(result["binding_constraints"],["cash","equity"])

    def test_never_charge_same_source_twice(self):
        rows={"A":dict(held=1,price=1)}
        implicit=dict(id="drawdown",losses={"A":1},cap=1,cost_rate=.5)
        with self.assertRaisesRegex(ValueError,"explicit source"):
            solve(rows,cash=2,equity_cap=5,scenarios=[implicit,dict(implicit,id="sector")])
        market=dict(id="market",source_id="drawdown",losses={"A":1},cap=1,cost_rate=.5)
        industry=dict(market,id="industry")
        with self.assertRaisesRegex(ValueError,"Duplicate risk charge"):
            solve(rows,cash=2,equity_cap=5,scenarios=[market,industry])
        account=solve(rows,cash=2,equity_cap=5,scenarios=[market,dict(industry,cost_rate=0)])
        self.assertEqual(len(account["risk_sources"]),2)
        self.assertEqual(Decimal(account["evaluations"][0]["risk_cost"]),Decimal(".5"))

    def test_tax_netting_prior_loss_different_year_and_missing_trial(self):
        def run(prior=0,other_year=False,omit=False):
            moves={"A":{2024:100,2025:0},"B":{2024:0 if other_year else -100,2025:-100 if other_year else 0}}
            rows={k:dict(held=1,price=10,lower=0,suggested=0,values={1:0,0:5},
                         realized_delta_by_year={0:v}) for k,v in moves.items()}
            if omit:
                rows["B"]["realized_delta_by_year"]={}
            res=solve(rows,cash=0,equity_cap=20,tax_baseline={2024:prior,2025:0})
            return next(x for x in res["evaluations"] if x["targets"]==dict(A="0",B="0"))
        self.assertEqual(Decimal(run()["tax_adjustment"]),20)
        self.assertEqual(Decimal(run(-40)["tax_adjustment"]),12)
        self.assertEqual(Decimal(run(other_year=True)["tax_adjustment"]),0)
        self.assertIn("missing_joint_tax_evidence",run(omit=True)["excluded"])

    def test_two_standalone_sales_cannot_be_summed_as_joint_income(self):
        rows = {k:dict(held=1,price=10,lower=0,suggested=0,values={1:0,0:5}) for k in "AB"}
        result = solve(rows,cash=0,equity_cap=20)
        joint = next(x for x in result["evaluations"] if x["targets"] == dict(A="0",B="0"))
        self.assertIn("missing_joint_tax_evidence",joint["excluded"])
        self.assertIsNone(joint["gain"])
        self.assertNotEqual(result["targets"],joint["targets"])
