"""Synthetic inputs only. Exercise the grouped minute clock without any persisted model."""
import argparse
from datetime import datetime, timezone
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tickmark import (data, t4_backtest as component, t4_core_predict as predict, t4_routing as route,
                      t4_v3_component as core, t4_timing_models as timing, t4_windowed_models as window)

OP = datetime(2025, 2, 5, 14, 30, tzinfo=timezone.utc)
DAY = OP.date().isoformat()


def stamp(m):
    return (OP + m*route.MINUTE).isoformat()


class Head:
    def __init__(self, value):
        self.value = value

    def predict(self, x, *args):
        return np.asarray([self.value])


def model(method, start):
    gain = 3. if start else -3.
    family,arm = method.split(".")
    if family == "context":
        if arm.startswith("ridge"):
            return np.r_[gain,np.zeros(26+{"ridge_base8":8, "ridge_all34":34, "ridge_peer16":16}[arm])]
        if arm == "hist_local16":
            return Head(gain),np.arange(42)
        return Head(gain)
    if family == "conditional":
        coef = np.zeros((223,2))
        coef[0] = gain
        return coef
    if family == "backward":
        heads = [(Head(gain),Head(gain)) for _ in timing.ARMS]
        return {"levels":[[heads,heads]]*355}
    if family == "window":
        return {"heads":[[Head(gain)]*len(window.ARMS)]*2}
    if family in ("paired","pairedseq","densepairedseq"):
        return Head([gain,1])
    if family == "pilot15":
        return Head(gain), Head(gain)
    if family == "candidates":
        return Head(gain)
    head = Head([-gain,1,0,1])
    return (head,head) if arm.endswith("fusion") else head


class CoreTests(TestCase):
    def setUp(self):
        self.schema = dict(stock_fund_bits=sorted(["SMH","IGV"]+[f"F{i:02d}" for i in range(25)]),
                           stock_theme_bits=component.describe()["themes"])
        self.row = dict(asset="SMH", decision_at=stamp(-10),available_at=stamp(0))
        self.session = dict(asset="SMH",open_at=stamp(0),close_at=stamp(390),currency="USD",price_basis="as_traded")
        self.member = dict(asset="SMH",industry_or_etf="etf_SMH",segment=1,
                           available_at=stamp(29),member_mask=0,theme_mask=0,day=DAY)
        self.feat = dict(history=np.ones(5),live=np.zeros(9),daily=np.zeros(34),
                         adapted=np.zeros(32),sequence=np.zeros((30,5)))
        self.bound = self.bind()
        self.calls = []
        self.key = ("etf_SMH_1","sell","context.ridge_base8")
        self.runtime = core.Runtime({self.key:core.Parameters(model(self.key[2],True),"synthetic","2025-02-04",stamp(0))},
                                    self.features)

    def features(self, asset, label, side, at):
        self.calls.append(at)
        return dict(self.feat,available_at=at.isoformat(),last_bar=(at-OP)//route.MINUTE-2)

    def bind(self):
        row = component.bind_core(self.row,self.session,member=self.member,schema=self.schema,source_id="unit")
        component.verify(row,data.HARD_STOP)
        return row["execution_day"]

    def decide(self, *, minute=0,qty=10,side="sell",stress=False):
        return route.timing(route.GROUPED,OP,route.instant(self.session["close_at"]),OP+minute*route.MINUTE,
                            OP,side,qty,self.bound,runtime=self.runtime,stress=stress)

    def test_catalog_and_all_assigned_rules(self):
        parser = argparse.ArgumentParser()
        component.register(parser.add_subparsers())
        result = component.execute(None,parser.parse_args(["t4-backtest","algorithms"]))
        self.assertEqual((len(result["buy"]),len(result["sell"])),(5,22))
        self.assertFalse(result["archived_actions"])
        self.assertFalse(hasattr(component,"v3_release"))
        for side in ("buy","sell"):
            for key,method in result[side].items():
                for expected in (True,False):
                    with self.subTest(key=key,method=method,direction=expected):
                        got = predict.infer(method,model(method,expected),self.feat,asset="A",side=side,
                                            minute=31,remaining=352)
                        self.assertIs(got,expected)

    def test_compute_current_minute_no_archive_or_future(self):
        p = self.runtime.parameters[self.key]
        p.model[0],p.model[2] = -30.5,1.
        with patch("sqlite3.connect",side_effect=AssertionError),patch("numpy.load",side_effect=AssertionError):
            decision = self.decide()
        self.assertEqual((decision["timing_reason"],decision["start"].isoformat()),("start_advantage",stamp(32)))
        self.assertEqual([d.isoformat() for d in self.calls],[stamp(29),stamp(30),stamp(31)])
        self.assertEqual(self.decide(minute=65,stress=True)["start"].isoformat(),stamp(67))
        self.assertEqual(self.decide(qty=11)["timing_reason"],"no_supported_route")
        self.assertEqual(self.decide(side="buy")["timing_reason"],"missing_parameters")
        self.member["segment"] = 0
        self.bound = self.bind()
        self.assertEqual(self.decide()["timing_reason"],"no_supported_route")

    def test_missing_parameters_and_features(self):
        runtime,self.runtime = self.runtime,None
        self.assertEqual(self.decide()["timing_reason"],"missing_parameters")
        self.assertEqual(self.calls,[])
        self.runtime = runtime
        del self.feat["daily"]
        self.assertEqual(self.decide()["timing_reason"],"missing_features")
        self.assertEqual(self.decide()["start"].isoformat(),stamp(30))

    def test_reject_archive_lookahead_and_wrong_clock(self):
        for field in ("v3_trial","actions","candidates","scores"):
            with self.assertRaises(ValueError):
                component.bind_core(self.row,dict(self.session,**{field:{}}),member=self.member,
                                    schema=self.schema,source_id="unit")
        with self.assertRaises(ValueError):
            component.verify(dict(self.row,execution_day=dict(self.bound,v3_trial=1)),data.HARD_STOP)
        for modified in ({"available_at":stamp(30)},{"last_bar":28},{"actions":{"29":"wait"}}):
            self.runtime = core.Runtime(self.runtime.parameters,lambda *a:dict(self.features(*a),**modified))
            with self.assertRaises(ValueError):
                self.decide()
        self.runtime.parameters[self.key] = core.Parameters(np.zeros(35),"late",DAY,stamp(0))
        with self.assertRaises(ValueError):
            self.decide()
        with self.assertRaises(ValueError):
            component.bind_core(self.row,self.session,schema=self.schema,member=self.member,
                                source_id="unit",cutoff=DAY)

    def test_one_route_for_overlapping_groups(self):
        self.row["asset"] = self.session["asset"] = "A"
        self.member.update(asset="A",industry_or_etf="XLK",rank=5,
                           member_mask=1<<self.schema["stock_fund_bits"].index("SMH"),
                           theme_mask=1<<self.schema["stock_theme_bits"].index("gaming"))
        del self.member["segment"]
        self.bound = self.bind()
        for label in ("hold_SMH","gaming","XLK"):
            method=core.SELL[label]
            self.runtime.parameters[label,"sell",method] = core.Parameters(model(method,True),label,"2025-02-04",stamp(0))
        self.assertEqual(self.decide()["group"],"hold_SMH")
        self.member["rank"]=151
        self.bound=self.bind()
        self.assertEqual(self.decide()["timing_reason"],"no_supported_route")

    def test_deadline_and_withdrawal(self):
        self.session["close_at"] = stamp(210)
        self.bound=self.bind()
        self.runtime.parameters[self.key].model[0]=-1
        out=self.decide(minute=202)
        self.assertEqual((out["timing_reason"],out["start"].isoformat()),("deadline",stamp(204)))
        self.assertEqual(len(self.calls),1)
        self.assertIsNone(self.decide(minute=204))
        plan=route.schedule(route.GROUPED,OP,OP+210*route.MINUTE,OP,OP)
        self.assertIsNone(route.consider(plan,OP+29*route.MINUTE,"sell",10,self.bound,runtime=self.runtime))
        with self.assertRaises(ValueError):
            route.consider(plan,OP+30*route.MINUTE,"buy",10,self.bound,runtime=self.runtime)
        self.assertEqual(len(self.calls),2)
