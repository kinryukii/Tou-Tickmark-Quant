from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tickmark import t1_history, t1_history_panel as panel, t1_samples
from tickmark.layout import Layout


class FrozenPanelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.project = Layout(*(Path(self.tmp.name) / n for n in ("src","data","training","results","analysis","formal")))
        self.state = dict(ready=True, scope="development", target="T1", kind="real",
                          evidence_mode=t1_history.MODE, delivery_id="original", input_inventory_id="first",
                          cutoff="2025-01-01", minute_partitions=1)
        self.rules = {"mode":"historical", "delay":60}
        self.row = dict(asset="SPY",sample_id=f"T1|{t1_history.MODE}|SPY|2024-03-01",target="T1",
                        unit="return",clock="historical_bar_proxy_close_plus_5",horizon="5_sessions",
                        feature_version="fixture",cash_basis=t1_samples.CASH_BASIS,delivery_id="original",
                        decision_at="2024-03-01T21:05:00+00:00",available_at="2024-03-04T14:30:00+00:00",
                        end_at="2024-03-08T21:00:00+00:00",features_available_at="2024-03-01T21:05:00+00:00",
                        label_available_at="2024-03-11T13:30:00+00:00", own_return=.01,cash_relative=.01,
                        missing_reason="",label_missing_reason="",features=[.2]*len(t1_samples.FEATURES),
                        simple_baseline=.02,member_count=2)
    def test_identity_and_reuse(self):
        second = {**self.row, "asset":"XLK", "sample_id":self.row["sample_id"].replace("SPY","XLK")}
        ident, path = panel.freeze(self.project,[second,self.row],self.state,{"seconds":1},self.rules)
        stamp = path.stat().st_mtime_ns
        updated = {**self.state, "delivery_id":"later", "input_inventory_id":"mtime-changed"}
        again, same = panel.freeze(self.project,[{**r,"delivery_id":"later"} for r in (self.row,second)],
                                   updated,{"seconds":9},self.rules)
        self.assertEqual((again,same,same.stat().st_mtime_ns),(ident,path,stamp))
        state = panel.state_for(self.project,ident,self.state["cutoff"],self.rules)
        rows, audit = panel.load(self.project,state)
        self.assertEqual([r["asset"] for r in rows],["SPY","XLK"])
        self.assertEqual({r["delivery_id"] for r in rows},{ident})
        self.assertEqual(audit,{"seconds":1})
        self.assertEqual(state["input_inventory_id"], "first")
        with self.assertRaisesRegex(ValueError,"mismatch"):
            panel.state_for(self.project,ident,self.state["cutoff"],{"delay":10})
        with self.assertRaisesRegex(ValueError,"mismatch"):
            panel.state_for(self.project,ident,"2024-03-06",self.rules)

    def test_known_historical_snapshots_remain_distinct_and_readable(self):
        snapshots = set()
        for rules in (t1_history.RULES, t1_history.PREVIOUS_FULL_RULES, t1_history.FULL_RULES):
            identity, _ = panel.freeze(self.project, [self.row], self.state, {}, rules)
            self.assertEqual(panel.rules_for(self.project, identity, self.state["cutoff"]), rules)
            snapshots.add(identity)
        self.assertEqual(len(snapshots), 3)

    def test_integrity_and_boundaries(self):
        for change in ({"label_available_at":"2025-01-01T00:00:00Z"},
                       {"features_available_at":"2024-03-01T21:06:00Z"},
                       {"cash_relative": .08}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                panel.freeze(self.project,[{**self.row,**change}],self.state,{},self.rules)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            panel.freeze(self.project,[self.row,self.row],self.state,{},self.rules)
        ident, path = panel.freeze(self.project,[self.row],self.state,{},self.rules)
        state = panel.state_for(self.project,ident,self.state["cutoff"],self.rules)
        with path.open("ab") as f:
            f.write(b"damaged")
        with self.assertRaisesRegex(ValueError, "before decoding"):
            panel.load(self.project,state)
        with self.assertRaisesRegex(ValueError, "integrity"):
            panel.freeze(self.project,[self.row],self.state,{},self.rules)
