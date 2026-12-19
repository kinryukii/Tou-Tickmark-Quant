"""Engineering checks for the actual ledger paths behind synthetic T8 labels."""
import json
import unittest
from decimal import Decimal

from tickmark import labels, storage, t8_data
from tickmark.account import Account
from tickmark.t8_fixture import _ASSETS, _execution_oof, _opening, _price, _projection, _replay, _sessions, _specs


class SyntheticT8Paths(unittest.TestCase):
    def test_all_actions_rebuild_from_one_state_and_common_fifth_close(self):
        sessions, day = _sessions(10), 2
        sources = {key: "synthetic-" + key for key in t8_data.SOURCES}
        opening, state = _opening(day, sessions, sources)
        specs = _specs(day, opening)
        state = json.loads(storage.encode(state))
        self.assertGreater(Decimal(state["reserved_cash_usd"]), 0)
        self.assertGreater(Decimal(state["unsettled_cash_usd"]), 0)
        self.assertGreater(Decimal(state["holdings"]["AAA"]["pending_sell_qty"]), 0)
        records = []
        for spec in specs:
            replay = json.loads(storage.encode(_replay(spec, state, day, sessions, sources)))
            ledger = Account.replay(state["initial_cash_usd"], state["opening_events"] + replay["events"])
            prices = {asset: _price(asset, day + 5) for asset in _ASSETS}
            snap = ledger.snapshot(prices)
            self.assertEqual(snap["nav_after_tax"], Decimal(replay["nav_after_tax_usd"]))
            self.assertEqual(snap["nav_gross"] - snap["nav_after_tax"],
                             snap["fees"] + snap["slippage"] + snap["withholding"] + snap["capital_tax"])
            self.assertTrue(all(qty == 0 for qty in ledger.positions.values()))
            self.assertEqual(replay["account_state"], storage.digest(state))
            self.assertEqual(replay["end_at"][:10], sessions[day + 5].date().isoformat())
            records.append(dict(replay, net_wealth=replay["nav_after_tax_usd"], target="T8"))
        self.assertEqual(len({r["replay_receipt"] for r in records}), len(specs))
        by_kind = {s["kind"]: r for s, r in zip(specs, records)}
        self.assertEqual(labels.account_difference(by_kind["maintain"], records[0]), 0)
        self.assertNotEqual(labels.account_difference(by_kind["hold"], records[0]), 0)
        self.assertNotEqual(labels.account_difference(by_kind["switch"], records[0]), 0)
        with self.assertRaisesRegex(ValueError, "account_state"):
            labels.account_difference(dict(by_kind["switch"], account_state="different"), records[0])

    def test_frozen_upstream_inputs_match_action_and_account(self):
        day, sessions = 2, _sessions(10)
        sources = {key: "synthetic-" + key for key in t8_data.SOURCES}
        upstream = {key: "synthetic-" + key for key in t8_data.OUTPUTS}
        opening, state = _opening(day, sessions, sources)
        state_id = storage.digest(state)
        for asset in _ASSETS:
            p = _projection(asset, day, sessions, sources, upstream, state, state_id)
            forecasts, limits = p["oof"], p["limits"]
            self.assertNotIn("T4", forecasts)
            self.assertLessEqual(forecasts["T6"]["prediction"], 0)
            self.assertEqual(limits["capacity_qty"], limits["participation"] * limits["executable_volume_shares"])
            self.assertNotIn("T7", forecasts)
            if state["holdings"][asset]["quantity"]:
                self.assertEqual(forecasts["T5"]["state_id"], state_id)
                self.assertEqual(forecasts["T5"]["quantity"], state["holdings"][asset]["quantity"])
            else:
                self.assertNotIn("T5", forecasts)
        for spec in _specs(day, opening):
            legs = _execution_oof(spec, state_id, day, sessions, upstream)
            self.assertEqual(set(legs), {side for side in ("buy", "sell") if spec[side + "_asset"]})
            for side, forecast in legs.items():
                self.assertEqual((forecast["subject"], forecast["quantity"], forecast["account_state"]),
                                 (spec[side + "_asset"], spec[side + "_qty"], state_id))
