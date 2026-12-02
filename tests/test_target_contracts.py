"""Hand calculations for the eight target contracts, using the common labels and account."""
import unittest
from decimal import Decimal

from tickmark.account import Account
from tickmark import labels


def execute(account, key, asset, target, price, volume, *, fee=0):
    order = account.order_for_target(key, asset, target, price, fee_bps=fee)
    if order is None:
        return
    fill = account.simulate_fill(key + "-fill", key, price, volume, 2024,
                                 participation=1, slippage_bps=0, fee_bps=fee,
                                 window_id=key + "-window")
    if fill is not None and order["side"] == "sell":
        account.apply(dict(type="settle", id=key + "-settle", fill_id=fill["id"]))


def base():
    initial = Account(2000)
    execute(initial, "initial-buy", "X", 10, 100, 10)
    return initial


def fork(initial):
    return Account.replay(2000, initial.events)


class TestTargetContracts(unittest.TestCase):
    def test_market_sector_and_stock(self):
        self.assertEqual(set(labels.TARGETS), {f"T{i}" for i in range(1, 9)})
        m = labels.market_return(100, 101, .002)
        self.assertAlmostEqual(m["own_return"], .01)
        self.assertAlmostEqual(m["cash_relative"], .008)
        self.assertAlmostEqual(labels.market_return(100, 100, .002)["cash_relative"], -.002)
        self.assertAlmostEqual(labels.market_return(100, 98, .001)["own_return"], -.02)
        self.assertAlmostEqual(labels.sector_return(100, 99, 100, 97), .02)
        stock = labels.t3_return(100, 99.5, 100, 98)
        self.assertAlmostEqual(stock["own_return"], -.005)
        self.assertAlmostEqual(stock["y"], .015)
        self.assertAlmostEqual(labels.total_return(100, 0), -1)

    def test_intraday_requires_reanchored_oof(self):
        observed = dict(target="T3", asset="X", benchmark="industry", unit="return",
                        available_at="2024-01-03T10:30:00-05:00", end_at="2024-01-10T10:30:00-05:00",
                        y=labels.t3_return(100, 103, 100, 101)["y"])
        oof = {**observed, "fold": 3, "prediction": .015, "decision_at": "2024-01-03T09:00:00-05:00",
               "available_at": "2024-01-03T15:30:00+00:00"}
        self.assertAlmostEqual(labels.intraday_residual(observed, oof), .005)
        for mismatch in ({"available_at": "2024-01-03T09:30:00-05:00"}, {"fold": 0},
                         {"end_at": "2024-01-11T10:30:00-05:00"}, {"benchmark": "SPY"}):
            with self.subTest(mismatch=mismatch), self.assertRaises(ValueError):
                labels.intraday_residual(observed, {**oof, **mismatch})

    def test_execution_cost_signs_and_unfilled_shares(self):
        for side, prices, terminal, expected in (
                ("buy", (100, 104), 110, -193.6), ("sell", (109, 105), 103, 46.14)):
            with self.subTest(side=side):
                initial = Account(2000) if side == "buy" else base()
                snapshots = []
                for branch, volume, start, price in zip(("now", "wait"), (4, 10),
                        ("2024-01-03T10:00:00-05:00", "2024-01-03T10:10:00-05:00"), prices):
                    acct = fork(initial)
                    execute(acct, branch, "X", 10 if side == "buy" else 0, price, volume, fee=10)
                    snapshot = acct.snapshot({"X": terminal})
                    snapshots.append(dict(
                        account_state="same-initial-account", asset="X", side=side, quantity=10,
                        window_minutes=5, participation=1, start_at=start,
                        end_at="2024-01-03T10:15:00-05:00", policy="same-fill-policy",
                        cost_version="10-bps", net_wealth=snapshot["nav_after_cost"], reference_price=100))
                self.assertAlmostEqual(labels.execution_bps(*snapshots), expected)
                with self.assertRaises(ValueError):
                    labels.execution_bps(*snapshots, order_value=400)
                with self.assertRaises(ValueError):
                    labels.execution_bps(snapshots[0], {**snapshots[1], "end_at": "2024-01-04T12:00:00Z"})
                with self.assertRaises(ValueError):
                    labels.execution_bps({**snapshots[0], "participation": 2},
                                         {**snapshots[1], "participation": 2})

    def test_t5_sell_once_fee_and_tax(self):
        initial = base()
        sell, hold = fork(initial), fork(initial)
        execute(sell, "sell-now", "X", 0, 110, 10, fee=10)
        execute(hold, "sell-tomorrow", "X", 0, 120, 10, fee=10)
        compare = dict(target="T5", account_state="10-shares-basis-1000", policy="cash-after-sale",
                       cost_version="10-bps", tax_version="annual-net-20", currency="USD",
                       start_at="2024-01-03T10:30:00-05:00", end_at="2024-01-04T10:30:00-05:00")
        now = {**compare, "net_wealth": sell.snapshot({})["nav_after_tax"]}
        later = {**compare, "net_wealth": hold.snapshot({})["nav_after_tax"]}
        self.assertEqual(now["net_wealth"], Decimal("2079.12"))
        self.assertEqual(later["net_wealth"], Decimal("2159.04"))
        self.assertAlmostEqual(labels.account_difference(later, now), 79.92)
        with self.assertRaises(ValueError):
            labels.account_difference({**later, "tax_version": "no_tax"}, now)

    def test_t6_t7_signed_excursion_and_distinct_volume_states(self):
        risk = labels.excursions(100, 94, 109)
        self.assertAlmostEqual(risk["downside"], -.06)
        self.assertAlmostEqual(risk["upside"], .09)
        self.assertEqual(labels.excursions(100, 104, 110)["downside"], 0)
        self.assertEqual(labels.excursions(100, 0, 90), {"downside": -1, "upside": 0})
        for volume, status in ((130, "observed"), (0, "zero"), (0, "halt"), (None, "missing")):
            self.assertEqual(labels.volume_label(volume, status), (volume, status))
        for volume, status in ((0, "missing"), (10, "halt"), (None, "zero"), (-2, "observed")):
            with self.assertRaises(ValueError):
                labels.volume_label(volume, status)

    def test_t8_switch_two_percent_same_five_session_exit(self):
        initial = base()
        maintain, switch = fork(initial), fork(initial)
        # At USD 2,000 NAV, switching 2% sells 0.4 X at 100 and buys 0.8 Y at 50.
        execute(switch, "reduce", "X", "9.6", 100, 1)
        execute(switch, "rotate", "Y", ".8", 50, 1)
        for acct in (maintain, switch):
            execute(acct, "exit-X", "X", 0, 105, 20)
            execute(acct, "exit-Y", "Y", 0, 55, 20)
        compare = dict(target="T8", account_state="X10-plus-1000-cash", policy="liquidate-at-end",
                       cost_version="zero-fee-test", tax_version="annual-net-20", currency="USD",
                       start_at="2024-01-03T10:30:00-05:00", end_at="2024-01-10T10:30:00-05:00")
        preserved = {**compare, "net_wealth": maintain.snapshot({})["nav_after_tax"]}
        switched = {**compare, "net_wealth": switch.snapshot({})["nav_after_tax"]}
        self.assertAlmostEqual(labels.account_difference(switched, preserved), 1.60)
        with self.assertRaises(ValueError):
            labels.account_difference({**switched, "account_state": "different-holdings"}, preserved)
