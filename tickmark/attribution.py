"""Reconcile simulated USD P&L by security and its classification when P&L accrues."""
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal

from .account import Account

D = Decimal
ZERO = D(0)
COMPONENTS = ("holding_price_change", "execution_reference_change", "gross_dividends",
              "fees", "slippage", "dividend_withholding")


def _stamp(value):
    t = datetime.fromisoformat(value)
    if t.tzinfo is None:
        raise ValueError("Attribution requires timezone-aware event times")
    return t.astimezone(timezone.utc)


def _net(row):
    return (row["holding_price_change"] + row["execution_reference_change"] + row["gross_dividends"]
            - row["fees"] - row["slippage"] - row["dividend_withholding"])


def _bucket():
    return dict.fromkeys(COMPONENTS, ZERO)


def _classification(sample_meta, assets):
    staged = defaultdict(list)
    for row in sample_meta.values():
        if row["asset"] in assets:
            staged[row["asset"]].append((_stamp(row["decision_at"]), row.get("sector") or "unclassified",
                                         row.get("market") or "unclassified"))
    history = {}
    for asset, changes in staged.items():
        times, classes = [], []
        previous_time = None
        previous_class = None
        for when, sector, market in sorted(changes):
            current = (sector, market)
            if when == previous_time and current != previous_class:
                raise ValueError(f"Conflicting historical classifications for {asset}")
            previous_time, previous_class = when, current
            if not classes or classes[-1] != current:
                times.append(when)
                classes.append(current)
        history[asset] = times, classes
    return history


def _finish(bucket):
    return {**{k: float(v) if isinstance(v, Decimal) else v for k, v in bucket.items()},
            "net_before_capital_tax": float(_net(bucket))}


def account_contributions(journal, tape, sample_meta, metrics):
    """Decompose the same terminal NAV using actual fills, rights and as-traded market marks."""
    start, stop = _stamp(metrics["first_decision"]), _stamp(metrics["end_at"])
    if start > stop:
        raise ValueError("Invalid account evaluation window")
    initial = D(str(metrics["initial_cash"]))
    account = Account(initial)
    events = defaultdict(list)
    assets = set()
    latest = start
    for event in journal:
        at = _stamp(event["at"])
        if not latest <= at <= stop:
            raise ValueError("Account journal falls outside the chronological replay window")
        latest = at
        events[at].append(event)
        if event["type"] == "order":
            assets.add(event["asset"])
    classes = _classification(sample_meta, assets)
    quotes, previous = defaultdict(list), {}
    for row in tape:
        asset = row["asset"]
        if asset not in assets or row.get("price") is None:
            continue
        at = _stamp(row["at"])
        if at > stop or row.get("price_basis") != "as_traded" or row.get("currency") != "USD":
            continue
        price = D(str(row["price"]))
        if not price.is_finite() or price <= 0:
            raise ValueError("Invalid mark supplied for attribution")
        if at < start:
            if asset not in previous or at >= previous[asset][0]:
                previous[asset] = at, price
        else:
            quotes[at].append((asset, price))

    securities, sectors, markets = {}, defaultdict(_bucket), defaultdict(_bucket)
    marks = {asset: value for asset, (_, value) in previous.items()}
    fallback_marks = set()

    def security(asset):
        if asset not in securities:
            securities[asset] = dict(**_bucket(), buy_notional=ZERO, sell_notional=ZERO, fills=0)
        return securities[asset]

    def add(asset, at, field, change):
        if not change:
            return
        times, history = classes.get(asset, ((), ()))
        index = bisect_right(times, at) - 1
        sector, market = history[index] if index >= 0 else ("unclassified", "unclassified")
        security(asset)[field] += change
        sectors[sector][field] += change
        markets[market][field] += change

    def quote(asset, at, value):
        quantity = account.positions.get(asset, ZERO)
        if quantity:
            add(asset, at, "holding_price_change", quantity * (value - marks[asset]))
        marks[asset] = value
        fallback_marks.discard(asset)

    for at in sorted(events.keys() | quotes.keys()):
        to_apply = events.get(at, ())
        # Ex-open actions apply to opening inventory before the post-split quote or trades.
        for event in to_apply:
            if event["type"] == "split" and account.apply(event):
                if event["asset"] in marks:
                    marks[event["asset"]] /= D(str(event["ratio"]))
        for asset, value in quotes.get(at, ()):
            quote(asset, at, value)
        for event in to_apply:
            kind = event["type"]
            if kind == "split":
                continue
            old_withholding = account.withholding
            old_slippage = account.slippage
            if not account.apply(event):
                continue
            if kind == "dividend_right":
                asset = event["asset"]
                tax = account.withholding - old_withholding
                add(asset, at, "gross_dividends", account.dividends[event["id"]] + tax)
                add(asset, at, "dividend_withholding", tax)
            elif kind == "fill":
                order = account.orders[event["order_id"]]
                asset = order.asset
                quantity, price = D(str(event["quantity"])), D(str(event["price"]))
                reference = D(str(event["reference_price"]))
                if asset not in marks:
                    # Own observed fill supplies a mark until an as-traded market quote arrives.
                    marks[asset] = reference
                    fallback_marks.add(asset)
                buy = order.side == "buy"
                row = security(asset)
                row["buy_notional" if buy else "sell_notional"] += quantity * price
                row["fills"] += 1
                add(asset, at, "fees", D(str(event["fee"])))
                add(asset, at, "slippage", account.slippage - old_slippage)
                signed = quantity if buy else -quantity
                add(asset, at, "execution_reference_change", signed * (marks[asset] - reference))
    for asset, row in securities.items():
        quantity = account.positions.get(asset, ZERO)
        if quantity and asset in fallback_marks:
            raise ValueError("Missing as-traded market mark for terminal holding: " + asset)
        row["terminal_shares"] = quantity
        row["terminal_market_value"] = quantity * marks[asset] if quantity else ZERO
        cashflow_pnl = (row["sell_notional"] - row["buy_notional"] + row["terminal_market_value"]
                        + row["gross_dividends"] - row["fees"] - row["dividend_withholding"])
        if abs(cashflow_pnl - _net(row)) > D("0.000001"):
            raise ValueError(f"Security cash flows do not reconcile for {asset}")
    terminal = account.snapshot(marks)
    capital_tax = terminal["capital_tax"]
    before_tax = sum((_net(row) for row in securities.values()), ZERO)
    change = before_tax - capital_tax
    observed = D(str(metrics["nav_after_tax"])) - initial
    residual = change - observed
    toler = max(D("0.000001"), abs(terminal["nav_after_tax"]) * D("1e-12"))
    for field in ("nav_after_tax", "nav_after_cost", "nav_gross", "capital_tax", "fees", "slippage", "withholding"):
        if field in metrics and abs(terminal[field] - D(str(metrics[field]))) > toler:
            raise ValueError("Attribution replay disagrees with the saved account metric: " + field)
    if (abs(residual) > toler or abs(change - (terminal["nav_after_tax"] - initial)) > toler or
            any(abs(before_tax - sum((_net(r) for r in group.values()), ZERO)) > toler
                for group in (sectors, markets))):
        raise ValueError("Account attribution did not reconcile")
    annual = {str(year): {"realized_pnl": float(value)} for year, value in account.realized_by_year.items()}
    # The ledger applies its annual tax rule to the positive part of each year's realized result.
    # Allocate its already computed total across those taxable gains; negative years receive zero.
    taxable = sum((max(ZERO, v) for v in account.realized_by_year.values()), ZERO)
    for year, value in account.realized_by_year.items():
        annual[str(year)]["capital_tax"] = float(capital_tax * max(ZERO, value) / taxable if taxable else ZERO)
    return {
        "by_security": {k: _finish(v) for k, v in sorted(securities.items())},
        "by_sector": {k: _finish(v) for k, v in sorted(sectors.items())},
        "by_market": {k: _finish(v) for k, v in sorted(markets.items())},
        "annual_realized_gain_tax": annual,
        "reconciliation": {"initial_cash": float(initial), "net_before_capital_tax": float(before_tax),
                           "account_capital_tax": float(capital_tax), "nav_change_after_tax": float(change),
                           "reported_nav_change_after_tax": float(observed), "residual": float(residual)},
        "scope": {"currency": "USD", "sector_assignment": "classification known at each marking or ledger event",
                  "market_industry_factor_attribution": "requires matched benchmark returns and historical exposures",
                  "terminal_stale_assets": metrics.get("terminal_stale_assets", [])},
    }
