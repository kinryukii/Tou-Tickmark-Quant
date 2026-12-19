"""Synthetic account panels and five-session counterfactuals for T8 engineering."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from . import replay, storage, t7_position, t8_data
from .account import Account, lot_floor

ACCEPTANCE_DAYS = 90
_ASSETS = ("AAA", "BBB", "ETF")
_CASH = Decimal("100000.00")
_FEE_BPS = "1"
_SLIP_BPS = "2"
_PARTICIPATION = Decimal("0.1")
_LOT = Decimal("0.000001")
_SESSION = timedelta(hours=6, minutes=30)
_HALF = timedelta(minutes=30)


def _sessions(count):
    op = datetime(2024, 1, 8, 9, 30, tzinfo=ZoneInfo("America/New_York"))
    sessions = []
    while len(sessions) < count:
        if op.weekday() < 5:
            sessions.append(op.astimezone(timezone.utc))
        op += timedelta(days=1)
    return sessions


def _price(asset, day):
    index = _ASSETS.index(asset)
    return Decimal((100, 52, 76)[index]) + Decimal((day * (index + 2) + 3 * index) % 17) / 4


def _place(account, key, asset, change, price):
    qty = account.positions.get(asset, 0) + account.working(asset, "buy") - account.working(asset, "sell")
    limit = price * (Decimal("1.001") if change > 0 else Decimal("0.999"))
    order = account.order_for_target(key, asset, qty + change, limit, fee_bps=_FEE_BPS)
    if order is None or Decimal(order["quantity"]) != abs(change):
        raise ValueError("synthetic order is infeasible")
    return order["id"]


def _fill(account, key, price, when):
    fill = account.simulate_fill(key + "-fill", key, price, 100000, when.year,
                                 participation=_PARTICIPATION, fee_bps=_FEE_BPS, slippage_bps=_SLIP_BPS,
                                 window_id=when.isoformat())
    if fill is None or account.orders[key].open_quantity:
        raise ValueError("synthetic order did not fully execute")


def _opening(day, sessions, sources):
    account = Account(_CASH)
    for asset, quantity in (("AAA", 360), ("BBB", 120)):
        price = _price(asset, day - 2)
        key = _place(account, "opening-buy-" + asset, asset, quantity, price)
        _fill(account, key, price, sessions[day - 2])
    price = _price("AAA", day - 1)
    _fill(account, _place(account, "last-sale", "AAA", -3, price), price, sessions[day - 1])
    # Both instructions predate the decision. Hold defers the standing exit.
    _place(account, "scheduled-exit", "AAA", -5, _price("AAA", day))
    _place(account, "pending-buy", "ETF", 1, _price("ETF", day))
    state = dict(account_id="synthetic-account", currency="USD", source=sources["account"],
                 known_at=sessions[day].isoformat(), initial_cash_usd=_CASH,
                 cash_usd=account.cash, available_cash_usd=account.available_cash,
                 reserved_cash_usd=account.orders["pending-buy"].reserve,
                 unsettled_cash_usd=sum(account.receivables.values()),
                 realized_ytd_usd=account.realized_by_year[sessions[day].year],
                 tax_year=sessions[day].year, capital_tax_usd=account.capital_tax,
                 opening_events=account.events)
    state["holdings"] = {
        asset: dict(quantity=account.positions.get(asset, 0), cost_basis_usd=account.basis.get(asset, 0),
                    pending_buy_qty=account.working(asset, "buy"), pending_sell_qty=account.working(asset, "sell"))
        for asset in _ASSETS
    }
    state["snapshot_receipt"] = storage.digest(state)
    return account, state


def _specs(day, opening, *, position=None, state=None):
    nav = opening.snapshot({a: _price(a, day) for a in _ASSETS})["nav_after_tax"]

    def spec(kind, asset, buy=None, sell=None, fraction=0):
        def quantity(leg, side):
            if position is not None and leg:
                return t8_data.target_leg_quantity(position["asset_weights"].get(leg, 0), nav,
                                                   state["holdings"].get(leg, {}), _price(leg, day), side,
                                                   Decimal(fraction) / 100, _LOT)
            return lot_floor(nav * Decimal(fraction) / 100 / _price(leg, day), _LOT) if leg else 0
        result = dict(action_id=f"{kind}-{asset}-{fraction}", kind=kind, asset=asset, buy_asset=buy,
                    sell_asset=sell, buy_qty=quantity(buy, "buy"), sell_qty=quantity(sell, "sell"), is_etf=asset == "ETF")
        if position is None:
            result["size_percent"] = fraction
        else:
            result["target_fraction"] = str(Decimal(fraction) / 100)
        return result
    specs = [spec("maintain", "AAA"), spec("hold", "AAA")]
    for pct in ((2, 4) if position is None else (50, 100)):
        specs.extend([spec("buy", "BBB", buy="BBB", fraction=pct), spec("buy", "ETF", buy="ETF", fraction=pct),
                      spec("reduce", "AAA", sell="AAA", fraction=pct),
                      spec("switch", "BBB", buy="BBB", sell="AAA", fraction=pct)])
    return specs


def _replay(spec, state, day, sessions, sources):
    account = Account.replay(_CASH, state["opening_events"])
    review = sessions[day] + _HALF
    if spec["kind"] == "hold":
        account.apply(dict(id="cancel-exit", type="cancel_request", order_id="scheduled-exit"))
        account.apply(dict(id="confirmed", type="cancel_confirm", order_id="scheduled-exit", final_filled="0"))
    else:
        _fill(account, "scheduled-exit", _price("AAA", day), review)
    _fill(account, "pending-buy", _price("ETF", day), review)
    for side, sign in (("sell", -1), ("buy", 1)):
        asset = spec[side + "_asset"]
        if asset:
            price = _price(asset, day)
            key = _place(account, "current-" + side, asset, sign * spec[side + "_qty"], price)
            _fill(account, key, price, review)
    for fill_id in sorted(account.receivables):
        account.apply(dict(id="settle-" + fill_id, type="settle", fill_id=fill_id,
                           at=sessions[day + 1].isoformat()))
    account.apply(dict(id="right", type="dividend_right", asset="AAA", per_share="0.12",
                       category="us_ordinary_treaty", at=sessions[day + 2].isoformat()))
    account.apply(dict(id="pay", type="dividend_pay", right_id="right", at=sessions[day + 3].isoformat()))
    end = sessions[day + 5] + _SESSION
    prices = {asset: _price(asset, day + 5) for asset in _ASSETS}
    for asset in _ASSETS:
        qty = account.positions.get(asset, 0)
        if qty:
            key = _place(account, "liquidate-" + asset, asset, -qty, prices[asset])
            _fill(account, key, prices[asset], end)
    snap = account.snapshot(prices)
    suffix = account.events[len(state["opening_events"]):]
    receipt = dict(action_id=spec["action_id"], account_state=storage.digest(state), start_at=review.isoformat(),
                   end_at=end.isoformat(), policy=sources["policy"], risk_version=sources["risk"],
                   cost_version=sources["cost"], tax_version=sources["tax"],
                   execution_version=sources["execution"], valuation_version=sources["valuation"], currency="USD",
                   available_at=(end + timedelta(minutes=1)).isoformat(), nav_after_tax_usd=snap["nav_after_tax"],
                   action_spec_digest=storage.digest(spec), events=suffix,
                   current_order_ids=["current-" + side for side in ("sell", "buy") if spec[side + "_asset"]])
    receipt["replay_receipt"] = storage.digest(receipt)
    return receipt


def _oof(target, subject, prediction, day, sessions, upstream, decision, *, legacy=False):
    return dict(run_id=upstream[target], output=(t8_data.LEGACY_OUTPUTS if legacy else t8_data.OUTPUTS)[target], subject=subject,
                fold=1 + (day - 2) // 20, prediction=prediction,
                train_labels_through=(sessions[day - 1] + _SESSION).isoformat(),
                decision_at=decision.isoformat(), available_at=(sessions[day] + _HALF).isoformat())


def _execution_oof(spec, state_id, day, sessions, upstream):
    by_leg = {}
    review = sessions[day] + _HALF
    for side in ("sell", "buy"):
        asset = spec[side + "_asset"]
        if asset:
            qty = spec[side + "_qty"]
            signal = (day + _ASSETS.index(asset)) % 9 - 4
            bps = (signal if side == "buy" else -signal) - float(qty) / 100
            record = _oof("T4", asset, bps, day, sessions, upstream, review)
            by_leg[side] = dict(record, side=side, quantity=qty, account_state=state_id)
    return by_leg


def _projection(asset, day, sessions, sources, upstream, state, state_id, *, legacy=False):
    op = sessions[day]
    review = op + _HALF
    prior = sessions[day - 1] + _SESSION
    index = _ASSETS.index(asset)
    market, sector = "MARKET", ("SOFTWARE", "INDUSTRIAL", "BROAD")[index]
    oof = {}
    quantity = state["holdings"][asset]["quantity"]
    for ordinal, target in enumerate(upstream, start=1):
        if target == "T4" or (target == "T7" and not legacy) or (target == "T5" and not quantity):
            continue
        subject = market if target == "T1" else sector if target == "T2" else asset
        signal = (day * ordinal + (0 if target == "T1" else index)) % 13
        prediction = (signal - 6) / 100
        if target == "T3" and not legacy:
            prediction = (signal + 1) / 100
        elif target == "T5":
            prediction = (signal - 6) * float(quantity) / 10
        elif target == "T6":
            prediction = -(signal + 1) / 100
        elif target == "T7":
            prediction = 1000 + 10 * signal
        decision = review if target in ("T5", "T7") else op
        oof[target] = _oof(target, subject, prediction, day, sessions, upstream, decision, legacy=legacy)
        if target == "T5":
            oof[target].update(account_id=state["account_id"], state_id=state_id, quantity=quantity)
    daily = dict(asset=asset, source=sources["daily"], end_at=prior.isoformat(),
                 known_at=(prior + timedelta(minutes=1)).isoformat(),
                 daily_return_1d=float(_price(asset, day - 1) / _price(asset, day - 2) - 1),
                 daily_volatility_20d=0.012 + index * 0.002)
    minute = dict(asset=asset, source=sources["minute"], start_at=op.isoformat(), end_at=review.isoformat(),
                  known_at=review.isoformat(), clock_evidence=sources["minute_clock"],
                  vintage_evidence=sources["minute_vintage"], minute_return_30m=((day + index) % 7 - 3) / 1000,
                  minute_dollar_volume_30m=1000000 + 1000 * ((day + index) % 19))
    price = _price(asset, day)
    limits = dict(known_at=review.isoformat(), risk_version=sources["risk"], execution_version=sources["execution"],
                  reference_price_usd=price, buy_unit_reserve_usd=price * Decimal("1.001") * Decimal("1.0001"),
                  risk_buy_qty=500, risk_sell_qty=500, participation=_PARTICIPATION)
    if legacy:
        limits.update(risk_buy_qty=200, risk_sell_qty=200, capacity_qty=_PARTICIPATION * oof["T7"]["prediction"])
    else:
        limits.update(executable_volume_shares=5000, quantity_step=_LOT, capacity_qty=500)
    return dict(market=market, sector=sector, daily=daily, minute=minute, oof=oof, limits=limits)


def _publish_positions(project, root, inputs, sources, variant, cutoff):
    """Exercise the real T7 producer under engineering and return unmodified publication rows."""
    first, last = inputs[0]["as_of"][:10], inputs[-1]["as_of"][:10]
    part = Path("training-input", t7_position.ROLE, f"{first}_{last}_{last}.jsonl")
    (root / part).parent.mkdir(parents=True, exist_ok=True)
    storage.write_lines(root / part, inputs)
    manifest = dict(schema=t7_position.SCHEMA, kind="synthetic", exclusive_cutoff=cutoff,
                    fixed_equity_budget=0.6, sources=sources, partitions=[dict(
                        path=part.as_posix(), first=first, last=last, last_knowledge_date=last,
                        sha256=storage.file_hash(root / part))])
    storage.write(root / t7_position.MANIFEST, manifest)
    delivery, parts, limit = t7_position._delivery(root, cutoff, "synthetic")
    receipt = t7_position._publish(project, "engineering", delivery, parts, limit)
    targets = replay.iter_position_targets(project, "engineering", receipt["run_id"], cutoff=cutoff, variant=variant)
    return receipt, {(row["account_id"], row["as_of"]): row for row in targets}


def write_fixture(root, *, count=ACCEPTANCE_DAYS, mutate=None, calendar_mutate=None, legacy=False, project=None):
    """Write a frozen synthetic delivery to the caller's checked engineering staging root."""
    if type(count) is not int or not 1 <= count <= 240:
        raise ValueError("synthetic fixture requires 1 to 240 decision dates")
    root = Path(root)
    version = 2 if legacy else 3
    sources = {role: f"synthetic-t8-{role}-v{version}" for role in t8_data.SOURCES}
    upstream = {f"T{i}": f"synthetic-t{i}-oof-v{version}" for i in range(1, 8)}
    release = dict(delivery_id="synthetic-t7-position-input", variant="dynamic_equal",
                   sources={key: f"synthetic-position-{key}" for key in t7_position.SOURCES})
    if not legacy:
        upstream["T7"] = "synthetic-t7-position-run"
    sessions = _sessions(count + 7)
    calendar = [dict(session=op.date().isoformat(), open_at=op.isoformat(), close_at=(op + _SESSION).isoformat(),
                     source=sources["calendar"], panels=[]) for op in sessions]
    panels, position_inputs = [], []
    cutoff = "2025-01-01"
    for day in range(2, count + 2):
        account, state = _opening(day, sessions, sources)
        state_id = storage.digest(state)
        projections = {a: _projection(a, day, sessions, sources, upstream, state, state_id, legacy=legacy)
                       for a in _ASSETS}
        target = None
        if not legacy:
            at = sessions[day] + _HALF
            scores = {a: block["oof"]["T3"]["prediction"] for a, block in projections.items()}
            budget = 0.54 + 0.03 * (day % 3)
            sectors = {a: block["sector"] for a, block in projections.items()}
            position_inputs.append(dict(account_id=state["account_id"], as_of=at.isoformat(),
                                        available_at=at.isoformat(), equity_budget=budget, scores=scores, sectors=sectors))
            target = t7_position.make_target(state["account_id"], at.isoformat(), scores,
                                             equity_budget=budget, sectors=sectors)
            target.update(release, run_id=upstream["T7"], scope="engineering", available_at=target["as_of"])
        specs = _specs(day, account, position=target, state=state)
        actions = [dict(spec=spec, execution_oof=_execution_oof(spec, state_id, day, sessions, upstream),
                        replay=_replay(spec, state, day, sessions, sources)) for spec in specs]
        review = (sessions[day] + _HALF).isoformat()
        calendar[day]["panels"].append(dict(account_id=state["account_id"], decision_at=review,
                                            actions_digest=storage.digest(sorted(specs, key=lambda s: s["action_id"]))))
        panels.append(dict(session=calendar[day]["session"], decision_at=review, state=state, actions=actions,
                           baseline=actions[0]["replay"], projections=projections))
        if not legacy:
            panels[-1]["position_target"] = target
    if not legacy and project is not None:
        receipt, published = _publish_positions(project, root / "t7-input", position_inputs,
                                               release["sources"], release["variant"], cutoff)
        upstream["T7"] = receipt["run_id"]
        release["delivery_id"] = receipt["delivery_id"]
        for panel in panels:
            target = panel["position_target"]
            panel["position_target"] = published[target["account_id"], target["as_of"]]
    if mutate is not None:
        mutate(panels)
    if calendar_mutate is not None:
        calendar_mutate(calendar)
    first, last = calendar[0]["session"], calendar[-1]["session"]
    parts = []
    for role, records in (("t8_calendar", calendar), ("t8_panels", panels)):
        path = root / "training-input" / role / f"{first}_{last}_{last}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        storage.write_lines(path, records)
        parts.append(dict(role=role, path=path.relative_to(root).as_posix(), first=first, last=last,
                          last_knowledge_date=last, sha256=storage.file_hash(path), kind="synthetic"))
    manifest = dict(schema=version, kind="synthetic", version=f"fixture-t8-v{version}", exclusive_cutoff=cutoff,
                    sources=sources, upstream=upstream, outputs=dict(t8_data.LEGACY_OUTPUTS if legacy else t8_data.OUTPUTS), partitions=parts)
    if not legacy:
        manifest["position_release"] = release
    storage.write(root / (t8_data.LEGACY_MANIFEST if legacy else t8_data.MANIFEST), manifest)
    return manifest
