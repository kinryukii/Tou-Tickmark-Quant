"""Read frozen development-only T8 account panels. Each calendar entry commits the
complete eligible action specifications independently of label/feature availability.
Only preflight metadata is examined before the caller registers a fit.
"""
import re
import sqlite3
import tempfile
from collections import deque
from contextlib import closing, contextmanager
from copy import deepcopy
from decimal import Decimal
from datetime import timedelta
from itertools import zip_longest
from pathlib import Path

from . import replay, storage, t7_position
from .account import Account, lot_floor, number as nonnegative
from .data import HARD_STOP, PARTITION_NAME, _day
from .labels import account_difference, number
from .layout import safe_child
from .t5_data import _id, _records, _time

MANIFEST = "tickmark-t8-delivery-v3.json"
LEGACY_MANIFEST = "tickmark-t8-delivery-v2.json"
FEATURE_VERSION = "t8-account-position-target-actions-v3"
LEGACY_FEATURE_VERSION = "t8-action-account-two-leg-pit-oof-v2"
LABEL_VERSION = "t8-fifth-next-close-action-minus-maintain-after-tax-usd-v2"
TARGETS = tuple("T" + str(i) for i in range(1, 8))
LEGACY_LABEL_VERSION = LABEL_VERSION
LEGACY_TARGETS = TARGETS
LEGACY_OUTPUTS = dict(T1="own_return", T2="industry_minus_parent", T3="daily_peer_relative",
               T4="immediate_minus_wait_bps", T5="hold_minus_sell_after_tax_usd",
               T6="downside_q10", T7="volume_q20_shares")
OUTPUTS = {**LEGACY_OUTPUTS, "T7": t7_position.SCHEMA}
SOURCES = ("calendar", "daily", "minute", "minute_clock", "minute_vintage", "account",
           "policy", "risk", "cost", "tax", "execution", "valuation", "action_space")
ROLES = ("t8_calendar", "t8_panels")
KINDS = ("maintain", "buy", "reduce", "hold", "switch")
DAILY = ("daily_return_1d", "daily_volatility_20d")
MINUTE = ("minute_return_30m", "minute_dollar_volume_30m")
POSITION = ("quantity", "cost_basis_usd", "pending_sell_qty", "pending_buy_qty")
ASSET_TARGETS = ("T1", "T2", "T3", "T5", "T6")
LEGACY_ASSET_TARGETS = (*ASSET_TARGETS, "T7")
LEG_FIELDS = ("t5_applicable", "reference_price_usd", *POSITION)
EXECUTION_FIELDS = (OUTPUTS["T4"], "t4_applicable")
MARKET = (*DAILY, *MINUTE, *(OUTPUTS[k] for k in ASSET_TARGETS), *LEG_FIELDS,
          "target_weight", "target_minus_committed_weight", *EXECUTION_FIELDS)
LEGACY_MARKET = (*DAILY, *MINUTE, *(LEGACY_OUTPUTS[k] for k in LEGACY_ASSET_TARGETS),
                 *LEG_FIELDS, *EXECUTION_FIELDS)
ACCOUNT_FEATURES = (tuple("is_" + k for k in KINDS) +
            ("buy_qty", "sell_qty", "is_etf", "cash_usd", "available_cash_usd",
             "reserved_cash_usd", "unsettled_cash_usd", "realized_ytd_usd"))
FEATURES = (ACCOUNT_FEATURES + ("target_cash_weight", "target_equity_weight")
            + tuple(leg + "_" + k for leg in ("primary", "other_sell") for k in MARKET))
LEGACY_FEATURES = ACCOUNT_FEATURES + tuple(leg + "_" + k for leg in ("primary", "other_sell") for k in LEGACY_MARKET)
REPLAY_VERSIONS = {"policy": "policy", "risk_version": "risk", "cost_version": "cost",
                   "tax_version": "tax", "execution_version": "execution", "valuation_version": "valuation"}
GRID = timedelta(minutes=30)


def _delivery(root, cutoff, *, legacy=False):
    if _day(cutoff) > HARD_STOP:
        raise ValueError("T8 cutoff exceeds the development boundary")
    m = storage.read(safe_child(root, LEGACY_MANIFEST if legacy else MANIFEST))
    if type(m["schema"]) is not int or m["schema"] != (2 if legacy else 3) or m["kind"] not in ("real", "synthetic"):
        raise ValueError("invalid T8 delivery schema or kind")
    if m["outputs"] != (LEGACY_OUTPUTS if legacy else OUTPUTS):
        raise ValueError("invalid T8 delivery declaration")
    _id(m["version"])
    if not legacy:
        release = m["position_release"]
        _id(release["delivery_id"])
        if release["variant"] not in t7_position.VARIANTS:
            raise ValueError("invalid T8 frozen T7 position variant")
        for key in t7_position.SOURCES:
            _id(release["sources"][key])
    for field, keys in (("sources", SOURCES), ("upstream", TARGETS)):
        for key in keys:
            _id(m[field][key])
    limit = min(_day(m["exclusive_cutoff"]), cutoff)
    parts = {role: [] for role in ROLES}
    seen = set()
    for p in m["partitions"]:
        role = p["role"]
        path = Path(p["path"])
        if (p["kind"] != m["kind"] or role not in parts or
                path.parts[:-1] != ("training-input", role) or path.suffix != ".jsonl"):
            raise ValueError("unexpected T8 partition provenance, role or path")
        bounds = tuple(_day(p[k]) for k in ("first", "last", "last_knowledge_date"))
        match = PARTITION_NAME.fullmatch(path.stem)
        if not match or match.groups() != bounds or not bounds[0] <= bounds[1] <= bounds[2] or path in seen:
            raise ValueError("invalid T8 physical partition bounds or duplicate path")
        seen.add(path)
        if bounds[0] >= limit:
            continue
        if bounds[2] >= limit:
            raise ValueError("physically split mixed-boundary T8 partition before reading")
        location = safe_child(root, *path.parts)
        if not re.fullmatch("[0-9a-f]{64}", p["sha256"]) or not location.is_file():
            raise ValueError("missing T8 partition or invalid digest")
        parts[role].append((p, location))
    if not all(parts.values()):
        raise ValueError("T8 requires both calendar and panel partitions")
    return m, parts, limit


def _position_receipt(project, scope, manifest, limit):
    expected_scope = "engineering" if manifest["kind"] == "synthetic" else "development"
    if project is None or scope != expected_scope:
        raise ValueError("T8 must bind its T7 position publication in the matching project scope")
    receipt = replay.position_receipt(project, scope, manifest["upstream"]["T7"], cutoff=limit)
    if receipt["delivery_id"] != manifest["position_release"]["delivery_id"]:
        raise ValueError("T8 position delivery differs from the original T7 publication")
    if not re.fullmatch("[0-9a-f]{64}", str(receipt.get("sha256"))):
        raise ValueError("invalid T7 position publication payload digest")
    return receipt


def preflight(root, *, cutoff=HARD_STOP, legacy=False, project=None, scope=None):
    """Inspect the manifest and file metadata, without opening any observation partition."""
    if _day(cutoff) > HARD_STOP:
        raise ValueError("T8 cutoff exceeds the development boundary")
    name = LEGACY_MANIFEST if legacy else MANIFEST
    result = dict(ready=False, cutoff=cutoff, status="waiting_for_t8_delivery", missing=[name])
    try:
        if not safe_child(root, name).is_file():
            return result
        manifest, parts, limit = _delivery(root, cutoff, legacy=legacy)
        pinned = {}
        if not legacy and (project is not None or manifest["kind"] == "real"):
            pinned["position_sha256"] = _position_receipt(project, scope, manifest, limit)["sha256"]
    except (OSError, TypeError, KeyError, ValueError) as exc:
        return {**result, "status": "invalid_t8_delivery", "missing": [str(exc)]}
    return dict(ready=True, cutoff=limit, kind=manifest["kind"], status="t8_manifest_ready",
                schema=manifest["schema"], version=manifest["version"], delivery_id=storage.digest(manifest), missing=[],
                sources=manifest["sources"], upstream=manifest["upstream"], partitions=sum(map(len, parts.values())), **pinned)


def _calendar(parts, source):
    # A six-session queue supplies the endpoint without a history-sized account index.
    window = deque()
    previous_day = ""
    for row, p in _records(parts):
        day = _day(row["session"])
        op, close = (_time(row[k], p) for k in ("open_at", "close_at"))
        if (row["source"] != source or day <= previous_day or op >= close or
                any(t.date().isoformat() != day or t.second or t.microsecond for t in (op, close))):
            raise ValueError("invalid or out-of-order T8 calendar")
        previous_day = day
        window.append((day, op, close, row["panels"], p))
        if len(window) < 6:
            continue
        first, first_open, first_close, entries, part = window.popleft()
        previous_key = None
        for entry in entries:
            decision = _time(entry["decision_at"], part)
            account = _id(entry["account_id"])
            key = (decision, account)
            if (not first_open + GRID <= decision < first_close or (decision - first_open) % GRID or
                    previous_key is not None and key <= previous_key or
                    not re.fullmatch("[0-9a-f]{64}", entry["actions_digest"])):
                raise ValueError("invalid T8 account decision or unordered action inventory")
            previous_key = key
            yield first, account, decision, entry["actions_digest"], first_open, close
    if any(entries for _, _, _, entries, _ in window):
        raise ValueError("incomplete five-session T8 account panel")


def _certificate(obj, field):
    content = {k: v for k, v in obj.items() if k != field}
    if obj[field] != storage.digest(content):
        raise ValueError("T8 replay evidence digest mismatch: " + field)


def _apply_events(account, events, p, earliest, latest):
    for event in events:
        # Fills use an ISO window ID or 'at'. Undated orders/cancels inherit the
        # enclosing clock and their original position in the ordered journal.
        observed = event.get("at") or (event.get("window_id") if event["type"] == "fill" else None)
        if observed is not None:
            clock = _time(observed, p)
            if not earliest <= clock <= latest or event.get("year", clock.year) != clock.year:
                raise ValueError("T8 ledger event outside its replay window or tax year")
            earliest = clock
        elif event["type"] == "fill":
            raise ValueError("T8 fill lacks a bounded execution timestamp")
        if not account.apply(event):
            raise ValueError("duplicate T8 account event")


def _state(state, p, decision, source):
    known = _time(state["known_at"], p, knowledge=True)
    if (known > decision or state["source"] != source or state["currency"] != "USD" or
            state["tax_year"] != decision.year):
        raise ValueError("invalid T8 account snapshot or tax year")
    _certificate(state, "snapshot_receipt")
    account = Account(state["initial_cash_usd"])
    first = known.replace(year=1, month=1, day=1)
    _apply_events(account, state["opening_events"], p, first, known)
    cash, available, reserved, unsettled = (nonnegative(state[k]) for k in
            ("cash_usd", "available_cash_usd", "reserved_cash_usd", "unsettled_cash_usd"))
    reserved_by_orders = sum(order.reserve for order in account.orders.values())
    if ((cash, available, reserved, unsettled) != (account.cash, account.available_cash, reserved_by_orders,
                                                   sum(account.receivables.values())) or
            Decimal(str(state["realized_ytd_usd"])) != account.realized_by_year.get(decision.year, 0)):
        raise ValueError("T8 account cash or tax state differs from its recorded events")
    if "capital_tax_usd" in state and nonnegative(state["capital_tax_usd"]) != account.capital_tax:
        raise ValueError("T8 capital tax mismatch against opening ledger")
    live_assets = {asset for asset, qty in account.positions.items() if qty}
    live_assets.update(order.asset for order in account.orders.values() if order.open_quantity)
    if not live_assets.issubset(state["holdings"]):
        raise ValueError("T8 account projection omitted a holding or working order")
    for asset, h in state["holdings"].items():
        _id(asset)
        qty, basis, selling, buying = (nonnegative(h[k]) for k in POSITION)
        expected = (account.positions.get(asset, 0), account.basis.get(asset, 0),
                    account.working(asset, "sell"), account.working(asset, "buy"))
        if (qty, basis, selling, buying) != expected:
            raise ValueError("T8 holding or pending quantity differs from recorded events")
    funds = [float(v) for v in (cash, available, reserved, unsettled, number(state["realized_ytd_usd"]))]
    return funds, known, account


def _forecast(forecast, target, subject, p, decision, m):
    trained = _time(forecast["train_labels_through"], p, knowledge=True)
    issued = _time(forecast["decision_at"], p)
    published = _time(forecast["available_at"], p, knowledge=True)
    if (forecast["subject"] != subject or forecast["run_id"] != m["upstream"][target] or
            forecast["output"] != m["outputs"][target] or type(forecast["fold"]) is not int or
            forecast["fold"] < 1 or not trained < issued <= published <= decision or
            (target in ("T4", "T5", "T7") and issued != decision)):
        raise ValueError("invalid T8 upstream OOF output, object, maturity or clock: " + target)
    return number(forecast["prediction"]), published


def _projection(asset, block, p, decision, op, m, state, state_id):
    sources = m["sources"]
    limit = block["limits"]
    known = _time(limit["known_at"], p, knowledge=True)
    caps = {k: nonnegative(limit[k]) for k in ("reference_price_usd", "buy_unit_reserve_usd",
                                                "risk_buy_qty", "risk_sell_qty", "capacity_qty")}
    if (known > decision or limit["risk_version"] != sources["risk"] or
            limit["execution_version"] != sources["execution"] or
            not 0 < caps["reference_price_usd"] <= caps["buy_unit_reserve_usd"]):
        raise ValueError("invalid T8 pre-trade cash, risk or capacity limits")
    clocks, values = [known], []
    reason = str(block.get("missing_reason") or "")
    incomplete = False
    for role, fields in (("daily", DAILY), ("minute", MINUTE)):
        projection = block.get(role)
        if projection is None:
            incomplete = True
            continue
        observed = _time(projection["end_at"], p)
        published = _time(projection["known_at"], p, knowledge=True)
        if (projection["asset"] != asset or projection["source"] != sources[role] or
                not observed <= published <= decision):
            raise ValueError("late or mismatched T8 " + role + " projection")
        if role == "daily" and observed.date() >= op.date():
            raise ValueError("T8 daily input is not from a completed prior session")
        if role == "minute":
            start = _time(projection["start_at"], p)
            if (observed - start != GRID or start < op or decision - observed >= GRID or
                    projection["clock_evidence"] != sources["minute_clock"] or
                    projection["vintage_evidence"] != sources["minute_vintage"]):
                raise ValueError("invalid bounded T8 minute window or clock evidence")
        values.extend((number(projection[fields[0]]), float(nonnegative(projection[fields[1]]))))
        clocks.append(published)
    held = nonnegative(state["holdings"].get(asset, {}).get("quantity", 0))
    subjects = (_id(block["market"]), _id(block["sector"]), asset, asset, asset, asset)
    rate = nonnegative(limit["participation"])
    asset_targets = LEGACY_ASSET_TARGETS if m["schema"] == 2 else ASSET_TARGETS
    if m["schema"] == 3:
        if caps["capacity_qty"] > nonnegative(limit["executable_volume_shares"]) * rate:
            raise ValueError("T8 capacity exceeds the execution source participation limit")
        caps["quantity_step"] = nonnegative(limit["quantity_step"])
        if not caps["quantity_step"]:
            raise ValueError("invalid T8 executable quantity step")
    if not 0 < rate <= 1 or not set(block["oof"]).issubset(asset_targets):
        raise ValueError("invalid T8 participation or inapplicable upstream output")
    for target, subject in zip(asset_targets, subjects):
        forecast = block["oof"].get(target)
        if target == "T5" and not held:
            if forecast is not None:
                raise ValueError("unheld asset has an inapplicable T5 forecast")
            values.append(0.)
            continue
        if forecast is None:
            incomplete = True
            continue
        value, published = _forecast(forecast, target, subject, p, decision, m)
        if target == "T5" and (forecast["account_id"] != state["account_id"] or
                forecast["state_id"] != state_id or nonnegative(forecast["quantity"]) != held):
            raise ValueError("T8 T5 OOF forecast does not reference the decision holding")
        if target == "T6" and value > 0:
            raise ValueError("T8 downside quantile must be nonpositive")
        if target == "T7" and caps["capacity_qty"] > nonnegative(forecast["prediction"]) * rate:
            raise ValueError("T8 capacity exceeds frozen T7 forecast times participation")
        values.append(value)
        clocks.append(published)
    values.append(int(bool(held)))
    if incomplete and not reason:
        raise ValueError("missing T8 feature projection without a coverage reason")
    values.append(float(caps["reference_price_usd"]))
    return values, caps, max(clocks), reason


def _committed_quantity(holding):
    return (nonnegative(holding.get("quantity", 0)) + nonnegative(holding.get("pending_buy_qty", 0))
            - nonnegative(holding.get("pending_sell_qty", 0)))


def target_leg_quantity(target_weight, nav, holding, price, side, fraction, step):
    """Quantity to move a fraction of the outstanding gap, rounded to a tradable lot."""
    gap = Decimal(str(target_weight)) * nav / price - _committed_quantity(holding)
    directed = gap if side == "buy" else -gap
    return lot_floor(max(Decimal(0), directed) * fraction, step)


def _action(spec, state, projections):
    kind, asset = spec["kind"], _id(spec["asset"])
    buying, selling = spec["buy_asset"], spec["sell_asset"]
    buy_qty, sell_qty = (nonnegative(spec[k]) for k in ("buy_qty", "sell_qty"))
    if kind not in KINDS or type(spec["is_etf"]) is not bool:
        raise ValueError("unknown T8 action or instrument class")
    for leg, qty, expected in ((buying, buy_qty, kind in ("buy", "switch")),
                               (selling, sell_qty, kind in ("reduce", "switch"))):
        if expected:
            _id(leg)
        if (expected and not qty) or (not expected and (qty or leg is not None)):
            raise ValueError("T8 action leg does not match its type")
    if (buying is not None and buying != asset or kind == "reduce" and selling != asset or
            kind == "switch" and buying == selling):
        raise ValueError("mismatched T8 action subjects")
    holdings = state["holdings"]
    if kind == "hold" and not nonnegative(holdings.get(asset, {}).get("quantity", 0)):
        raise ValueError("T8 hold requires a position")
    if buying:
        caps = projections[buying][1]
        if (buy_qty > min(caps["risk_buy_qty"], caps["capacity_qty"]) or
                buy_qty * caps["buy_unit_reserve_usd"] > nonnegative(state["available_cash_usd"])):
            raise ValueError("T8 buy exceeds available cash, capacity or risk bound")
    if selling:
        caps = projections[selling][1]
        held = holdings.get(selling, {})
        free = nonnegative(held.get("quantity", 0)) - nonnegative(held.get("pending_sell_qty", 0))
        if sell_qty > min(caps["risk_sell_qty"], caps["capacity_qty"], free):
            raise ValueError("T8 sell exceeds unlocked inventory, capacity or risk bound")
    return [int(kind == k) for k in KINDS] + [float(buy_qty), float(sell_qty), int(spec["is_etf"])]


def _replay(replay, spec, opening, state_id, decision, end, p, sources, prices, marked_at):
    _certificate(replay, "replay_receipt")
    if (replay["action_id"] != spec["action_id"] or replay["action_spec_digest"] != storage.digest(spec) or replay["account_state"] != state_id or replay["currency"] != "USD" or
            _time(replay["start_at"], p) != decision or _time(replay["end_at"], p) != end or
            any(replay[k] != sources[v] for k, v in REPLAY_VERSIONS.items())):
        raise ValueError("T8 action replay is not paired to its frozen state, clock or terms")
    published = _time(replay["available_at"], p, knowledge=True)
    if published < marked_at:
        raise ValueError("T8 label receipt precedes endpoint")
    terminal = deepcopy(opening)
    _apply_events(terminal, replay["events"], p, decision, end)
    order_ids = replay["current_order_ids"]
    new_orders = {e["id"]: e for e in replay["events"] if e["type"] == "order"}
    if not isinstance(order_ids, list) or len(set(order_ids)) != len(order_ids) or not set(order_ids) <= new_orders.keys():
        raise ValueError("T8 current order references are not unique replay events")
    legs = {(side, spec[side + "_asset"], nonnegative(spec[side + "_qty"])) for side in ("buy", "sell")
            if spec[side + "_asset"] is not None}
    actual = [(new_orders[i]["side"], new_orders[i]["asset"], nonnegative(new_orders[i]["quantity"])) for i in order_ids]
    if len(actual) != len(legs) or set(actual) != legs:
        raise ValueError("T8 replay orders differ from the frozen current action")
    if replay.get("terminal_prices", prices) != prices:
        raise ValueError("T8 paths must share the frozen terminal prices")
    if any(qty and asset not in prices for asset, qty in terminal.positions.items()):
        raise ValueError("missing common T8 terminal valuation for outstanding holdings")
    wealth = terminal.snapshot(prices)["nav_after_tax"]
    if Decimal(str(replay["nav_after_tax_usd"])) != wealth:
        raise ValueError("T8 supplied wealth differs from event-replayed after-tax wealth")
    return ({**replay, "target": "T8", "net_wealth": number(wealth)},
            published, _id(replay["replay_receipt"]))


def _panel(row, p, m, scheduled, delivery_id):
    day, expected_account, expected_decision, digest, op, end = scheduled
    state = row["state"]
    account_id = _id(state["account_id"])
    decision = _time(row["decision_at"], p)
    if (row["session"], account_id, decision) != (day, expected_account, expected_decision):
        raise ValueError("missing, duplicate or out-of-order T8 account panel")
    _time(end.isoformat(), p)
    specs = [item["spec"] for item in row["actions"]]
    ordered = sorted(specs, key=lambda s: _id(s["action_id"]))
    if storage.digest(ordered) != digest or len({s["action_id"] for s in specs}) != len(specs):
        raise ValueError("incomplete, changed or duplicate T8 action inventory")
    maintain = [s for s in specs if s["kind"] == "maintain"]
    if len(maintain) != 1:
        raise ValueError("T8 requires exactly one maintain action per account")
    state_id = storage.digest(state)
    panel_id = storage.digest([account_id, decision.isoformat()])
    funds, state_at, opening = _state(state, p, decision, m["sources"]["account"])
    projections = {asset: _projection(_id(asset), block, p, decision, op, m, state, state_id)
                   for asset, block in row["projections"].items()}
    legacy = m["schema"] == 2
    position, nav = None, None
    if not legacy:
        position = row.get("position_target")
        t7_position.validate_target(position, account_id=account_id, decision_at=decision.isoformat())
        release = m["position_release"]
        issued = _time(position.get("available_at", position["as_of"]), p, knowledge=True)
        expected_scope = "engineering" if m["kind"] == "synthetic" else "development"
        if issued > decision or position.get("scope", expected_scope) != expected_scope:
            raise ValueError("T8 position is unavailable at the decision or published in a different scope")
        if (position.get("run_id") != m["upstream"]["T7"] or position.get("method") not in t7_position.METHODS
                or any(position.get(key) != release[key] for key in ("delivery_id", "variant", "sources"))
                or position["variant"].split("_", 1)[1] != position["method"]):
            raise ValueError("T8 position differs from its frozen T7 release or variant")
        reference = {a: projection[1]["reference_price_usd"] for a, projection in projections.items()}
        if any(q and a not in reference for a, q in opening.positions.items()):
            raise ValueError("T8 requires decision-time marks for all holdings")
        nav = opening.snapshot(reference)["nav_after_tax"]
        if nav <= 0:
            raise ValueError("T8 target weights require a positive decision-time account value")
    required = {asset for s in specs for asset in (s["asset"], s["sell_asset"], s["buy_asset"]) if asset is not None}
    if not required.issubset(projections):
        raise ValueError("T8 action missing its point-in-time instrument projection")
    marks = row.get("terminal_marks")
    prices, marked_at = {}, end
    if marks is not None:
        marked_at = _time(marks["known_at"], p, knowledge=True)
        if (marks["valuation_version"] != m["sources"]["valuation"] or _time(marks["asof_at"], p) != end or
                marked_at < end):
            raise ValueError("invalid common T8 terminal valuation clock or version")
        prices = marks["prices"]
        if any(not nonnegative(price) for price in prices.values()):
            raise ValueError("common T8 terminal quotes must be positive")
    terms = (opening, state_id, decision, end, p, m["sources"], prices, marked_at)
    baseline = row["baseline"]
    comparison = _replay(baseline, maintain[0], *terms) if baseline is not None else None
    receipts = {comparison[2]} if comparison else set()
    for item in row["actions"]:
        spec, replay = item["spec"], item["replay"]
        action_id, asset, kind = spec["action_id"], spec["asset"], spec["kind"]
        prefix = _action(spec, state, projections)
        if not legacy and "target_fraction" in spec:
            fraction = nonnegative(spec["target_fraction"])
            if not 0 <= fraction <= 1 or (kind in ("maintain", "hold")) != (fraction == 0):
                raise ValueError("invalid T8 target adjustment fraction")
            for side in ("buy", "sell"):
                leg = spec[side + "_asset"]
                if leg:
                    caps = projections[leg][1]
                    expected = target_leg_quantity(position["asset_weights"].get(leg, 0), nav,
                                                   state["holdings"].get(leg, {}), caps["reference_price_usd"],
                                                   side, fraction, caps["quantity_step"])
                    if expected != nonnegative(spec[side + "_qty"]):
                        raise ValueError("T8 order size differs from its frozen target fraction")
        legs = [asset, spec["sell_asset"] if kind == "switch" else None]
        side_by_asset = {spec[side + "_asset"]: side for side in ("buy", "sell") if spec[side + "_asset"]}
        executions = item["execution_oof"]
        if not set(executions).issubset(side_by_asset.values()):
            raise ValueError("T8 execution OOF includes an inapplicable side")
        features, clocks, reasons = prefix + funds, [state_at], []
        if not legacy:
            features.extend((number(position["cash_weight"]), number(position["equity_weight"])))
            clocks.append(issued)
        for leg in legs:
            if leg is None:
                features.extend([0.] * len(LEGACY_MARKET if legacy else MARKET))
                continue
            values, caps, known, reason = projections[leg]
            holding = state["holdings"].get(leg, {})
            features.extend(values + [number(holding.get(k, 0)) for k in POSITION])
            if not legacy:
                target_weight = number(position["asset_weights"].get(leg, 0))
                committed = _committed_quantity(holding) * caps["reference_price_usd"] / nav
                features.extend((target_weight, target_weight - float(committed)))
            clocks.append(known)
            side = side_by_asset.get(leg)
            execution = executions.get(side)
            if not side:
                features.extend((0., 0))
            elif execution is None:
                reasons.append(_id(item.get("execution_missing_reason")))
            else:
                if (execution["side"] != side or execution["account_state"] != state_id or
                        nonnegative(execution["quantity"]) != nonnegative(spec[side + "_qty"])):
                    raise ValueError("T8 execution OOF does not match its order side, size or account")
                value, published = _forecast(execution, "T4", leg, p, decision, m)
                features.extend((value, 1))
                clocks.append(published)
            if reason:
                reasons.append(reason)
        label_reason = str(item.get("label_missing_reason") or "")
        if kind == "maintain" and replay != baseline:
            raise ValueError("T8 maintain and baseline receipts must be identical")
        alt = None
        if replay is not None:
            alt = comparison if kind == "maintain" else _replay(replay, spec, *terms)
            if kind != "maintain" and alt[2] in receipts:
                raise ValueError("T8 distinct action paths reused a replay receipt")
            receipts.add(alt[2])
        paired = comparison is not None and alt is not None
        if paired == bool(label_reason):
            raise ValueError("T8 replay availability and label coverage reason disagree")
        y = account_difference(alt[0], comparison[0]) if paired else None
        yield dict(sample_id=storage.digest([panel_id, action_id]), panel_id=panel_id, panel_size=len(specs),
                   account_id=account_id, account_state=state_id, action_id=action_id,
                   action_kind=kind, action_spec=spec, asset=asset, decision_at=decision.isoformat(),
                   available_at=decision.isoformat(), end_at=end.isoformat(), features_available_at=max(clocks).isoformat(),
                   label_available_at=max(alt[1], comparison[1]).isoformat() if paired else None,
                   features=None if reasons else features, y=y, missing_reason=", ".join(dict.fromkeys(reasons)),
                   label_missing_reason=label_reason, benchmark="maintain", simple_baseline=0.0, target="T8",
                   unit="USD", clock="regular_half_hour", horizon="fifth_following_session_close",
                   delivery_id=delivery_id, feature_version=LEGACY_FEATURE_VERSION if legacy else FEATURE_VERSION,
                   label_version=LABEL_VERSION)


@contextmanager
def _published_position_index(project, scope, manifest, cutoff, expected_sha256):
    """Index canonical row fingerprints only, after the publication passes the consumer cutoff."""
    if manifest["schema"] == 2 or (project is None and manifest["kind"] == "synthetic"):
        yield None
        return
    receipt = _position_receipt(project, scope, manifest, cutoff)
    if expected_sha256 is not None and receipt["sha256"] != expected_sha256:
        raise ValueError("T7 position publication changed since T8 preflight")
    scratch = project.path("training", scope, "t8", "scratch")
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="t7-position-", dir=scratch) as folder:
        with closing(sqlite3.connect(Path(folder) / "source.sqlite3")) as db:
            db.execute("CREATE TABLE published (digest BLOB PRIMARY KEY) WITHOUT ROWID")
            targets = replay.iter_position_targets(project, scope, manifest["upstream"]["T7"],
                                                   cutoff=cutoff, variant=manifest["position_release"]["variant"],
                                                   expected_sha256=receipt["sha256"])
            db.executemany("INSERT INTO published VALUES (?)",
                           ((bytes.fromhex(storage.digest(row)),) for row in targets))
            yield db


def iter_t8(root, *, cutoff=HARD_STOP, delivery_id=None, legacy=False, project=None, scope=None, position_sha256=None):
    manifest, parts, limit = _delivery(root, cutoff, legacy=legacy)
    identity = storage.digest(manifest)
    if delivery_id is not None and identity != delivery_id:
        raise ValueError("T8 delivery changed after preflight")
    with _published_position_index(project, scope, manifest, limit, position_sha256) as published:
        schedule = _calendar(parts["t8_calendar"], manifest["sources"]["calendar"])
        count = 0
        for scheduled, record in zip_longest(schedule, _records(parts["t8_panels"])):
            if record is None:
                raise ValueError("missing frozen T8 account panels")
            if scheduled is None:
                raise ValueError("extra or duplicate T8 account panel")
            row, part = record
            if published is not None:
                digest = bytes.fromhex(storage.digest(row.get("position_target")))
                if published.execute("SELECT 1 FROM published WHERE digest=?", (digest,)).fetchone() is None:
                    raise ValueError("T8 position target differs from the original T7 publication")
            # Validate the full alternative set before exposing the first row.
            yield from list(_panel(row, part, manifest, scheduled, identity))
            count += 1
        if not count:
            raise ValueError("no eligible account decisions declared")
