"""Replay frozen T3 scores on USD as-traded opens. Ordering uses absolute UTC time."""
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal as D

from .account import Account, COST_SCENARIOS, ONE, ZERO, BPS, lot_floor, number, positive, sleeve_budgets


def _utc(value):
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.utcoffset() is None:
        raise ValueError("account timestamps require an explicit timezone")
    return dt.astimezone(timezone.utc)


def _values(snapshot):
    return {k: float(v) for k, v in snapshot.items() if isinstance(v, D)}


def replay_scores(predictions, sample_meta, tape, *, initial_cash, scenario, passive=None, sector_neutral=False):
    """Equal USD sleeves among eligible positive scores; uncovered/negative securities target zero.

    Complete decision panels and the most recent known marks determine target shares. Subsequent
    opens price executions; market volume only limits fills. Residual orders expire at each window end;
    outstanding target shares can retry before the next signal. Settlements follow supplied clocks.
    """
    if passive not in (None, "SPY", "QQQ"):
        raise ValueError("unknown passive benchmark")
    costs = COST_SCENARIOS[scenario]
    ledger = Account(positive(initial_cash))
    split = defaultdict(list)
    bars = defaultdict(list)
    decisions = defaultdict(list)
    due = defaultdict(list)
    times = set()
    seen = set()
    ends = []
    for row in predictions:
        key = row["sample_id"]
        if key in seen:
            raise ValueError("duplicate account input sample")
        seen.add(key)
        if row["fold"] == 0 or not row.get("model_ready", True):
            continue
        decision, earliest, end = (_utc(row[k]) for k in ("decision_at", "available_at", "end_at"))
        if not decision < earliest <= end or end >= datetime(2026, 1, 1, tzinfo=timezone.utc):
            raise ValueError("invalid development account clock")
        asset = row["asset"]
        meta = sample_meta[key]
        eligible = meta["trade_eligible"]
        if sector_neutral and eligible and not meta.get("sector"):
            raise ValueError("sector-neutral allocation needs the effective sector of each eligible stock")
        if not isinstance(eligible, bool):
            raise ValueError("trade eligibility must be explicit")
        score = row.get("prediction")
        if score is not None and not D(str(score)).is_finite():
            raise ValueError("non-finite account score")
        decisions[decision].append(dict(sample_id=key, asset=asset, prediction=score,
                                        fold=row["fold"], decision_at=decision.isoformat(),
                                        eligible=eligible, sector=meta.get("sector"), earliest=earliest,
                                        missing_reason=row.get("missing_reason") or ""))
        ends.append(end)
    if seen != set(sample_meta):
        raise ValueError("prediction and frozen sample metadata coverage differ")
    if not decisions:
        raise ValueError("no non-warmup evaluation folds available")
    start, stop = min(decisions), max(ends)
    times.update(decisions)
    times.update(row["earliest"] for rows in decisions.values() for row in rows)
    times.update((start, stop))
    seen_bars = set()
    prior_marks, publications, split_history = {}, [], defaultdict(list)
    for bar in tape:
        at = _utc(bar["at"])
        if at <= stop and bar.get("price") is not None and bar["currency"] == "USD" and bar["price_basis"] == "as_traded":
            if not bar.get("known_at"):
                raise ValueError("quoted observations require an explicit known_at")
            known = _utc(bar["known_at"])
            if known < at:
                raise ValueError("quote publication precedes its observation")
            if known <= stop:
                publications.append((known, at, bar["asset"], positive(bar["price"])))
            ratio = positive(bar.get("split_ratio") or 1)
            if bar["kind"] == "open" and ratio != ONE:
                split_history[bar["asset"]].append((at, ratio))
        if at < start:
            asset = bar["asset"]
            if (bar.get("price") is not None and bar["currency"] == "USD" and
                    bar["price_basis"] == "as_traded" and
                    (asset not in prior_marks or at >= prior_marks[asset][0])):
                prior_marks[asset] = (at, positive(bar["price"]))
            continue
        if at > stop:
            continue
        asset, kind = bar["asset"], bar["kind"]
        if (at, asset, kind) in seen_bars or kind not in ("open", "close"):
            raise ValueError("duplicate or unknown tape event")
        seen_bars.add((at, asset, kind))
        if bar["currency"] != "USD" or bar["price_basis"] != "as_traded":
            raise ValueError("account tape needs USD as-traded prices")
        bars[at].append(bar)
        times.add(at)
        if kind != "open":
            continue
        settle = bar.get("settle_at")
        if settle:
            when = _utc(settle)
            if when < at:
                raise ValueError("settlement precedes execution")
            if when <= stop:
                times.add(when)
        ratio = positive(bar.get("split_ratio") or 1)
        dividend = number(bar.get("dividend_per_share") or 0)
        if ratio != ONE or dividend:
            if _utc(bar["ex_at"]) != at:
                raise ValueError("corporate action needs an explicit ex-open")
            pay = _utc(bar["pay_at"]) if dividend else None
            if pay is not None:
                if pay < at:
                    raise ValueError("payment precedes ex-date")
                if pay <= stop:
                    times.add(pay)
            split[at].append((asset, ratio, dividend, pay, bar))
    publications.sort()
    pub_index = 0
    published = {}
    factors = {}
    for asset, events in split_history.items():
        factor = ONE
        clocks, cumulative = [], []
        for event_at, ratio in sorted(events):
            factor *= ratio
            clocks.append(event_at)
            cumulative.append(factor)
        factors[asset] = (clocks, cumulative)

    def known_price(asset, when):
        if asset not in published:
            return None
        quote_at, price = published[asset]
        if asset not in factors:
            return price
        clocks, cumulative = factors[asset]
        quoted, current = bisect_right(clocks, quote_at), bisect_right(clocks, when)
        return price * (cumulative[quoted - 1] if quoted else ONE) / (cumulative[current - 1] if current else ONE)

    marks = {asset: price for asset, (_, price) in prior_marks.items()}
    mark_at = {asset: when for asset, (when, _) in prior_marks.items()}
    active = {}
    trace, curve, annotated = [], [], []
    reasons = Counter()
    seq = 0
    turnover = ZERO
    capacity_gap = ZERO
    missing_volume = 0
    peak = positive(initial_cash)
    drawdown = ZERO
    max_weight = ZERO
    stamped_events = []
    passive_started = False
    execution_confirmed_at = start
    scheduled = defaultdict(list)
    intended_orders = fills = 0
    slip_rate, fee_rate = (number(costs[k]) / BPS for k in ("slippage_bps", "fee_bps"))

    def next_id(prefix):
        nonlocal seq
        seq += 1
        return f"{prefix}-{seq}"

    def record(event):
        if event is not None:
            stamped_events.append(dict(event, at=at.isoformat()))

    def apply(kind, **fields):
        event = dict(id=next_id(kind), type=kind, **fields)
        ledger.apply(event)
        record(event)
        return event["id"]

    def note(intent, status, **extra):
        row = {k: intent.get(k) for k in ("sample_id", "asset", "prediction", "decision_at", "fold")}
        target = intent.get("quantity")
        row.update(at=at.isoformat(), target=None if target is None else float(target),
                   decision_reference_price=intent.get("decision_reference_price"),
                   decision_price_at=intent.get("decision_price_at"),
                   order_id=None, fill_id=None, execution_price=None, status=status)
        row.update(extra)
        trace.append(row)
        annotated.append(row)
        reasons[status] += 1

    def release():
        for kind, fields in due.pop(at, []):
            apply(kind, **fields)

    for at in sorted(times):
        annotated.clear()
        release()
        current_bars = bars[at]
        for asset, ratio, dividend, pay, bar in split[at]:
            owns_asset = ledger.positions.get(asset, ZERO) != ZERO
            if ratio != ONE:
                if owns_asset:
                    apply("split", asset=asset, ratio=str(ratio))
                if asset in marks:
                    marks[asset] /= ratio
                intent = active.get(asset)
                if intent and intent.get("quantity") is not None:
                    intent["quantity"] *= ratio
            if dividend and owns_asset:
                category = bar.get("dividend_category")
                tax_fields = {"category": category}
                if category != "us_ordinary_treaty":
                    if bar.get("withholding_rate") is None:
                        raise ValueError("missing dividend tax category/rate")
                    tax_fields["withholding_rate"] = str(bar["withholding_rate"])
                right = apply("dividend_right", asset=asset, per_share=str(dividend), **tax_fields)
                due[pay].append(("dividend_pay", {"right_id": right}))
        release()
        opened = {}
        for bar in current_bars:
            if bar.get("price") is None:
                continue
            marks[bar["asset"]] = positive(bar["price"])
            mark_at[bar["asset"]] = at
            if bar["kind"] == "open":
                opened[bar["asset"]] = bar

        # The historical ledger records fills at the economic window. A strategy may use their effect
        # on positions and cash only when that window's execution evidence is available.
        decision_due = at in decisions and (not passive or not passive_started)
        if decision_due and at < execution_confirmed_at:
            active = {}
            for row in decisions[at]:
                note(row, "unconfirmed_execution_state", confirmed_at=execution_confirmed_at.isoformat())
        if decision_due and at >= execution_confirmed_at:
            while pub_index < len(publications) and publications[pub_index][0] <= at:
                _, observed, asset, value = publications[pub_index]
                if asset not in published or observed >= published[asset][0]:
                    published[asset] = (observed, value)
                pub_index += 1
            rows = sorted(decisions[at], key=lambda r: r["asset"])
            if len({r["asset"] for r in rows}) != len(rows):
                raise ValueError("multiple decisions for one asset in the same panel")
            first_exec = min(r["earliest"] for r in rows)
            if passive:
                rows = [dict(asset=passive, decision_at=at.isoformat(), earliest=first_exec,
                             prediction=None, eligible=True, sample_id=None, fold=rows[0]["fold"])]
                passive_started = True
            previous = active
            active = {}
            for intent in previous.values():
                if not intent.get("closed"):
                    note(intent, "superseded_unfilled" if intent.get("seen_open") else "no_execution_quote")
            present = {r["asset"] for r in rows}
            for asset, qty in sorted(ledger.positions.items()):
                if qty and asset not in present:
                    rows.append(dict(asset=asset, eligible=False, prediction=None, decision_at=at.isoformat(),
                                     earliest=first_exec, sample_id=None, fold=rows[0]["fold"],
                                     missing_reason="left_universe"))
            decision_marks = {asset: known_price(asset, at) for asset, qty in ledger.positions.items() if qty}
            nav = ledger.snapshot(decision_marks)["nav_after_tax"]
            tradable = [r for r in rows if r["eligible"]]
            scores = {r["asset"]: (1 if passive else r["prediction"]) for r in tradable}
            sectors = {r["asset"]: r["sector"] for r in tradable} if sector_neutral and not passive else None
            budgets = sleeve_budgets(scores, max(ZERO, nav), sectors)
            for r in rows:
                asset = r["asset"]
                budget = budgets.get(asset, ZERO)
                reference = known_price(asset, at)
                qty = lot_floor(budget / (reference * (ONE + slip_rate) * (ONE + fee_rate)), "0.000001") if budget and reference else ZERO
                intent = dict(r, quantity=qty, closed=False, seen_open=False,
                              decision_reference_price=float(reference) if reference else None,
                              decision_price_at=published[asset][0].isoformat() if reference else None)
                active[asset] = intent
                if qty != ledger.positions.get(asset, ZERO):
                    intended_orders += 1
                    scheduled[r["earliest"]].append(intent)
                if budget and reference is None:
                    intent["closed"] = True
                    note(intent, "missing_decision_reference")
                elif not budget:
                    if r.get("missing_reason") == "left_universe":
                        status = "left_universe"
                    elif not r["eligible"]:
                        status = "not_trade_eligible"
                    elif r["prediction"] is None:
                        status = "missing_score_cash"
                    else:
                        status = "nonpositive_score_cash"
                    note(intent, status)
                    if ledger.positions.get(asset, ZERO) == ZERO:
                        intent["closed"] = True

        for intent in scheduled.pop(at, []):
            if active.get(intent["asset"]) is intent and not intent["closed"] and intent["asset"] not in opened:
                note(intent, "missing_scheduled_open")
        executions = []
        for asset, bar in sorted(opened.items()):
            intent = active.get(asset)
            if not intent or intent["closed"] or at < intent["earliest"]:
                continue
            if at < execution_confirmed_at:
                note(intent, "unconfirmed_execution_state", confirmed_at=execution_confirmed_at.isoformat())
                continue
            intent["seen_open"] = True
            reference = marks[asset]
            delta = intent["quantity"] - ledger.positions.get(asset, ZERO)
            if not delta:
                intent["closed"] = True
                note(intent, "target_unchanged")
            else:
                executions.append((delta > ZERO, asset, intent, bar))
        # Opening-window capacity is an outcome. Reserve cash and commit every order before matching any of them.
        submitted = []
        for is_buy, asset, intent, bar in sorted(executions, key=lambda x: (x[0], x[1])):
            reference = marks[asset]
            limit = reference * (ONE + slip_rate if is_buy else ONE - slip_rate)
            quantity_before = ledger.positions.get(asset, ZERO)
            order = ledger.order_for_target(next_id("order"), asset, intent["quantity"], limit,
                                            fee_bps=costs["fee_bps"])
            if order is None:
                note(intent, "funding_or_lot_limit")
                continue
            record(order)
            submitted.append((is_buy, asset, intent, bar, reference, order, quantity_before))
        for is_buy, asset, intent, bar, reference, order, quantity_before in submitted:
            # A separately timed execution report can establish earlier availability than the daily tape.
            report_at = _utc(bar.get("fill_report_at") or bar["known_at"])
            if report_at < at:
                raise ValueError("execution report precedes its opening window")
            execution_confirmed_at = max(execution_confirmed_at, report_at)
            oid = order["id"]
            volume = bar.get("volume")
            fill = None
            if volume is None:
                missing_volume += 1
            else:
                fill = ledger.simulate_fill(next_id("fill"), oid, reference, volume, at.year,
                                            window_id=at.isoformat(), **costs)
            link = dict(order_id=oid, ordered_quantity=float(order["quantity"]), side=order["side"])
            if fill:
                fills += 1
                record(fill)
                quantity, price = D(fill["quantity"]), D(fill["price"])
                turnover += quantity * price
                link.update(fill_id=fill["id"], filled_quantity=float(quantity), execution_price=float(price),
                            reference_price=float(reference), fee=float(fill["fee"]))
                if not is_buy:
                    if not bar.get("settle_at"):
                        raise ValueError("sell requires observed or contracted settlement time")
                    due[_utc(bar["settle_at"])].append(("settle", {"fill_id": fill["id"]}))
            remaining = ledger.orders[oid].open_quantity
            if remaining:
                if volume is not None:
                    capacity_gap += remaining * reference
                apply("cancel_request", order_id=oid)
                apply("cancel_confirm", order_id=oid, final_filled=str(ledger.orders[oid].filled))
            intent["closed"] = ledger.positions.get(asset, ZERO) == intent["quantity"]
            missed = abs(intent["quantity"] - quantity_before) - D(order["quantity"])
            link.update(capacity_gap_quantity=float(remaining) if volume is not None else None,
                        funding_or_rounding_gap_quantity=float(missed))
            status = "filled" if intent["closed"] else ("partial" if fill else "unfilled")
            note(intent, "missing_execution_volume" if volume is None else status, **link)
        release()
        snap = ledger.snapshot(marks)
        nav = snap["nav_after_tax"]
        peak = max(peak, nav)
        drawdown = max(drawdown, (peak - nav) / peak)
        weights = [qty * marks[s] / nav for s, qty in ledger.positions.items() if qty and nav > 0]
        concentration = max(weights, default=ZERO)
        max_weight = max(max_weight, concentration)
        stale = [s for s, qty in ledger.positions.items() if qty and mark_at[s] < at]
        point = dict(at=at.isoformat(), **_values(snap), max_asset_weight=float(concentration),
                     stale_held_assets=sorted(stale))
        curve.append(point)
        for row in annotated:
            row["nav_after_tax"] = float(nav)
    for intent in active.values():
        if not intent.get("closed"):
            note(intent, "terminal_unfilled" if intent.get("seen_open") else "no_execution_quote")
            trace[-1]["nav_after_tax"] = float(nav)
    if Account.replay(initial_cash, stamped_events).snapshot(marks) != snap:
        raise RuntimeError("replayed event ledger differs at terminal marks")
    mean_nav = sum(float(p["nav_after_tax"]) for p in curve) / len(curve)
    # Last valuation on each UTC date avoids overweighting settlement timestamps in cash statistics.
    daily = {p["at"][:10]: p for p in curve}.values()
    cash_weights = [p["available_cash"] / p["nav_after_tax"] for p in daily if p["nav_after_tax"] > 0]
    issues = []
    if reasons["unconfirmed_execution_state"]:
        issues.append("unconfirmed_execution_state")
    if reasons["missing_decision_reference"]:
        issues.append("missing_decision_reference")
    if reasons["missing_scheduled_open"] or reasons["no_execution_quote"]:
        issues.append("missing_execution_quote")
    if missing_volume:
        issues.append("missing_execution_volume")
    if passive and not fills:
        issues.append("passive_no_fills")
    if curve[-1]["stale_held_assets"]:
        issues.append("missing_terminal_mark")
    if issues:
        evaluation_status = "not_evaluable"
    elif fills:
        evaluation_status = "evaluable"
    else:
        evaluation_status = "evaluable_unfilled" if intended_orders else "evaluable_cash"
    return dict(metrics=dict(**_values(snap), initial_cash=float(initial_cash),
                             evaluation_status=evaluation_status, evaluation_issues=issues,
                             intended_orders=intended_orders, trade_fill_count=fills,
                             max_drawdown=float(drawdown), turnover_notional=float(turnover),
                             turnover_ratio=float(turnover) / mean_nav if mean_nav > 0 else None,
                             max_concentration=float(max_weight),
                             mean_available_cash_fraction=sum(cash_weights) / len(cash_weights) if cash_weights else None,
                             capacity_shortfall_notional=float(capacity_gap), missing_volume_windows=missing_volume,
                             status_counts=dict(reasons), terminal_stale_assets=curve[-1]["stale_held_assets"],
                             first_decision=start.isoformat(), end_at=stop.isoformat(), replay_verified=True),
                trace=trace, journal=stamped_events, curve=curve)
