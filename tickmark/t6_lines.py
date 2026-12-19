"""Five-session long-position stop-loss and take-profit alerts from the frozen T6 baseline."""
from collections import defaultdict
from decimal import Decimal

from . import data, labels, pipeline, t6_roster, t6_samples, t6_vintage, t6_vintage_delivery as delivery
from .layout import safe_child


def _price_lines(reference, quantiles, unit_ratio):
    result = {}
    for field, side in (("stop_loss", "downside"), ("take_profit", "upside")):
        q = quantiles[side]
        reason = None
        price = None
        if reference is None:
            reason = "missing_reference"
        elif q is None:
            reason = "insufficient_mature_history"
        elif not (-1 <= q <= 0 if side == "downside" else q >= 0):
            raise ValueError("Invalid signed T6 quantile")
        elif q in (0, -1):
            reason = "no_distinct_positive_price"
        else:
            price = Decimal(str(reference)) * (1 + Decimal(str(q)))
            if unit_ratio is None:
                reason = "unverified_split_bridge"
        result[field] = {
            "return": q, "reference_unit_price": float(format(price, ".15g")) if price is not None else None,
            "price": float(format(price / unit_ratio, ".15g")) if price is not None and unit_ratio is not None else None,
            "reason": reason,
        }
    return result


def forecast(asset, day, sessions, prices, delivery_id):
    """Use only vintages visible by the decision. Future calendar dates define alert expiry."""
    days = sorted(sessions)
    i = days.index(day)
    clock = sessions[day][2]
    horizon = days[i+1:i+1+t6_samples.HORIZON]
    if len(horizon) != t6_samples.HORIZON:
        raise ValueError("Five scheduled sessions are required to define line validity")
    reference_index, ref = t6_vintage._reference(prices, asset, days, i, clock)

    def outcome(j):
        original_ref = t6_vintage._reference(prices, asset, days, j, sessions[days[j]][2])
        return t6_vintage._outcome(prices, asset, days, sessions, j, *original_ref)

    quantiles, _ = t6_vintage._baselines(outcome, i, clock)
    ratio = Decimal(1)
    bridge_sessions = days[reference_index+1:i+1] if ref is not None else []
    if ref is not None:
        for bridge_day in bridge_sessions:
            versions = prices.get((asset, bridge_day), ())
            latest = next((r for r in reversed(versions) if r["published_at"] <= clock), {})
            if latest.get("split_ratio") is None:
                ratio = None
                break
            ratio *= Decimal(str(latest["split_ratio"]))
    reference = ref["close"] if ref is not None else None
    return {
        "target": "T6", "method": "A_rolling_quantile", "asset": asset, "delivery_id": delivery_id,
        "decision_at": clock, "valid_sessions": horizon, "valid_from": sessions[horizon[0]][0],
        "valid_until": sessions[horizon[-1]][1], "price_basis": "as_traded_decision_session",
        "reference_session": days[reference_index] if ref is not None else None,
        "reference_close": reference, "reference_published_at": ref["published_at"] if ref else None,
        "pending_split_sessions": bridge_sessions if ratio is None else [],
        **_price_lines(reference, quantiles, ratio),
    }


def first_touch(lines, bars):
    """Evaluate frozen alerts on regular-session OHLC, keyed by session. Split ratios are per session."""
    stop = lines["stop_loss"]["price"]
    take = lines["take_profit"]["price"]
    ratio = Decimal(1)
    if lines.get("pending_split_sessions") and any(
            lines[side]["reference_unit_price"] is not None for side in ("stop_loss", "take_profit")):
        # Later corporate-action evidence can put the frozen lines and observed bars on one scale.
        # Do not backfill the decision's original as-traded quote.
        for day in lines["pending_split_sessions"]:
            split = bars.get(day, {}).get("split_ratio")
            if split is None:
                return {"event": "incomplete_split_history", "session": day}
            ratio *= Decimal(str(labels.positive(split)))
        stop = lines["stop_loss"]["reference_unit_price"]
        take = lines["take_profit"]["reference_unit_price"]
    if stop is None and take is None:
        return {"event": "no_active_lines", "session": None}
    stop = Decimal(str(stop)) if stop is not None else None
    take = Decimal(str(take)) if take is not None else None
    for day in lines["valid_sessions"]:
        bar = bars.get(day, {})
        if any(bar.get(k) is None for k in ("open", "low", "high", "split_ratio")):
            return {"event": "incomplete", "session": day}
        op, low, high, split = (Decimal(str(labels.positive(bar[k]))) for k in ("open", "low", "high", "split_ratio"))
        if not low <= op <= high:
            raise ValueError("Open outside daily high/low")
        ratio *= split
        if stop is not None and op * ratio <= stop:
            return {"event": "stop_loss", "session": day}
        if take is not None and op * ratio >= take:
            return {"event": "take_profit", "session": day}
        lower = stop is not None and low * ratio <= stop
        upper = take is not None and high * ratio >= take
        if lower or upper:
            event = "ambiguous_both" if lower and upper else ("stop_loss" if lower else "take_profit")
            return {"event": event, "session": day}
    return {"event": "expired", "session": None}


def _visible_prices(root, files, asset, day, clock, sessions, cutoff):
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    known = ds.field("published_at").cast(pa.timestamp("us", tz="UTC")) <= labels.timestamp(clock)
    selected = (ds.field("asset") == asset) & (ds.field("session").cast(pa.date32()) <=
                labels.timestamp(clock).date()) & known
    by_version = {}
    for key, item in files.items():
        if item["fields"] is not delivery.PRICE_FIELDS or item["first"] > day:
            continue
        folder, name = key if isinstance(key, tuple) else (delivery.DAILY, key)
        path = safe_child(root, "T6", folder, name)
        with path.open("rb") as stream:
            delivery._verified(stream, item)
            rows = pq.read_table(stream, columns=delivery.PRICE_FIELDS, filters=selected, use_threads=False)
        for row in rows.to_pylist():
            d = data._day(str(row["session"])[:10])
            pub = data._stamp(row["published_at"])
            if (row["asset"] != asset or not item["first"] <= d <= min(day, item["last"]) or pub > clock
                    or pub[:10] > item["last_knowledge_date"] or not row["basis_evidence"] or not row["source_revision"]):
                raise ValueError("Unexpected T6 price vintage for line calculation")
            quote = {k: row[k] for k in ("open", "high", "low", "close", "volume", "split_ratio")}
            quote["published_at"] = pub
            identity = (d, pub)
            if identity in by_version and quote != by_version[identity]:
                raise ValueError("Conflicting T6 price vintages")
            by_version[identity] = quote
    prices = defaultdict(list)
    for (d, _), quote in sorted(by_version.items()):
        prices[asset, d].append(quote)
    return t6_vintage._bounded_prices(prices, sessions, cutoff)


def command(asset, day):
    day = data._day(day)
    if day >= pipeline.CUTOFF:
        raise ValueError("T6 line lookup requires a development decision before the cutoff")
    root = pipeline.LAYOUT.data
    state, roster, files, _, _ = delivery._snapshot(root, pipeline.CUTOFF, expanded=True, earlier_roster=True)
    quarters = [part for part in roster["quarters"] if part["first"] <= day <= part["last"]]
    if len(quarters) != 1 or not state["daily_training_first_decision"] <= day <= state["last_decision"]:
        raise ValueError("Date outside the admitted T6 development delivery")
    sessions, members = t6_roster.read(root, {**roster, "quarters": quarters}, state["cutoff"])
    if day not in sessions or data._membership(members.get(asset, ()), day, sessions[day][2]) is None:
        raise ValueError("Not an admitted session and active 13F security")
    prices = _visible_prices(root, files, asset, day, sessions[day][2], sessions, state["cutoff"])
    return forecast(asset, day, sessions, prices, state["delivery_id"]), 0
