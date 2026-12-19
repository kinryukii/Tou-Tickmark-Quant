"""T4 one-shot ordinary releases with current-minute inputs only."""
from datetime import date, datetime, timedelta, timezone
import math

from . import account, data, t4_tech_clock as clock, t4_v3_component as core

OPEN = "m4_scheduled_open_v1"
IMMEDIATE = "t4_open30_immediate_v1"
WAIT = "t4_open30_wait10_v1"
LAST = "t4_open30_last_v1"
GROUPED = "t4_open30_grouped_v1"
MODES = (IMMEDIATE, WAIT, LAST, GROUPED)
MINUTE = timedelta(minutes=1)
GATES = dict(min_orders=200, min_days=60, min_saving_bps=1., min_fill_delta=-.005)


def instant(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("T4 expects an explicit UTC offset")
    return result.astimezone(timezone.utc)


def session(opened, closed, cutoff):
    op, end = instant(opened), instant(closed)
    if (not op < end or op.date() != end.date() or end.date().isoformat() >= cutoff
            or cutoff > data.HARD_STOP or op.second or op.microsecond):
        raise ValueError("Invalid or out-of-scope session")
    clock.clocks(op.isoformat(), end.isoformat())
    return op, end


def memberships(record, funds, themes, sectors):
    """Return each applicable route once. A fund is never one of its own constituents."""
    name = record["industry_or_etf"]
    member, theme = record["member_mask"], record["theme_mask"]
    if not (type(member) is int and type(theme) is int
            and 0 <= member < 1 << len(funds) and 0 <= theme < 1 << len(themes)):
        raise ValueError("Invalid point-in-time membership mask")
    if name.startswith("etf_") or record["asset"] in funds:
        if name != "etf_" + record["asset"] or name[4:] not in funds or member or theme:
            raise ValueError("ETF instrument and constituent membership conflict")
        return (name,)
    groups = ["hold_" + symbol for i, symbol in enumerate(funds) if member & (1 << i)]
    if name == "XLK":
        groups.extend(key for i, key in enumerate(themes) if theme & (1 << i))
    if name in sectors:
        groups.append(name)
    return tuple(groups)


def strength(evidence):
    """Use the weakest paired saving, subject to all four coverage and fill guards."""
    gains, fills = evidence["savings_bps"], evidence["fill_deltas"]
    n, days = evidence["orders"], evidence["days"]
    if (type(n) is not int or type(days) is not int or not 0 <= days <= n or len(gains) != 4 or len(fills) != 4
            or not all(type(x) in (float, int) and math.isfinite(x) for x in (*gains, *fills))
            or any(abs(x) > 1 for x in fills)):
        raise ValueError("Malformed T4 paired evidence")
    if (n >= GATES["min_orders"] and days >= GATES["min_days"] and min(gains) >= GATES["min_saving_bps"]
            and min(fills) >= GATES["min_fill_delta"]):
        return min(gains)
    return None


def validate_candidate(row, day):
    if row["side"] not in ("buy", "sell") or not row["group"] or not row["method"]:
        raise ValueError("Unknown T4 group, method or direction")
    if (date.fromisoformat(row["through"]) >= date.fromisoformat(day) or
            date.fromisoformat(row["trained_through"]) >= date.fromisoformat(day)):
        raise ValueError("Current or future outcome used in T4 routing")
    if "triggers" in row or not isinstance(row.get("scores", {}), dict):
        raise ValueError("Minute decisions require separate visibility clocks")
    if "actions" in row or "policy" in row:
        raise ValueError("Stored T4 actions are retired")
    return strength(row)


def preference(row):
    """Rank candidates within the same specificity layer."""
    return -strength(row), -row["days"], -row["orders"], row.get("group", ""), row["method"]


def select(groups, side, quantity, day, candidates):
    """Prioritize more specific eligible models. Resolve overlapping funds without stacking orders."""
    if side not in ("buy", "sell") or day >= data.HARD_STOP or date.fromisoformat(day).isoformat() != day:
        raise ValueError("Invalid T4 side or day")
    qty = account.positive(quantity)
    if len(groups) != len(set(groups)):
        raise ValueError("Duplicate T4 route")
    seen, eligible = set(), []
    for row in candidates:
        if row["group"] not in groups or row["side"] != side or account.positive(row["quantity"]) != qty:
            continue
        key = row["group"], row["method"]
        if key in seen:
            raise ValueError("Ambiguous T4 candidate")
        seen.add(key)
        gain = validate_candidate(row, day)
        if gain is not None:
            group = row["group"]
            priority = (0 if group.startswith("asset_") else 1 if group.startswith(("hold_", "etf_"))
                        else 3 if group.isupper() else 2)
            eligible.append(((priority, *preference(row)), row))
    return min(eligible, key=lambda x: x[0])[1] if eligible else None


def schedule(mode, op, end, released, earliest, *, stress=False):
    """Compute opportunity times without reading any scores or quotes."""
    if mode not in MODES:
        raise ValueError("Unknown ordinary T4 timing rule")
    delay = clock.execution.STRESS_DELAY if stress else clock.execution.NORMAL_DELAY
    first = max(clock.FIRST, math.ceil((released - op) / MINUTE), math.ceil((earliest - op) / MINUTE) - delay)
    deadline = (end - op) // MINUTE - clock.BUFFER
    if first > deadline:
        return None
    check = deadline if mode == LAST else min(first + (10 if mode == WAIT else 0), deadline)
    return dict(mode=mode, op=op, first=first, delay=delay, deadline=deadline, next_at=op+check*MINUTE)


def consider(plan, at, side, quantity, inputs, *, runtime=None):
    """Consume the current published minute only. A withdrawal before the next check stops all reads."""
    if at != plan["next_at"]:
        raise ValueError("Off-clock T4 decision")
    op, first = plan["op"], plan["first"]
    stop = (at - op) // MINUTE
    method, group, reason = plan["mode"], None, "control"
    selection = {}
    if method == GROUPED and inputs.get("core_policy") == core.POLICY:
        result = core.check(plan, at, side, quantity, inputs, runtime)
        if result is None:
            plan["next_at"] += MINUTE
            return None
        method, group, reason, selection = result
    elif method == GROUPED:
        if "selected" not in plan:
            if instant(inputs["membership_at"]) > op + first * MINUTE:
                raise ValueError("T4 membership not yet published")
            plan["selected"] = select(inputs["groups"], side, quantity, op.date().isoformat(), inputs["candidates"])
        chosen = plan["selected"]
        if chosen is None:
            method, reason = IMMEDIATE, "no_supported_route"
        else:
            method, group = chosen["method"], chosen["group"]
            selection = {k: chosen[k] for k in ("source_id", "model_id", "fold_id", "through") if k in chosen}
            if stop == plan["deadline"]:
                reason = "deadline"
            else:
                row = chosen.get("scores", {}).get(str(stop))
                if row is None:
                    selection["missing_method"] = method
                    method, reason = IMMEDIATE, "missing_score"
                else:
                    if (type(row["last_bar"]) is not int or not -1 <= row["last_bar"] <= stop - clock.LAG
                            or instant(row["available_at"]) > at
                            or (row["last_bar"] >= 0 and instant(row["available_at"]) <
                                op + (row["last_bar"] + clock.LAG)*MINUTE)
                            or type(row["advantage_bps"]) not in (int, float) or not math.isfinite(row["advantage_bps"])):
                        raise ValueError("Unreleased or invalid minute advantage")
                    if row["advantage_bps"] < 0:
                        plan["next_at"] += MINUTE
                        return None
                    reason = "start_advantage"
    return dict(start=at+plan["delay"]*MINUTE, trigger_at=at.isoformat(),
                first_check=(op+first*MINUTE).isoformat(), group=group, method=method, timing_reason=reason,
                minutes_waited=stop-first, **selection)


def timing(mode, op, end, released, earliest, side, quantity, inputs, *, stress=False, runtime=None):
    """Single-order inspection using the same clock as the event consumer."""
    plan = schedule(mode, op, end, released, earliest, stress=stress)
    if plan is not None:
        while (decision := consider(plan, plan["next_at"], side, quantity, inputs, runtime=runtime)) is None:
            continue
        return decision
    return None


def estimate(term, side, quantity, at):
    """T4.1 is an estimate only. Keep fees, tax and the execution debit on the ledger."""
    if term is None:
        return None
    if instant(term["available_at"]) > at or term["side"] != side:
        raise ValueError("Late or incompatible execution estimate")
    if not account.positive(term["minimum"]) <= quantity <= account.positive(term["maximum"]):
        return None
    prob, fraction = (account.number(term[k]) for k in ("fill_probability", "fill_fraction"))
    if not fraction <= prob <= account.ONE:
        raise ValueError("Inconsistent fill probability and expected quantity")
    if {"full", "partial", "zero"} & term.keys():
        full, partial, zero = (account.number(term[k]) for k in ("full", "partial", "zero"))
        if full+partial != prob or prob+zero != account.ONE or full > fraction:
            raise ValueError("Inconsistent T4 outcome probabilities")
    if "expires_at" in term and instant(term["expires_at"]) < at:
        return None
    return account.number(term["total_cost_bps"])
