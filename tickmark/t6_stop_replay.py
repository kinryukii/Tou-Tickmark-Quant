"""Five-session T6 emergency sell replay on independently admitted event and quote evidence."""
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from itertools import groupby

from . import account
from .t6_execution import Quote, clock, side_quote, take
from .t6_samples import HORIZON


VERSION = "t6-five-session-stop-replay-v1"


@dataclass(frozen=True, slots=True)
class StopSession:
    date: str
    open_at: str | datetime
    close_at: str | datetime
    split_ratio: str | float | Decimal | None
    split_available_at: str | datetime | None
    trigger_complete: bool
    quotes_complete: bool


@dataclass(frozen=True, slots=True)
class PriceEvent:
    source: str
    price: str | float | Decimal
    observed_at: str | datetime
    available_at: str | datetime


@dataclass(frozen=True, slots=True)
class _Session:
    day: str
    start: datetime
    end: datetime
    ratio: Decimal | None
    ratio_at: datetime | None
    trigger_complete: bool
    quotes_complete: bool
    events: tuple[tuple[datetime, datetime, str, Decimal], ...]
    quotes: tuple[Quote, ...]


def _events(rows, start, end, ratio_at):
    result = []
    delayed = False
    for row in rows:
        if row.source not in ("official_open", "regular_trade"):
            raise ValueError("A stop trigger requires a certified official open or regular-session trade")
        observed = clock(row.observed_at)
        available = clock(row.available_at)
        if not start <= observed < end or observed > available:
            raise ValueError("Stop price observation or receipt clock is invalid for its session")
        known = max(available, ratio_at) if ratio_at is not None else end
        if known >= end:
            delayed = True
            continue
        result.append((known, observed, row.source, account.positive(row.price)))
    return tuple(sorted(result)), delayed


def _sessions(sessions, events, quotes, decision_at):
    if len(sessions) != HORIZON:
        raise ValueError("A frozen stop requires exactly five subsequent normal sessions")
    previous_end = decision_at
    previous_date = None
    ratio, ratio_at = account.ONE, decision_at
    result = []
    for observed in sessions:
        day = date.fromisoformat(observed.date)
        start = clock(observed.open_at)
        end = clock(observed.close_at)
        if previous_end >= start or start >= end or previous_date is not None and day <= previous_date:
            raise ValueError("Stop sessions must be distinct and ordered after the decision")
        previous_date, previous_end = day, end
        if (observed.split_ratio is None) != (observed.split_available_at is None):
            raise ValueError("A split bridge requires both a ratio and a publication timestamp")
        if ratio is None or observed.split_ratio is None:
            ratio = ratio_at = None
        else:
            ratio *= account.positive(observed.split_ratio)
            ratio_at = max(ratio_at, clock(observed.split_available_at))
        prices, delayed = _events(events.get(observed.date, ()), start, end, ratio_at)
        book = tuple(sorted(quotes.get(observed.date, ()), key=lambda row: (row.available_at, row.observed_at)))
        if any(not start <= row.observed_at < end for row in book):
            raise ValueError("Stop quote observation is outside its regular session")
        result.append(_Session(observed.date, start, end, ratio, ratio_at,
                               not delayed and observed.trigger_complete, observed.quotes_complete, prices, book))
    return result


def _trigger(sessions, line):
    prior_complete = True
    for i, session in enumerate(sessions):
        complete = session.trigger_complete and session.ratio_at is not None and session.ratio_at < session.end
        for known, observed, source, price in session.events:
            if price * session.ratio <= line:
                return (i, known, observed, source, price), prior_complete and complete
        prior_complete &= complete
    return None, prior_complete


def _snapshots(quotes, start, end):
    """Yield the latest book at activation and then genuine updates in receive-time order."""
    latest = None
    activated = False
    for available, group in groupby(quotes, key=lambda row: row.available_at):
        if available >= end:
            break
        if available > start and not activated:
            activated = True
            if latest is not None:
                yield start, latest
        previous = latest
        for snapshot in group:
            if latest is None or snapshot.observed_at >= latest.observed_at:
                latest = snapshot
        if available >= start:
            activated = True
            if latest is not previous or available == start:
                yield available, latest
    if not activated and latest is not None:
        yield start, latest


def _execute(sessions, trigger, qty, limit, terms, expires):
    i, confirmed, *_ = trigger
    start = confirmed + terms.latency
    remaining = qty
    fills, first_bid = [], None
    complete = True
    for session in sessions[i:]:
        end = min(expires, session.end)
        if max(start, session.start) >= end:
            continue
        if session.ratio_at is None or session.ratio_at >= end:
            complete = False
            continue
        complete &= session.quotes_complete
        active = max(start, session.start, session.ratio_at)
        used = {}
        for at, snapshot in _snapshots(session.quotes, active, end):
            level = side_quote(snapshot, at, terms.freshness, "bid")
            if level is None or (limit is not None and level.price * session.ratio < limit):
                continue
            evidence = {"at": at.isoformat(), "session": session.day, "price": level.price,
                        "liquidity_id": level.liquidity_id, "quote_observed_at": snapshot.observed_at.isoformat(),
                        "quote_available_at": snapshot.available_at.isoformat()}
            if first_bid is None:
                first_bid = {**evidence, "displayed_quantity": level.size}
            quantity, fee = take(level, remaining * session.ratio, used, terms)
            if quantity:
                reference_qty = quantity / session.ratio
                fills.append({**evidence, "quantity": quantity,
                              "reference_unit_quantity": reference_qty, "fee": fee})
                remaining = (remaining * session.ratio - quantity) / session.ratio
                if not remaining:
                    return first_bid, fills, remaining, complete
    return first_bid, fills, remaining, complete


def replay_stop_lines(*, decision_at, reference_price, line_prices, sessions, price_events, quotes,
                      initial_quantity, sell_quantity, terminal_price, terms, sell_expires_at=None,
                      sell_limit=None):
    """Return hold and candidate ledgers. Feed completeness must be certified before calling.

    Session events and previously normalized quotes are mappings keyed by regular-session date
    for one security. Line, limit, reference and plan quantities use the decision share unit.
    Event, quote and fifth-session terminal prices use their respective as-traded share units.
    The caller binds plan identity, source versions and the common terminal mark before replay.
    """
    decision = clock(decision_at)
    initial_qty, qty = account.positive(initial_quantity), account.positive(sell_quantity)
    if qty > initial_qty:
        raise ValueError("Frozen sell quantity exceeds the long position")
    reference = account.positive(reference_price)
    limit = account.positive(sell_limit) if sell_limit is not None else None
    path = _sessions(sessions, price_events, quotes, decision)
    expires = (min(clock(sell_expires_at), path[-1].end)
               if sell_expires_at is not None else path[-1].end)
    if expires <= path[0].start:
        raise ValueError("Frozen sell expires before the first regular session")
    initial = initial_qty * reference
    last_ratio = path[-1].ratio
    terminal = (account.positive(terminal_price) * last_ratio
                if terminal_price is not None and last_ratio is not None else None)
    hold = initial_qty * terminal if terminal is not None else None
    outcomes = {}
    executions = {}
    for name, price in line_prices.items():
        if price is None:
            outcomes[name] = {"status": "unquoted_line", "net_loss": None}
            continue
        line = account.positive(price)
        if line >= reference:
            raise ValueError("Frozen stop line must be below the reference price")
        trigger, complete = _trigger(path, line)
        if trigger is None:
            outcomes[name] = {"status": "no_trigger" if complete else "trigger_unknown", "trigger": None,
                              "line_price": line, "fills": [], "fees": account.ZERO,
                              "residual_position": initial_qty if complete else None,
                              "terminal_wealth": hold if complete else None,
                              "net_loss": account.ONE - hold / initial if complete and hold is not None else None}
            continue
        i, confirmed, observed, source, event_price = trigger
        session = path[i]
        trigger_info = {"session": session.day, "source": source,
                        "observed_at": observed.isoformat(), "confirmed_at": confirmed.isoformat(),
                        "price": event_price, "current_unit_line": line / session.ratio,
                        "open_gap_per_reference_share": line - event_price * session.ratio
                        if source == "official_open" else None}
        if not complete:
            outcomes[name] = {"status": "trigger_unknown", "line_price": line, "trigger": trigger_info,
                              "net_loss": None}
            continue
        if trigger not in executions:
            executions[trigger] = _execute(path, trigger, qty, limit, terms, expires)
        first_bid, fills, unsold, execution_known = executions[trigger]
        status = ("filled" if not unsold else "partial" if fills else "no_fill")
        if not execution_known:
            status = "execution_unknown"
        sold = qty - unsold
        fees = sum((fill["fee"] for fill in fills), account.ZERO)
        gross = sum((fill["price"] * fill["quantity"] for fill in fills), account.ZERO)
        residual = initial_qty - sold
        wealth = gross - fees + residual * terminal if execution_known and terminal is not None else None
        outcomes[name] = {
            "status": status, "line_price": line, "trigger": trigger_info,
            "first_bid": first_bid, "fills": fills, "fees": fees, "unfilled_sell_quantity": unsold,
            "residual_position": residual if execution_known else None, "terminal_wealth": wealth,
            "net_loss": account.ONE - wealth / initial if wealth is not None else None,
            "sell_rebound_cost": max(account.ZERO, sold * terminal - gross)
            if execution_known and terminal is not None else None,
        }
    return {"version": VERSION, "initial_wealth": initial, "terminal_price_in_reference_units": terminal, "hold": {
        "terminal_wealth": hold, "net_loss": account.ONE - hold / initial if hold is not None else None,
    }, "stops": outcomes}
