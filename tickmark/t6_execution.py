"""Shared execution evidence for T6 opening and stop-loss replays."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

from .account import BPS, ONE, ZERO, lot_floor, number, positive
from .methods import _utc as clock


@dataclass(frozen=True, slots=True)
class ExecutionTerms:
    freshness: timedelta
    latency: timedelta
    participation: Decimal
    fee_bps: Decimal
    lot: Decimal


def execution_terms(policy):
    participation = positive(policy["participation"])
    fee = number(policy["fee_bps"])
    if participation > ONE or fee >= BPS:
        raise ValueError("invalid T6 execution participation or fee")
    return ExecutionTerms(
        timedelta(seconds=float(positive(policy["freshness_seconds"]))),
        timedelta(seconds=float(number(policy["latency_seconds"]))),
        participation, fee, positive(policy["lot"]),
    )


@dataclass(frozen=True, slots=True)
class QuoteLevel:
    price: Decimal
    size: Decimal
    liquidity_id: str | None


@dataclass(frozen=True, slots=True)
class Quote:
    observed_at: datetime
    available_at: datetime
    state: str
    bid: QuoteLevel | None
    ask: QuoteLevel | None


def _level(row, side):
    price = row.get(side)
    size = number(row.get(f"{side}_size") or ZERO)
    liquidity_id = row.get(f"{side}_liquidity_id")
    if size and (price is None or not isinstance(liquidity_id, str) or not liquidity_id):
        raise ValueError("positive T6 displayed quantity requires a price and liquidity ID")
    return None if price is None else QuoteLevel(positive(price), size, liquidity_id)


def quote(row):
    """Decode a full book snapshot and its independently observed availability."""
    observed, available = (clock(row[field]) for field in ("observed_at", "available_at"))
    state = row["state"]
    if available < observed or state not in ("trading", "halted", "closed"):
        raise ValueError("invalid T6 quote clock or trading state")
    return Quote(observed, available, state, _level(row, "bid"), _level(row, "ask"))


def side_quote(snapshot, at, freshness, side):
    if (snapshot is None or snapshot.state != "trading" or snapshot.available_at > at
            or at - snapshot.observed_at > freshness):
        return None
    if snapshot.bid and snapshot.ask and snapshot.bid.price > snapshot.ask.price:
        return None
    level = getattr(snapshot, side)
    return level if level and level.size else None


def take(level, remaining, used, terms):
    """Bound each path's cumulative fills against the same displayed liquidity."""
    already = used.get(level.liquidity_id, ZERO)
    capacity = max(ZERO, level.size * terms.participation - already)
    filled = lot_floor(min(capacity, remaining), terms.lot)
    if filled:
        used[level.liquidity_id] = already + filled
    return filled, filled * level.price * terms.fee_bps / BPS
