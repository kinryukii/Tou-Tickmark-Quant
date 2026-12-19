"""Paired T6 open-buy replay on one point-in-time order and quote stream."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from itertools import groupby

from .account import BPS, ZERO, lot_floor, number, positive
from .t6_execution import clock, execution_terms, quote, side_quote, take


VERSION = "t6-open-buy-itr-v1"
EVIDENCE_TYPES = ("t7_plan", "research_plan", "engineering")


def _iso(at):
    return at.isoformat() if at is not None else None


@dataclass(slots=True)
class _Path:
    start: datetime | None
    limit: Decimal | None
    remaining: Decimal
    filled_value: Decimal = ZERO
    fees: Decimal = ZERO
    submitted: datetime | None = None
    usage: dict = field(default_factory=dict)
    fills: list = field(default_factory=list)

    def fill(self, level, at, terms):
        if not level or (self.limit is not None and level.price > self.limit):
            return
        quantity, fee = take(level, self.remaining, self.usage, terms)
        if quantity:
            self.remaining -= quantity
            self.filled_value += quantity * level.price
            self.fees += fee
            self.fills.append({"at": _iso(at), "quantity": float(quantity), "price": float(level.price),
                               "fee": float(fee), "liquidity_id": level.liquidity_id})

    def report(self, quantity, reference, terminal, complete, latest_proved, t0):
        proved = complete or not self.remaining or (self.start is None and latest_proved)
        residual = self.remaining * (terminal - reference) if proved and reference and terminal else None
        cost = None if residual is None else float(BPS * (
            self.filled_value - (quantity - self.remaining) * reference + self.fees + residual
        ) / (quantity * reference))
        return {
            "start_at": _iso(self.start),
            "submitted_at": _iso(self.submitted),
            "wait_seconds": (self.start - t0).total_seconds() if self.start is not None else None,
            "known_fill_quantity": float(quantity - self.remaining),
            "remaining_quantity": float(self.remaining) if proved else None,
            "fill_complete_evidence": proved,
            "fill_fraction": float((quantity - self.remaining) / quantity) if proved else None,
            "fees": float(self.fees),
            "unfilled_opportunity": float(residual) if residual is not None else None,
            "renewed_rally_missed_amount": float(max(ZERO, residual)) if residual is not None else None,
            "cost_bps": cost,
            "fills": self.fills,
        }


def _quote_groups(quotes, start, stop, asset, session):
    def visible():
        previous = None
        for row in quotes:
            available = clock(row["available_at"])
            if previous is not None and available < previous:
                raise ValueError("T6 quote tape must be sorted by availability")
            if available > stop:
                break
            previous = available
            if available >= start:
                if (row["asset"], row["session"]) != (asset, session):
                    raise ValueError("T6 quote does not match order asset and session")
                yield quote(row)

    return groupby(visible(), key=lambda item: item.available_at)


def replay_open_buy(intent, opening, quotes, policy, *, close_price, covered_from, covered_through):
    """Replay I/T/R with one frozen quote, cost and quantity contract.

    The caller admits the order, open, close and tape under its study protocol.
    The quote stream consists of full snapshots in availability order. The coverage
    interval certifies continuous observation, including explicit halts and no updates.
    Liquidity IDs identify each side's displayed capacity across repeated snapshots.
    """
    asset, session = (intent[key] for key in ("asset", "session"))
    evidence = intent["evidence"]
    if evidence not in EVIDENCE_TYPES or (opening["asset"], opening["session"]) != (asset, session):
        raise ValueError("invalid T6 order evidence or mismatched official open")
    result = {"version": VERSION, "execution_policy": policy["version"], "evidence": evidence,
              "fill_evidence": "displayed_quote_replay",
              "asset": asset, "session": session, "order_id": intent["order_id"], "paths": {},
              "abnormal": opening.get("abnormal"), "t0": None, "reference": None,
              "immediate_minus_return_bps": None, "wait_minus_return_bps": None,
              "all_intent_increment_bps": None, "deadline_no_return": None}
    abnormal = result["abnormal"]
    if abnormal is not None and not isinstance(abnormal, bool):
        raise ValueError("T6 abnormal-open state must be true, false or unknown")
    if intent["side"] != "buy" or intent["kind"] != "ordinary":
        return {**result, "status": "not_ordinary_buy"}
    if opening.get("opened_at") is None or opening.get("available_at") is None:
        return {**result, "status": "official_open_unavailable", "all_intent_increment_bps": 0.0}

    opened, known = (clock(opening[key]) for key in ("opened_at", "available_at"))
    generated, earliest, latest, expiry, close = (
        clock(intent[key]) for key in ("generated_at", "earliest_at", "latest_start_at", "expires_at", "close_at")
    )
    withdrawn = clock(intent["withdrawn_at"]) if intent.get("withdrawn_at") is not None else None
    if not generated <= earliest <= latest <= expiry <= close or not opened <= known:
        raise ValueError("invalid T6 opening or order clock")
    if withdrawn is not None and not generated <= withdrawn <= close:
        raise ValueError("invalid T6 order withdrawal clock")
    t0 = max(known, earliest)
    result["t0"] = _iso(t0)
    if known >= close or t0 > latest or (withdrawn is not None and t0 >= withdrawn):
        return {**result, "status": "open_or_intent_inactive", "all_intent_increment_bps": 0.0}
    if max(generated, clock(intent.get("available_at", generated))) >= known:
        return {**result, "status": "intent_not_frozen_before_open", "all_intent_increment_bps": 0.0}
    if clock(intent["quantities_available_at"]) > t0:
        return {**result, "status": "controllable_balance_unknown"}

    quantity = positive(intent["quantity"]) - number(intent["auction_filled"]) - number(intent["uncontrollable"])
    if quantity < ZERO:
        raise ValueError("T6 order excludes more shares than were planned")
    result["controllable_quantity"] = float(quantity)
    if not quantity:
        return {**result, "status": "no_controllable_quantity", "all_intent_increment_bps": 0.0}
    order_type = intent["order_type"]
    if order_type not in ("market", "limit"):
        return {**result, "status": "original_order_type_unsupported", "all_intent_increment_bps": 0.0}
    if order_type == "limit" and intent.get("limit_price") is None:
        raise ValueError("T6 original limit order has no limit price")
    original_limit = positive(intent["limit_price"]) if intent.get("limit_price") is not None else None
    eligible = (abnormal is True and intent["allows_limit"] is True
                and intent["allows_partial_at_expiry"] is True)
    ceiling = positive(opening["release_price"]) if eligible else None
    result["release_price"] = float(ceiling) if ceiling is not None else None
    if not eligible:
        result["all_intent_increment_bps"] = 0.0
        if abnormal is True:
            result["fallback_reason"] = "order_disallows_limit_or_partial_expiry"
        else:
            result["fallback_reason"] = "threshold_unknown" if abnormal is None else "not_abnormal"

    terms = execution_terms(policy)
    if lot_floor(quantity, terms.lot) != quantity:
        raise ValueError("T6 controllable quantity is off lot")
    end = min(expiry, withdrawn) if withdrawn is not None else expiry
    start = clock(covered_from) if covered_from is not None else None
    through = clock(covered_through) if covered_through is not None else None
    terminal = positive(close_price) if close_price is not None else None
    if start is None or through is None or not start <= t0 <= through:
        return {**result, "status": "quote_coverage_missing_at_t0"}
    stop = min(end, through)

    paths = {"I": _Path(t0, original_limit, quantity),
             "T": _Path(min(t0 + timedelta(minutes=10), latest), original_limit, quantity)}
    if eligible:
        limit = min(ceiling, original_limit) if original_limit is not None else ceiling
        paths["R"] = _Path(None, limit, quantity)
    current = None
    reference = None
    initialized = False

    def at_event(at):
        ask = side_quote(current, at, terms.freshness, "ask")
        if eligible and paths["R"].start is None and ask and at <= latest and ask.price <= ceiling:
            if withdrawn is None or at < withdrawn:
                paths["R"].start = at
        if withdrawn is not None and at >= withdrawn:
            return
        for path in paths.values():
            if path.remaining and path.start is not None and path.start + terms.latency <= at:
                if path.submitted is None:
                    path.submitted = path.start + terms.latency
                path.fill(ask, at, terms)

    def due_after(previous, at, *, inclusive=False):
        times = {path.start + terms.latency for path in paths.values() if path.start is not None}
        for ready in sorted(times):
            if previous < ready and (ready < at or (inclusive and ready == at)):
                at_event(ready)

    def initialize():
        bid, ask = (side_quote(current, t0, terms.freshness, side) for side in ("bid", "ask"))
        at_event(t0)
        return (bid.price + ask.price) / 2 if bid and ask else None

    prior = t0
    for available, snapshots in _quote_groups(quotes, start, stop, asset, session):
        if available > t0:
            if not initialized:
                reference = initialize()
                initialized = True
            due_after(prior, available)
        for snapshot in snapshots:
            if snapshot.observed_at >= opened and (current is None or snapshot.observed_at >= current.observed_at):
                current = snapshot
        if available > t0:
            at_event(available)
            prior = available
    if not initialized:
        reference = initialize()
    due_after(prior, stop, inclusive=True)

    result["reference"] = float(reference) if reference is not None else None
    complete, latest_proved = through >= end, through >= min(latest, end)
    result["effective_expiry_at"] = _iso(end)
    result["terminal_price"] = float(terminal) if terminal is not None else None
    reports = {name: path.report(quantity, reference, terminal, complete, latest_proved, t0)
               for name, path in paths.items()}
    if eligible:
        released = paths["R"].start is not None
        result["deadline_no_return"] = not released if released or latest_proved else None
        result["release_at"] = _iso(paths["R"].start)
    else:
        reports["R"] = reports["I"]
    result["paths"] = reports
    if reference is None:
        status = "decision_reference_unavailable"
    elif terminal is None:
        status = "terminal_mark_unavailable"
    elif any(path["cost_bps"] is None for path in reports.values()):
        status = "execution_evidence_incomplete"
    elif eligible:
        status = "paired"
        result["immediate_minus_return_bps"] = reports["I"]["cost_bps"] - reports["R"]["cost_bps"]
        result["wait_minus_return_bps"] = reports["T"]["cost_bps"] - reports["R"]["cost_bps"]
        result["all_intent_increment_bps"] = result["immediate_minus_return_bps"]
    else:
        status = "original_execution_unmodified"
    return {**result, "status": status}
