"""Build T5 holding projections and paired after-tax wealth from frozen ledger evidence."""
from collections import ChainMap
from copy import deepcopy
from datetime import timedelta
from decimal import Decimal
import hashlib
from zoneinfo import ZoneInfo

from . import storage
from .account import Account, BPS, ZERO, number, positive
from .data import HARD_STOP, _day, _stamp
from .labels import timestamp
from .t4_samples import _admitted
from .t5_data import fixed_exit_clock, label_contract


SIMPLE_COST_VERSION = "t5_moomoo_basic_linear_usd_v1"
SIMPLE_TAX_VERSION = "t5_average_basis_annual_net20_v1"
SIMPLE_FEE_BPS = "13.2"


def simple_accounting():
    """Frozen fields shared by the T5 seed account and both liquidation paths."""
    return dict(cost_version=SIMPLE_COST_VERSION, tax_version=SIMPLE_TAX_VERSION,
                fee_bps=SIMPLE_FEE_BPS, cash_rule="unremunerated_usd",
                capital_tax_rule="annual_net_realized_20pct")


def _time(value):
    return timestamp(_stamp(value))


def _evidence(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing frozen evidence identity")
    return value


def _known(record, at):
    published = _time(record["available_at"])
    if published < at:
        raise ValueError("publication before observation")
    _evidence(record["evidence"])
    return published


def confirmed_t3_events(journal, opening_quote, *, cutoff=HARD_STOP):
    """Attach confirmation clocks to a verified T3 journal using its original execution tape.

    opening_quote(asset, utc_datetime) must resolve the corresponding frozen open bar.
    Consume the economic event prefix in order. A review intersecting an unconfirmed
    economic event is unavailable until the prefix is confirmed. The journal does
    not specify a fixed-horizon exit rule.
    """
    if _day(cutoff) > HARD_STOP:
        raise ValueError("T3 event cutoff exceeds the development boundary")
    orders, sales, rights = {}, {}, {}
    prior_at = prefix_known = None
    for event in journal:
        at, kind = _time(event["at"]), event["type"]
        if at.date().isoformat() >= cutoff or (prior_at and at < prior_at):
            raise ValueError("T3 source event outside its chronological development interval")
        if at != prior_at:
            orders.clear()  # T3 closes or confirms its orders in the opening window.
        if kind in ("order", "split", "dividend_right"):
            bar = opening_quote(event["asset"], at)
            if (not bar or bar["asset"] != event["asset"] or _time(bar["at"]) != at or
                    (bar["kind"], bar["currency"], bar["price_basis"]) != ("open", "USD", "as_traded")):
                raise ValueError("T3 event lacks its original opening tape row")
            known = _time(bar["known_at"])
            if known < at:
                raise ValueError("T3 tape publication precedes opening")
            if kind == "order":
                report = _time(bar.get("fill_report_at") or bar["known_at"])
                if report < at:
                    raise ValueError("T3 fill confirmation precedes opening")
                orders[event["id"]] = (bar, report, event["side"])
                known = report
            elif _time(bar["ex_at"]) != at:
                raise ValueError("T3 corporate action does not match the ex-open")
            elif kind == "dividend_right":
                if positive(bar["dividend_per_share"]) != positive(event["per_share"]):
                    raise ValueError("T3 dividend differs from its original tape")
                rights[event["id"]] = (_time(bar["pay_at"]), known)
            elif positive(bar["split_ratio"]) != positive(event["ratio"]):
                raise ValueError("T3 split differs from its original tape")
        elif kind in ("fill", "cancel_request", "cancel_confirm"):
            bar, known, side = orders[event["order_id"]]
            if kind == "fill":
                if (_time(event["window_id"]) != at or positive(event["reference_price"]) != positive(bar["price"])
                        or number(event["market_volume"]) != number(bar["volume"])):
                    raise ValueError("T3 fill differs from its original opening window")
                if side == "sell":
                    sales[event["id"]] = (_time(bar["settle_at"]), max(known, _time(bar["known_at"])))
        elif kind in ("settle", "dividend_pay"):
            due, certificate = (sales.pop(event["fill_id"]) if kind == "settle"
                                else rights.pop(event["right_id"]))
            if due != at:
                raise ValueError("T3 settlement or dividend payment differs from its frozen clock")
            known = max(at, certificate)
        else:
            raise ValueError("unsupported T3 ledger event: " + str(kind))
        prior_at = at
        prefix_known = max(prefix_known or known, known)
        if prefix_known.date().isoformat() >= cutoff:
            raise ValueError("T3 event confirmation outside admitted source horizon")
        yield {**event, "known_at": prefix_known.isoformat()}


def replay_equal_t3(project, *, run_id, delivery_id, cutoff, tape, initial_cash, scope="development",
                    cost_version=SIMPLE_COST_VERSION):
    """Replay the registered T3 equal daily signals at the T5 research costs.

    tape supplies bounded as-traded opening/closing observations, their availability,
    opening volume, corporate actions and settlement clocks. A simulated journal is
    reusable by confirmed_t3_events and OpeningLedger without changing the strategy.
    """
    from . import methods, t5_oof

    limit = methods._utc(cutoff, cutoff=True)
    if _day(cutoff) > HARD_STOP:
        raise ValueError("T5 seed account crosses the development boundary")
    sources = t5_oof._sources(project, scope, {"T3": run_id}, {"T3": delivery_id}, limit, True, targets=("T3",))
    run, store, *_ = sources["T3"]

    def scores():
        for fold in methods.iter_evaluation_folds(run, result_store=store):
            for row in fold["predictions"]["equal"]:
                clock = _time(row["end_at"])
                if clock >= limit:
                    raise ValueError("T3 seed account prediction exceeds the fold horizon")
                yield row, {"sector": row["benchmark"], "trade_eligible": True}

    return replay_equal_opening_account(scores(), tape, cutoff=cutoff, initial_cash=initial_cash,
                                        cost_version=cost_version)


def replay_equal_opening_account(rows, tape, *, cutoff, initial_cash, cost_version=None):
    """Build the common account with an ordered, development-only execution tape."""
    from . import replay

    if _day(cutoff) > HARD_STOP:
        raise ValueError("T5 seed account crosses the development boundary")
    if cost_version not in (None, SIMPLE_COST_VERSION):
        raise ValueError("Unknown T5 opening cost version")
    sample_meta = {}
    opening = {}

    def predictions():
        for row, meta in rows:
            if _time(row["end_at"]).date().isoformat() >= cutoff:
                raise ValueError("T5 opening signal exceeds the development boundary")
            sample = row["sample_id"]
            if sample in sample_meta:
                raise ValueError("Duplicate T3 equal signal")
            sample_meta[sample] = meta
            yield row

    def admitted_tape():
        for row in tape:
            at = _time(row["at"])
            known = _time(row["known_at"])
            if not at <= known or known.date().isoformat() >= cutoff:
                raise ValueError("T5 opening tape exceeds the development boundary")
            for key in ("fill_report_at", "ex_at"):
                if row.get(key) and _time(row[key]).date().isoformat() >= cutoff:
                    raise ValueError("T5 execution or corporate action exceeds the development boundary")
            if row["kind"] == "open":
                key = row["asset"], at
                if key in opening:
                    raise ValueError("Duplicate T5 opening quote")
                opening[key] = row
            yield row

    result = replay.replay_scores(predictions(), sample_meta, admitted_tape(), initial_cash=initial_cash,
                                  scenario="normal",
                                  fee_bps_override=SIMPLE_FEE_BPS if cost_version is not None else None)
    if cost_version is not None:
        result.update(cost_version=cost_version, tax_version=SIMPLE_TAX_VERSION)
    return result, confirmed_t3_events(result["journal"], lambda asset, at: opening.get((asset, at)), cutoff=cutoff)


class OpeningLedger:
    """Increment an account from a frozen, chronologically ordered event source."""

    def __init__(self, account_id, initial_cash, source, *, cutoff=HARD_STOP, cost_version=None):
        if _day(cutoff) > HARD_STOP:
            raise ValueError("opening ledger exceeds development cutoff")
        self.account_id, self.source = _evidence(account_id), _evidence(source)
        if cost_version not in (None, SIMPLE_COST_VERSION):
            raise ValueError("Unknown T5 opening cost version")
        self.cost_version = cost_version
        self.cutoff = cutoff
        self.book = Account(initial_cash)
        self.as_of = self.last_event = None
        self._history = hashlib.sha256(storage.encode([account_id, str(self.book.cash), source]))
        if cost_version is not None:
            self._history.update(storage.encode([cost_version, SIMPLE_TAX_VERSION]))
        self._valid = True

    def advance(self, events, *, as_of):
        """Consume only new, confirmed events; reuse the accumulated ledger across reviews."""
        at = _time(as_of)
        if not self._valid or at.date().isoformat() >= self.cutoff or (self.as_of and at < self.as_of):
            raise ValueError("invalid opening ledger checkpoint")
        self._valid = False
        for event in events:
            observed, known = _time(event["at"]), _time(event["known_at"])
            if (not observed <= known <= at or (self.last_event and observed < self.last_event)
                    or (self.as_of and observed <= self.as_of)):
                raise ValueError("opening event outside its point-in-time checkpoint")
            if event["type"] == "fill" and event["year"] != observed.year:
                raise ValueError("fill tax year differs from execution year")
            if self.cost_version == SIMPLE_COST_VERSION:
                if event["type"] == "order" and number(event.get("fee_bps", 0)) != Decimal(SIMPLE_FEE_BPS):
                    raise ValueError("Opening order does not use the T5 research fee")
                if event["type"] == "fill":
                    gross = positive(event["quantity"]) * positive(event["price"])
                    if number(event["fee"]) != gross * Decimal(SIMPLE_FEE_BPS) / BPS:
                        raise ValueError("Opening fill does not use the T5 research fee")
            if not self.book.apply(event):
                raise ValueError("duplicate opening ledger event")
            self._history.update(b"\n" + storage.encode(event))
            self.last_event = observed
        self.as_of, self._valid = at, True
        return self

    def state(self, asset, fixed_exit, at):
        if not self._valid or self.as_of != at:
            raise ValueError("opening ledger is not confirmed for review")
        schedule = {"fixed_exit_at": fixed_exit.get("at")}
        if "baseline_missing_reason" in fixed_exit:
            schedule["baseline_missing_reason"] = fixed_exit["baseline_missing_reason"]
        clock = fixed_exit_clock(schedule)
        if clock is not None:
            if _time(fixed_exit["known_at"]) > at:
                raise ValueError("exit schedule is not confirmed for review")
            _evidence(fixed_exit["evidence"])
            schedule["fixed_exit_at"] = clock.isoformat()
        qty = positive(self.book.positions.get(asset, ZERO))
        return dict(account_id=self.account_id, asset=asset, currency="USD", source=self.source,
                    quantity=str(qty), cost_basis_usd=str(self.book.basis[asset]),
                    cash_usd=str(self.book.available_cash), tax_year=at.year,
                    realized_ytd_usd=str(self.book.realized_by_year.get(at.year, ZERO)),
                    known_at=at.isoformat(), **schedule,
                    snapshot_receipt=storage.digest([self._history.hexdigest(), at.isoformat(), fixed_exit]))


def _fork(book):
    # No live orders are admitted. Branches append private orders, fills and journal
    # entries. Closed orders and historical window usage can share read-only prefixes.
    return deepcopy(book, {id(data): ChainMap({}, data) for data in
                           (book.orders, book._journal, book._window_usage)})


def _sell(book, asset, at, quote, terms, prefix):
    order = book.order_for_target(prefix + "-order", asset, 0, terms["sell_floor"],
                                  fee_bps=terms["fee_bps"], precision=terms["precision"])
    if order is None:
        return None
    fill = book.simulate_fill(prefix + "-fill", order["id"], quote["price"], quote["volume"], at.year,
                              participation=terms["participation"], slippage_bps=terms["slippage_bps"],
                              fee_bps=terms["fee_bps"], precision=terms["precision"],
                              window_id=quote["window_id"])
    if fill is None or book.positions[asset] != ZERO:
        return None
    return fill


def _historical_quote(bar, asset, submit, source, cutoff):
    """Match the first post-submission bar; its volume is an execution outcome."""
    if bar is None or bar.get("published_at") is None:
        raise LookupError("missing_execution_minute_or_publication")
    if _time(bar["published_at"]).date().isoformat() >= cutoff:
        raise LookupError("label_immature_at_cutoff")
    stop = submit + timedelta(minutes=1)
    if (bar["asset"] != asset or str(bar["session"]) != submit.date().isoformat() or
            bar["source"] != source or _time(bar["start_at"]) != submit or _time(bar["end_at"]) != stop):
        raise ValueError("T5 historical sell requires the first post-submission minute")
    publication = _admitted(bar)
    if bar["status"] != "observed":
        raise LookupError("execution_minute_" + bar["status"])
    return dict(asset=asset, source=source, at=submit.isoformat(), capacity_through=stop.isoformat(),
                available_at=publication.isoformat(), settle_at=bar["settle_at"],
                window_id=submit.isoformat(), price=bar["open"], volume=bar["volume"],
                evidence=_evidence(bar["evidence"]))


def review_pair(opening, *, asset, decision_at, end_at, fixed_exit, sources, terms,
                now_quote, next_quote, events, marks, coverage, historical_replay=False):
    """Return state, paths, label_missing_reason for one frozen, common-holding review.

    Quotes certify executable volume observed through the execution instant, keyed
    by the same window ID as the opening account. Marks price remaining holdings at
    the common endpoint. Coverage attests the ordered corporate and settlement tape
    for (decision_at, end_at]. The caller supplies the calendar's next local session.
    """
    mode, label_version, _ = label_contract(historical_replay)
    start, deferred = _time(decision_at), _time(end_at)
    window = timedelta(minutes=int(historical_replay))
    end = deferred + window
    local = ZoneInfo("America/New_York")
    if (start >= deferred or end.date().isoformat() >= opening.cutoff or
            start.astimezone(local).time() != deferred.astimezone(local).time()):
        raise ValueError("invalid T5 paired review clocks")
    if opening.source != sources["account"] or any(
            terms[key] != sources[role] for key, role in
            (("policy", "policy"), ("cost_version", "cost"), ("tax_version", "tax"))):
        raise ValueError("paired account or frozen execution terms differ")
    if (opening.cost_version == SIMPLE_COST_VERSION or sources["cost"] == SIMPLE_COST_VERSION
            or sources["tax"] == SIMPLE_TAX_VERSION):
        if (opening.cost_version != SIMPLE_COST_VERSION or sources["cost"] != SIMPLE_COST_VERSION
                or sources["tax"] != SIMPLE_TAX_VERSION or number(terms["fee_bps"]) != Decimal(SIMPLE_FEE_BPS)):
            raise ValueError("T5 research accounting requires matching opening, fee and tax versions")
    if terms["cash_rule"] != "unremunerated_usd" or terms["capital_tax_rule"] != "annual_net_realized_20pct":
        raise ValueError("cash or tax rule differs from the shared account implementation")
    if number(terms["participation"]) > 1 or number(terms["slippage_bps"]) >= 10000:
        raise ValueError("invalid frozen execution limits")
    positive(terms["sell_floor"])
    positive(terms["precision"])
    number(terms["fee_bps"])
    state = opening.state(asset, fixed_exit, start)
    result = dict(state=state, paths=None, label_missing_reason="",
                  evidence_mode=mode, label_version=label_version)
    if opening.book._open_orders:
        result["label_missing_reason"] = "pending_opening_orders_require_independent_replay"
        return result
    if not coverage or now_quote is None or next_quote is None:
        result["label_missing_reason"] = "missing_event_coverage_or_executable_quote"
        return result
    if (_time(coverage["start_at"]) != start or _time(coverage["end_at"]) != end or
            coverage["source"] != sources["account"]):
        raise ValueError("corporate and settlement evidence outside paired interval")
    maturity = _known(coverage, end)
    if maturity.date().isoformat() >= opening.cutoff:
        result["label_missing_reason"] = "label_immature_at_cutoff"
        return result
    if historical_replay:
        try:
            now_quote = _historical_quote(now_quote, asset, start, sources["minute"], opening.cutoff)
            next_quote = _historical_quote(next_quote, asset, deferred, sources["minute"], opening.cutoff)
        except LookupError as exc:
            # A malformed row (KeyError) is a source error, distinct from a missing minute.
            if isinstance(exc, KeyError):
                raise
            result["label_missing_reason"] = str(exc)
            return result
    for quote, at in ((now_quote, start), (next_quote, deferred)):
        if (quote["asset"] != asset or quote["source"] != sources["minute"] or _time(quote["at"]) != at
                or _time(quote["capacity_through"]) != at + window or _time(quote["settle_at"]) < at + window):
            raise ValueError("unmatched execution price, capacity or settlement clock")
        _evidence(quote["window_id"])
        published = _known(quote, at)
        if published.date().isoformat() >= opening.cutoff:
            result["label_missing_reason"] = "label_immature_at_cutoff"
            return result
        maturity = max(maturity, published)
    prices, used_marks = {}, {}
    for held in opening.book.positions:
        if held == asset or not opening.book.positions[held]:
            continue
        mark = marks.get(held)
        if not mark:
            result["label_missing_reason"] = "missing_terminal_mark"
            return result
        if mark["source"] != sources["minute"] or _time(mark["at"]) != end or mark["asset"] != held:
            raise ValueError("unmatched terminal holding price")
        published = _known(mark, end)
        if published.date().isoformat() >= opening.cutoff:
            result["label_missing_reason"] = "label_immature_at_cutoff"
            return result
        used_marks[held] = mark
        prices[held] = positive(mark["price"])
        maturity = max(maturity, published)
    state_id = storage.digest(state)
    books = {action: _fork(opening.book) for action in ("sell", "hold")}
    sell_fill = _sell(books["sell"], asset, start, now_quote, terms, "t5-" + state_id + "-now")
    if sell_fill is None:
        result["label_missing_reason"] = "immediate_exit_not_fully_executable"
        return result
    settle_at = _time(now_quote["settle_at"])
    settlement = dict(type="settle", id=sell_fill["id"] + "-settle", fill_id=sell_fill["id"])
    settled = False
    tape = hashlib.sha256()
    previous = start
    for record in events:
        at = _time(record["at"])
        published = _known(record, at)
        if published.date().isoformat() >= opening.cutoff:
            result["label_missing_reason"] = "label_immature_at_cutoff"
            return result
        event = record["event"]
        if (not start < at <= end or at < previous or
                event["type"] not in {"split", "dividend_right", "dividend_pay", "settle"}):
            raise ValueError("unexpected event in frozen holding interval")
        if (historical_replay and event["type"] in {"split", "dividend_right"} and event["asset"] == asset
                and (at <= start + window or deferred < at <= end)):
            result["label_missing_reason"] = "corporate_action_within_execution_minute"
            return result
        if event["type"] == "dividend_right" and event.get("category") == "us_ordinary_treaty":
            if Decimal(str(event["withholding_rate"])) != Decimal("0.10"):
                raise ValueError("dividend withholding conflicts with frozen tax treatment")
        maturity = max(maturity, published)
        if not settled and settle_at <= at:
            books["sell"].apply(settlement)
            settled = True
        for book in books.values():
            if not book.apply(event):
                raise ValueError("duplicate event in paired interval")
        tape.update(storage.encode(record) + b"\n")
        previous = at
    if not settled and settle_at <= end:
        books["sell"].apply(settlement)
    hold_fill = _sell(books["hold"], asset, deferred, next_quote, terms, "t5-" + state_id + "-later")
    if hold_fill is None:
        result["label_missing_reason"] = "deferred_exit_not_fully_executable"
        return result
    if _time(next_quote["settle_at"]) == end:
        books["hold"].apply(dict(type="settle", id=hold_fill["id"] + "-settle", fill_id=hold_fill["id"]))
    paths = {}
    for action, clock, quote, fill in (("sell", start, now_quote, sell_fill), ("hold", deferred, next_quote, hold_fill)):
        nav = str(books[action].snapshot(prices)["nav_after_tax"])
        paths[action] = dict(action=action, asset=asset, account_state=state_id,
                             label_version=label_version, evidence_mode=mode,
                             execution_start_at=clock.isoformat(), execution_end_at=(clock + window).isoformat(),
                             quantity=state["quantity"], currency="USD", policy=sources["policy"],
                             cost_version=sources["cost"], tax_version=sources["tax"],
                             start_at=start.isoformat(), end_at=end.isoformat(), sell_review_at=clock.isoformat(),
                             available_at=maturity.isoformat(), nav_after_tax_usd=nav,
                             executed_quantity=fill["quantity"], sale_fee_usd=fill["fee"],
                             replay_receipt=storage.digest([state_id, action, terms, quote, fill,
                                                           tape.hexdigest(), used_marks, coverage, nav, mode]))
    result["paths"] = paths
    return result
