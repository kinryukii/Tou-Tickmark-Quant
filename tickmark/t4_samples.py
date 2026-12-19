"""T4 intraday decision samples from one admitted asset/session; no data access here."""
from dataclasses import dataclass
from datetime import datetime
from math import log1p

from . import account, labels
from .data import HARD_STOP
from .minutes import STEP

WINDOWS = (5, 15, 30)
FEATURES = ("prior_daily_return", "prior_daily_log_volume",
            *(f"{field}_{n}m" for n in WINDOWS for field in ("return", "range", "log_volume")),
            "minutes_since_open", "minute_lag", "log_order_shares", "order_to_30m_volume_plus_one")
FEATURE_VERSION = "t4-published-daily-minute-v1"
LABEL_VERSION = "t4-paired-minute-open-account-v1"
LIMIT = labels.timestamp(HARD_STOP + "T00:00:00+00:00")


def _time(value):
    return labels.timestamp(value.isoformat() if isinstance(value, datetime) else value)


@dataclass(frozen=True, slots=True)
class _SessionMinutes:
    asset: str
    opened: datetime
    closed: datetime
    rows: tuple
    latest_known: tuple

    def get(self, start):
        minute = (start - self.opened) // STEP
        return self.rows[minute] if 0 <= minute < len(self.rows) else None


def prepare_minutes(*, asset, session_open, session_close, minutes):
    """Index immutable, source-admitted rows once per asset/session and feed vintage.

    A quote becomes eligible on the first aligned decision at or after both bar end
    and publication. For out-of-order releases keep the latest *bar start* known at
    each clock. Only row references and one bounded clock lookup are retained.
    """
    opened, closed = map(_time, (session_open, session_close))
    if (not asset or opened.date() != closed.date() or not opened < closed < LIMIT
            or any(t.second or t.microsecond for t in (opened, closed))):
        raise ValueError("invalid development minute session")
    if isinstance(minutes, _SessionMinutes):
        if (asset, opened, closed) != (minutes.asset, minutes.opened, minutes.closed):
            raise ValueError("prepared minute session identity mismatch")
        return minutes
    duration = (closed - opened) // STEP
    rows = [None] * duration
    released = [-1] * (duration + 1)
    for bar in minutes:
        start = _time(bar["start_at"])
        end = start + STEP
        minute = (start - opened) // STEP
        if (bar["asset"] != asset or str(bar["session"]) != opened.date().isoformat()
                or not 0 <= minute < duration or _time(bar["end_at"]) != end
                or start.second or start.microsecond or rows[minute] is not None):
            raise ValueError("minute session/identity/clock mismatch")
        rows[minute] = bar
        if bar.get("published_at") and bar["status"] in ("observed", "zero"):
            ready = max(end, _time(bar["published_at"]))
            if ready <= closed:
                whole, rest = divmod(ready - opened, STEP)
                slot = whole + bool(rest)
                released[slot] = max(released[slot], minute)
    for i in range(1, len(released)):
        released[i] = max(released[i], released[i-1])
    return _SessionMinutes(asset, opened, closed, tuple(rows), tuple(released))


def _bars(index, start, count):
    return [index.get(start + i * STEP) for i in range(count)]


def _admitted(bar, *, asof=None):
    if bar is None or bar["status"] == "missing":
        raise LookupError("minute_missing")
    if bar["status"] not in ("observed", "zero", "halt"):
        raise ValueError("unknown minute status")
    if not bar.get("published_at"):
        raise LookupError("minute_publication_unknown")
    pub = _time(bar["published_at"])
    if pub < _time(bar["end_at"]):
        raise ValueError("publication precedes minute end")
    if asof is not None and pub > asof:
        raise LookupError("minute_not_yet_published")
    # read_minutes verified each source observation; preserve its zero/halt classification.
    if bar["status"] == "halt" and not bar.get("halt_evidence"):
        raise ValueError("halt without evidence")
    volume = account.number(bar["volume"])
    if volume != volume.to_integral_value() or (volume == 0) != (bar["status"] != "observed"):
        raise ValueError("minute volume/status mismatch")
    return pub


def _mark(index, end, *, asof=None):
    """Carry a known last print only across certified no-trade minutes."""
    known_at = None
    while True:
        row = index.get(end - STEP)
        published = _admitted(row, asof=asof)
        known_at = max(known_at or published, published)
        if row["status"] == "observed" or (row["status"] == "zero" and row.get("close") is not None):
            return account.positive(row["close"]), known_at
        end -= STEP


def _features(index, daily, anchor, clock, opened, asset, quantity, daily_basis):
    if not daily:
        raise LookupError("prior_daily_missing")
    if daily.get("asset", asset) != asset or daily.get("price_basis", "as_traded") != daily_basis:
        raise ValueError("wrong asset or price basis for prior daily bar")
    if str(daily["session"]) >= opened.date().isoformat():
        raise ValueError("prior daily input must precede the decision session")
    if not daily.get("published_at") or _time(daily["published_at"]) > clock:
        raise LookupError("prior_daily_not_yet_published")
    if any(daily.get(k) is None for k in ("open", "close", "volume")):
        raise LookupError("prior_daily_ohlcv_missing")
    values = [labels.positive(daily["close"]) / labels.positive(daily["open"]) - 1,
              log1p(account.number(daily["volume"]))]
    last_pub = _time(daily["published_at"])
    past = _bars(index, anchor - 30 * STEP, 30)
    data = []
    for i, row in enumerate(past):
        last_pub = max(last_pub, _admitted(row, asof=clock))
        if row["status"] == "observed":
            prices = tuple(labels.positive(row[k]) for k in ("open", "high", "low", "close"))
        else:
            mark, mark_pub = _mark(index, anchor - (29 - i) * STEP, asof=clock)
            last_pub = max(last_pub, mark_pub)
            prices = (float(mark),) * 4
        data.append((*prices, row["volume"]))
    for n in WINDOWS:
        part = data[-n:]
        volume = sum(x[4] for x in part)
        values.extend((part[-1][3] / part[0][0] - 1,
                       max(x[1] for x in part) / min(x[2] for x in part) - 1, log1p(volume)))
    values.extend(((clock - opened) / STEP, (clock - anchor) / STEP, log1p(quantity),
                   float(quantity / (account.ONE + account.number(volume)))))
    return tuple(values), last_pub.isoformat()


def _execution(side, bars, *, asset, quantity, rate, fee, slip, ref, terminal, year):
    # A standardized hypothetical order with fixed buying power or inventory at the
    # decision. Cash is twice reference notional plus fees, independent of future bars.
    cash = 2 * ref * quantity * (1 + fee / account.BPS)
    book = account.Account(cash)
    if side == "sell":
        book.order_for_target("inventory", asset, quantity, ref)
        book.simulate_fill("inventory-fill", "inventory", ref, quantity, year,
                           participation=1, fee_bps=0, slippage_bps=0)
    initial = book.snapshot({asset: ref})["nav_after_cost"]
    sign = 1 if side == "buy" else -1
    target = quantity if side == "buy" else 0
    filled = gross = account.ZERO
    for i, bar in enumerate(bars):
        if filled == quantity:
            break
        if bar["status"] != "observed":
            continue
        price = account.positive(bar["open"])
        # The bar-open price is the fill proxy, not a pre-trade feature. Child orders
        # share one frozen target and expire each minute. The ledger enforces capacity.
        key = str(i)
        limit = price * (1 + sign * slip / account.BPS)
        order = book.order_for_target(key, asset, target, limit, fee_bps=fee)
        if order is None:
            continue
        fill = book.simulate_fill(key + "-fill", key, price, bar["volume"], year,
                                  participation=rate, fee_bps=fee, slippage_bps=slip,
                                  window_id=bar["start_at"])
        if fill:
            size = account.number(fill["quantity"])
            filled += size
            gross += size * account.positive(fill["price"])
        if book.orders[key].open_quantity:
            book.apply(dict(type="cancel_confirm", id=key + "-expiry", order_id=key,
                            final_filled=str(book.orders[key].filled)))
    first = bars[0]
    arrival = account.positive(first["open"]) if first["status"] == "observed" else None
    fraction = filled / quantity
    deviation = sign * (gross / filled / arrival - 1) * account.BPS if filled and arrival else None
    opportunity = sign * (terminal / ref - 1) * (1 - fraction) * account.BPS
    return (book.snapshot({asset: terminal})["nav_after_cost"] - initial, float(fraction), arrival,
            float(deviation) if deviation is not None else None, float(opportunity))


def sample_pair(*, asset, decision_at, session_open, session_close, prior_daily, minutes,
                quantity, participation, fee_bps, window_minutes, slippage_bps=0, historical_daily_basis=None,
                availability_for_missing_features=False):
    """Return ordered buy/sell dicts, including failed/missing eligible observations.

    Inputs are a certified calendar, previously admitted same-vintage minute rows and
    latest published preceding-session as-traded OHLCV. Returns UTC ISO clocks.
    available_at is the first execution instant; features_available_at bounds every
    input; label_available_at is the latest required outcome publication. The caller
    attaches the source manifest and applies its possibly earlier cutoff.

    features follows FEATURES. missing_reason and label_missing_reason are independent.
    y is the after-cost immediate minus wait advantage in bp of original order notional.
    Diagnostics are now/wait fill fractions, side-signed arrival-to-average-fill
    deviations, side-signed arrival move while waiting and unfilled opportunity cost
    at the common terminal mark versus decision reference. No prints at arrival or no
    fills can leave a diagnostic undefined while the economic label is still known.
    When only coverage is needed for featureless rows, preserve label availability
    and missing reasons without replaying either execution account for those rows.
    """
    if historical_daily_basis not in (None, "as_traded", "vendor_split_adjusted"):
        raise ValueError("Unsupported historical daily feature price basis")
    clock, opened, closed = map(_time, (decision_at, session_open, session_close))
    if any(t.second or t.microsecond for t in (clock, opened, closed)):
        raise ValueError("minute grid required")
    elapsed = (clock - opened) / STEP
    if not asset or opened.date() != closed.date() or not 30 <= elapsed or elapsed % 30:
        raise ValueError("expected regular half-hour review starting at open plus 30 minutes")
    if type(window_minutes) is not int or window_minutes < 1:
        raise ValueError("positive integral execution window required")
    wait = clock + 10 * STEP
    end = wait + window_minutes * STEP
    if end > closed or closed >= LIMIT:
        raise ValueError("paired windows must fit one development session")
    qty, rate = map(account.positive, (quantity, participation))
    fee, slip = map(account.number, (fee_bps, slippage_bps))
    if rate > 1 or max(fee, slip) >= account.BPS or account.lot_floor(qty, "0.000001") != qty:
        raise ValueError("invalid cost, quantity precision or participation")
    index = prepare_minutes(asset=asset, session_open=opened, session_close=closed, minutes=minutes)
    latest_minute = index.latest_known[(clock - opened) // STEP]
    latest_quote = opened + latest_minute * STEP if latest_minute >= 0 else None
    base = dict(asset=asset, target="T4", unit="bps", benchmark="wait_10m",
                session=opened.date().isoformat(), decision_at=clock.isoformat(), available_at=clock.isoformat(),
                end_at=end.isoformat(), label_available_at=None, features_available_at=None, features=None,
                feature_version=FEATURE_VERSION, label_version=LABEL_VERSION, evidence="minute_execution_proxy",
                missing_reason="", label_missing_reason="", simple_baseline=0.0, y=None)
    ref = None
    try:
        if latest_quote is None:
            raise LookupError("no_published_intraday_reference")
        # The admitted read_minutes feed uses a certified constant publication delay.
        delay = _time(index.get(latest_quote)["published_at"]) - (latest_quote + STEP)
        anchor = (clock - delay).replace(second=0, microsecond=0)
        ref, _ = _mark(index, anchor, asof=clock)
        base["features"], base["features_available_at"] = _features(
            index, prior_daily, anchor, clock, opened, asset, qty, historical_daily_basis or "as_traded")
    except LookupError as exc:
        base["missing_reason"] = str(exc)
    now_bars = _bars(index, clock, window_minutes)
    wait_bars = _bars(index, wait, window_minutes)
    try:
        if ref is None:
            raise LookupError("decision_reference_unavailable")
        maturity = max(_admitted(bar) for bar in now_bars + wait_bars)
        terminal, mark_pub = _mark(index, end)
        maturity = max(maturity, mark_pub)
        if maturity >= LIMIT:
            raise LookupError("label_immature_at_cutoff")
        base["label_available_at"] = maturity.isoformat()
    except LookupError as exc:
        base["label_missing_reason"] = str(exc)
    rows = []
    for side in ("buy", "sell"):
        row = dict(base, side=side, sample_id=f"T4|{asset}|{clock.isoformat()}|{side}")
        if not base["label_missing_reason"] and (not availability_for_missing_features or base["features"] is not None):
            terms = dict(asset=asset, side=side, quantity=qty, window_minutes=window_minutes,
                         participation=rate, end_at=end.isoformat(), policy="minute-open",
                         account_state="two-reference-notionals-and-side-inventory", cost_version=(fee, slip),
                         reference_price=ref)
            snapshots = []
            arrivals = []
            for name, start, bars in (("now", clock, now_bars), ("wait", wait, wait_bars)):
                wealth, fraction, arrival, deviation, opportunity = _execution(
                    side, bars, asset=asset, quantity=qty, rate=rate, fee=fee, slip=slip, ref=ref,
                    terminal=terminal, year=clock.year)
                snapshots.append(dict(terms, start_at=start.isoformat(), net_wealth=wealth))
                arrivals.append(arrival)
                row.update({name + "_fill_fraction": fraction, name + "_deviation_bps": deviation,
                            name + "_unfilled_opportunity_bps": opportunity})
            row["y"] = labels.execution_bps(*snapshots)
            row["wait_move_bps"] = (float((1 if side == "buy" else -1) *
                                          (arrivals[1] / arrivals[0] - 1) * account.BPS)
                                    if all(arrivals) else None)
        rows.append(row)
    return rows