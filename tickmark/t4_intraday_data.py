"""Point-in-time plans and matched execution outcomes for all-day T4 development."""
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal
from math import log1p

import numpy as np

from . import account, t4_data, t4_samples
from .data import _day, _delivery_id, _membership
from .labels import timestamp
from .minutes import STEP

FIRST_MINUTE = 60
HISTORY_SESSIONS = 20
NORMAL_DELAY = 1
STRESS_DELAY = 2
STRESS_RATE_MULTIPLIER = Decimal("0.5")
STRESS_EXTRA_SLIPPAGE_BPS = Decimal("5")
WIDE_FILL_THRESHOLD = 0.95
WINDOWS = (5, 15, 30)

HISTORICAL_FEATURES = (
    "log_order_shares", "minutes_since_open", "minutes_to_deadline",
    "expected_fill_fraction", "capacity_history_count",
)
REALTIME_FEATURES = HISTORICAL_FEATURES + tuple(
    f"{name}_{width}m"
    for width in WINDOWS
    for name in ("side_signed_return", "price_range", "relative_log_volume")
)


@dataclass
class Plan:
    asset: str
    day: str
    side: str
    quantity: Decimal
    capacity_group: str
    historical: np.ndarray
    realtime: np.ndarray
    schedule: np.ndarray
    maturity: object
    first_at: object
    deadline_at: object
    reference: Decimal | None
    terminal: Decimal | None
    _minutes: object = field(repr=False)
    _valid: np.ndarray = field(repr=False)
    _window: int = field(repr=False)
    _rate: Decimal = field(repr=False)
    _fee: Decimal = field(repr=False)
    _slip: Decimal = field(repr=False)
    _profile_data: object = field(default=None, repr=False)
    _cache: dict = field(default_factory=dict, repr=False)
    trade_eligible: bool = True

    def outcome(self, index, stress=False):
        """Return net wealth in bp of plan notional, fill fraction and remainder cost."""
        if not 0 <= index < len(self.schedule):
            raise IndexError("T4 candidate outside the plan")
        key = index, stress
        if key not in self._cache:
            self._cache[key] = self._outcome(index, stress)
        return self._cache[key]

    def outcomes(self, indices, stress=False):
        """Evaluate many starts under the same isolated-order ledger terms.

        The vectorized path applies where the full buy can be funded at every
        execution price. Unusual sizes, raw volumes, or binding cash use the
        normal ledger. Capacity arithmetic uses the ledger's exact share lot.
        """
        indices = np.asarray(indices, dtype=np.intp)
        results = np.full((len(indices), 3), np.nan)
        if len(indices) == 0 or self.maturity is None:
            return results
        if indices.min() < 0 or indices.max() >= len(self.schedule):
            raise IndexError("T4 candidate outside the plan")
        if self._profile_data is None:
            return self._ledger_outcomes(indices, stress, results)
        start = (self.first_at - self._minutes.opened) // STEP
        start += STRESS_DELAY if stress else NORMAL_DELAY
        windows = indices[:, None] + start + np.arange(self._window)
        use = np.flatnonzero(self._valid[windows].all(axis=1))
        if not len(use):
            return results
        windows = windows[use]

        rate = self._rate * STRESS_RATE_MULTIPLIER if stress else self._rate
        slip = self._slip + STRESS_EXTRA_SLIPPAGE_BPS if stress else self._slip
        lot_scale = 1_000_000
        max_int = np.iinfo(np.int64).max
        rate_num, rate_den = (rate * lot_scale).as_integer_ratio()
        total_lots = int(self.quantity * lot_scale)
        volumes = self._profile_data.volume[windows]
        if (rate_num > max_int or rate_den > max_int
                or total_lots > max_int // self._window or volumes.max() >= 2**53
                or int(volumes.max()) * rate_num > max_int):
            return self._ledger_outcomes(indices, stress, results)
        caps = np.minimum(total_lots, (volumes.astype(np.int64) * rate_num) // rate_den)
        open_px = self._profile_data.ohlc[windows, 0]
        sign = 1 if self.side == "buy" else -1
        px = np.where(caps > 0, open_px * (1 + sign * float(slip / account.BPS)), 0)
        reference = float(self.reference)
        terminal = float(self.terminal)
        safe = np.isfinite(px).all(axis=1)
        if self.side == "buy":
            safe &= px.max(axis=1) < 1.999999999 * reference
        for pos in use[~safe]:
            result = self._outcome(int(indices[pos]), stress)
            if result is not None:
                results[pos] = result
        rows = use[safe]
        caps, px = caps[safe], px[safe]
        previous = caps.cumsum(axis=1) - caps
        fractions = np.minimum(caps, np.maximum(0, total_lots - previous)) / total_lots
        fill = fractions.sum(axis=1)
        mark_change = (terminal - reference) / reference * float(account.BPS)
        fee = float(self._fee / account.BPS)
        per_share = sign * (terminal - px * (1 + sign * fee))
        net = (fractions * per_share).sum(axis=1) / reference * float(account.BPS)
        if self.side == "sell":
            net += mark_change
        results[rows] = np.column_stack((net, fill, sign * mark_change * (1 - fill)))
        return results

    def _ledger_outcomes(self, indices, stress, results):
        for pos, candidate in enumerate(indices):
            value = self._outcome(int(candidate), stress)
            if value is not None:
                results[pos] = value
        return results


    def _outcome(self, index, stress):
        if self.reference is None or self.terminal is None or self.maturity is None:
            return None
        start = (self.first_at - self._minutes.opened) // STEP + index
        start += STRESS_DELAY if stress else NORMAL_DELAY
        stop = start + self._window
        if not self._valid[start:stop].all():
            return None
        rate = self._rate * STRESS_RATE_MULTIPLIER if stress else self._rate
        slip = self._slip + STRESS_EXTRA_SLIPPAGE_BPS if stress else self._slip
        value, fraction, _, _, opportunity = t4_samples._execution(
            self.side,
            self._minutes.rows[start:stop],
            asset=self.asset,
            quantity=self.quantity,
            rate=rate,
            fee=self._fee,
            slip=slip,
            ref=self.reference,
            terminal=self.terminal,
            year=self.first_at.year,
        )
        return float(account.BPS * value / (self.reference * self.quantity)), fraction, opportunity


@dataclass(frozen=True)
class _Profile:
    publication: tuple
    price_known: np.ndarray
    ohlc: np.ndarray
    volume: np.ndarray


def _profile(index):
    """Build one session's admitted volume and causal carried prices."""
    length = len(index.rows)
    publication = []
    price_known = np.full(length, np.nan)
    ohlc = np.full((length, 4), np.nan)
    volume = np.full(length, np.nan)
    close = close_known = None
    for slot, row in enumerate(index.rows):
        try:
            known = t4_samples._admitted(row)
        except LookupError:
            publication.append(None)
            close = close_known = None
            continue
        publication.append(known)
        volume[slot] = float(row["volume"])
        if row["status"] == "observed":
            ohlc[slot] = [float(row[key]) for key in ("open", "high", "low", "close")]
            close, close_known = ohlc[slot, 3], known
        elif row["status"] == "zero" and row.get("close") is not None:
            close, close_known = float(row["close"]), known
            ohlc[slot] = close
        elif close is not None:
            close_known = max(close_known, known)
            ohlc[slot] = close
        if close_known is not None:
            price_known[slot] = (max(close_known, known) - index.opened) / STEP
    return _Profile(tuple(publication), price_known, ohlc, volume)


def _window_prices(profile, width, ends, clocks):
    eligible = np.flatnonzero(ends >= width)
    if not len(eligible):
        return eligible, eligible, eligible, np.empty(0), np.empty(0)
    stops = ends[eligible]
    starts = stops - width
    sliding = np.lib.stride_tricks.sliding_window_view
    ready = sliding(profile.price_known, width).max(axis=1)[starts] <= clocks[eligible]
    rows = eligible[ready]
    starts, stops = starts[ready], stops[ready]
    opening, high, low, close = profile.ohlc.T
    changes = close[stops - 1] / opening[starts] - 1
    amplitude = sliding(high, width).max(axis=1)[starts] / sliding(low, width).min(axis=1)[starts] - 1
    return rows, starts, stops, changes, amplitude


def _candidate_realtime(index, profile, clocks, previous):
    values = np.full((len(clocks), len(WINDOWS) * 3), np.nan)
    ends = np.asarray(index.latest_known)[clocks] + 1
    for column, width in enumerate(WINDOWS):
        rows, starts, stops, changes, amplitude = _window_prices(profile, width, ends, clocks)
        if not len(rows):
            continue
        current_volume = np.lib.stride_tricks.sliding_window_view(
            profile.volume, width
        ).sum(axis=1)[starts]
        if len(previous):
            mean_volume = (previous[:, stops] - previous[:, starts]).mean(axis=0)
            volume_signal = np.log1p(current_volume) - np.log1p(mean_volume)
        else:
            volume_signal = np.zeros(len(rows))
        values[rows, 3 * column:3 * column + 3] = np.column_stack((changes, amplitude, volume_signal))
    return values


def _schedule(fill):
    choices = np.empty(len(fill), dtype=np.int32)
    best = len(fill) - 1
    for index in range(best, -1, -1):
        if fill[index] >= fill[best]:
            best = index
        choices[index] = best
    return choices


def _plans(asset, day, opened, closed, index, history, shares, execution, cutoff, *,
           first_minute=FIRST_MINUTE, profile=None, trade_eligible=True, window_features=None):
    window = execution["window_minutes"]
    normal_rate = account.positive(execution["participation"])
    fee = account.number(execution["fee_bps"])
    slip = account.number(execution["slippage_bps"])
    if normal_rate > 1 or max(fee, slip + STRESS_EXTRA_SLIPPAGE_BPS) >= account.BPS:
        raise ValueError("invalid T4 plan costs or participation")
    duration = (closed - opened) // STEP
    last_minute = duration - window - STRESS_DELAY
    if first_minute > last_minute:
        return []
    first_at = opened + first_minute * STEP
    deadline = opened + last_minute * STEP
    clocks = np.arange(first_minute, last_minute + 1)
    if profile is None:
        profile = _profile(index)
    known = np.isfinite(profile.volume)
    features = None
    if window_features is None:
        previous = np.asarray(history, dtype=float)
        if len(previous):
            starts = clocks + NORMAL_DELAY
            historical_capacity = float(normal_rate) * (previous[:, starts + window] - previous[:, starts])
        realtime = _candidate_realtime(index, profile, clocks, previous)
    else:
        features = window_features(index, profile, clocks, history, window)
        realtime = features.realtime
    reference = terminal = maturity = None
    last_known = index.latest_known[first_minute]
    if last_known >= 0:
        try:
            reference, _ = t4_samples._mark(index, opened + (last_known + 1) * STEP, asof=first_at)
            terminal, mark_known = t4_samples._mark(index, closed)
        except LookupError:
            pass
        else:
            # One conservative maturity for every scored candidate, including stress.
            eligible_publications = (
                known_at for known_at in profile.publication[first_minute + NORMAL_DELAY:]
                if known_at is not None
            )
            maturity = max(mark_known, max(eligible_publications, default=mark_known))
            if maturity.date().isoformat() >= cutoff:
                maturity = None
    plans = []
    for quantity in shares:
        qty = account.positive(quantity)
        if features is None:
            expected_fill = np.zeros(len(clocks))
            if len(previous):
                expected_fill = np.minimum(historical_capacity, float(qty)).mean(axis=0) / float(qty)
            history_count = np.full(len(clocks), len(previous))
            schedule = _schedule(expected_fill)
        else:
            expected_fill, history_count, schedule, expected_capacity = features.capacity(qty, normal_rate)
        capacity_group = "unknown"
        if history_count[0]:
            capacity_group = "wide" if expected_fill[0] >= WIDE_FILL_THRESHOLD else "tight"
        historical = np.column_stack((
            np.full(len(clocks), log1p(qty)), clocks, last_minute - clocks, expected_fill, history_count,
        ))
        for side, sign in (("buy", 1), ("sell", -1)):
            additional = realtime.copy()
            additional[:, ::3] *= sign
            plan = Plan(
                asset, day, side, qty, capacity_group, historical,
                np.column_stack((historical, additional)), schedule, maturity,
                first_at, deadline, reference, terminal, index, known, window, normal_rate, fee, slip, profile,
                trade_eligible=trade_eligible,
            )
            if features is not None:
                plan.expected_capacity = expected_capacity
                plan.relative_volume_history_count = features.relative_history_count
                plan.legacy_realtime_ready = features.legacy_realtime_ready
            plans.append(plan)
    return plans


def iter_days(root, gate, first, last, share_sizes, *, first_minute=FIRST_MINUTE,
              block_size=2048, include_training_only=False, window_features=None):
    """Read the admitted plan window and at most 20 preceding sessions.

    Enable training-only members to fit the full admitted roster. Their
    plans carry trade_eligible=False so evaluation can keep its original cohort.
    A supplied window feature builder captures partial sessions for its own as-of lookup.
    """
    first, last, cutoff = map(_day, (first, last, gate["cutoff"]))
    if type(first_minute) is not int or first_minute < max(WINDOWS):
        raise ValueError("T4 first decision cannot precede its minute lookback")
    shares = tuple(account.positive(value) for value in share_sizes)
    if not shares or len(set(shares)) != len(shares) or any(
        account.lot_floor(value, "0.000001") != value for value in shares
    ):
        raise ValueError("T4 share sizes must be unique positive amounts with allowed precision")
    replay = gate.get("evidence_mode") == "historical_bar_proxy"
    manifest, parts, limit, spec, directory, partitions, execution = t4_data._delivery(
        root, cutoff, historical_replay=replay
    )
    if limit != cutoff or _delivery_id(manifest) != gate["delivery_id"]:
        raise ValueError("T4 minute delivery differs from its registered identity")
    if not manifest["first_decision"] <= first <= last <= manifest["last_decision"] < cutoff:
        raise ValueError("T4 plan window lies outside the development delivery")
    sessions, members, _ = t4_data._tables(parts, spec, include_prices=False)
    days = sorted(day for day in sessions if manifest["first_decision"] <= day <= last)
    if first not in days or last not in days:
        raise ValueError("T4 plan window endpoints require declared exchange sessions")
    delay = timedelta(seconds=spec["publication_delay_seconds"])
    raw_to_public = delay + (STEP if spec["bar_label"] == "start" else timedelta(0))
    registered = days.index(first)
    verified = {}
    history = defaultdict(deque)
    for number in range(max(0, registered - HISTORY_SESSIONS), len(days)):
        day = days[number]
        session = sessions[day]
        opened, closed = timestamp(session["open_at"]), timestamp(session["close_at"])
        length = (closed - opened) // STEP
        stamp = (opened + first_minute * STEP).isoformat()
        plans = []
        for asset in sorted(members):
            member = _membership(members[asset], day, stamp)
            if member is None:
                continue
            trade_eligible = member["trade_eligible"]
            if not trade_eligible and not include_training_only:
                continue
            quarter = member["native_quarter"]
            part = partitions.get((opened.year, quarter, asset))
            # An absent archive cannot supply a training outcome. Keep
            # trading plans for evaluation coverage even when unscorable.
            if not trade_eligible and (part is None or not part[0]["first"] <= day <= part[0]["last"]):
                continue
            halts = t4_data._halt_intervals(part[0]) if part else ()
            rows = t4_data._session_bars(
                part, directory, spec, asset, quarter, day, session, limit,
                block_size, verified, raw_to_public, halt_intervals=halts,
            )
            index = t4_samples.prepare_minutes(
                asset=asset, session_open=opened, session_close=closed, minutes=rows
            )
            profile = _profile(index)
            key = asset, length
            old = history[key]
            while old and old[0][0] < number - HISTORY_SESSIONS:
                old.popleft()
            if window_features is None:
                history_as_of = tuple(
                    prefix for _, known, prefix in old if known <= opened + first_minute * STEP
                )
            else:
                history_as_of = tuple(captured for _, captured in old)
            if number >= registered:
                features = {} if window_features is None else {"window_features": window_features}
                plans.extend(_plans(
                    asset, day, opened, closed, index, history_as_of, shares, execution, cutoff,
                    first_minute=first_minute, profile=profile, trade_eligible=trade_eligible, **features,
                ))
            if window_features is None:
                if np.isfinite(profile.volume).all():
                    latest = max(profile.publication)
                    prefix = np.concatenate(([0.0], np.cumsum(profile.volume)))
                    old.append((number, latest, prefix))
            elif np.isfinite(profile.volume).any():
                old.append((number, window_features.capture(profile, execution["window_minutes"])))
        if number >= registered:
            yield day, plans

