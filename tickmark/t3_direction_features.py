"""Point-in-time T3 direction features on the existing frozen daily panel."""
from collections import defaultdict, deque
from datetime import date, timedelta
from hashlib import sha256
from itertools import groupby
from math import isfinite
from time import perf_counter
import tracemalloc

from . import data, labels, storage


FEATURE_VERSION = "t3-direction-path-and-peer-v1"
BASE_FEATURES = data.FEATURES
SIGNAL_PATH_INPUTS = (
    "relative_strength_10", "relative_strength_20", "signal_direction",
    "signal_age_sessions", "signal_realized_change", "signal_realized_relative_change",
    "session_open_to_close_return", "relative_overnight_gap", "relative_session_open_to_close_return",
)
PEER_CONTEXT_INPUTS = (
    "prior_peer_excess_mean", "prior_peer_excess_positive_share",
    "peer_follow_signed_excess", "peer_follow_slope_60",
)
MIN_OTHER_PEERS = 2
SLOPE_SESSIONS = 60
MIN_SLOPE_PAIRS = 20


def _columns(names):
    return names + tuple(name + "_present" for name in names)


SIGNAL_PATH_FEATURES = BASE_FEATURES + _columns(SIGNAL_PATH_INPUTS)
PEER_CONTEXT_FEATURES = BASE_FEATURES + _columns(PEER_CONTEXT_INPUTS)
ENHANCED_FEATURES = SIGNAL_PATH_FEATURES + _columns(PEER_CONTEXT_INPUTS)
RULES = {
    "relative": "Stock total return minus its decision-time industry ETF return, from 10 or 20 sessions prior close.",
    "signal": "First observed nonzero 20-session relative strength sign. Reset on zero, missing history, "
              "membership or industry change, or skipped decision session. Anchor at that decision's visible close.",
    "realized_signal_change": "Stock and excess total return from the observed event close to current close, "
                              "on the same point-in-time price segment. An anchor superseded by revision is unavailable.",
    "overnight_and_day": "Previous close to today's open and today's open to close. Daily endpoint proxies.",
    "peer_context": "Prior contiguous decision's same-industry candidate excess returns, leave one out, "
                    "with at least two observed peers. No matched non-peer controls in this panel.",
    "peer_slope": "OLS slope of stock excess on previous-session leave-one-out peer excess, estimated on "
                  "earlier paired sessions within the trailing 60 observations on the session grid. "
                  "Requires 20 pairs in the same contiguous industry assignment. Today's pair enters future estimates.",
    "peer_slope_sessions": SLOPE_SESSIONS, "peer_slope_min_pairs": MIN_SLOPE_PAIRS,
    "missing": "Added numeric slots use zero paired with a separate present indicator. "
               "The original eight features have a complete-case requirement.",
}


def _maybe_bar(prices, asset, day, clock):
    try:
        return data._asof(prices, asset, day, clock)
    except LookupError:
        return None


def _gain(before, after, *, start="tri_close", end="tri_close"):
    if before is None or after is None:
        return None
    segment = before.get("tri_segment")
    if segment is None or segment != after.get("tri_segment"):
        return None
    try:
        change = labels.total_return(before[start], after[end])
    except (TypeError, ValueError):
        return None
    return change if isfinite(change) else None


def _difference(stock, industry):
    return None if stock is None or industry is None else stock - industry


def _price_context(bar, asset, days, index):
    current = bar(asset, days[index])
    if current is None:
        return None, (None,) * 5

    def at(lag):
        if index >= lag and days[index - lag] >= current.get("tri_segment_start", ""):
            return bar(asset, days[index - lag])
        return None

    prior = at(1)
    return current, (_gain(at(10), current), _gain(at(20), current), _gain(prior, current),
                     _gain(prior, current, end="tri_open"), _gain(current, current, start="tri_open"))


def _side(value):
    return int(value > 0.) - int(value < 0.)


def _same_anchor(old, visible):
    return (visible is not None and old["tri_close"] == visible["tri_close"]
            and old["published_at"] == visible["published_at"] and old["tri_segment"] == visible["tri_segment"])


def _signal_change(state, current, anchor_visible):
    return _gain(state, current) if _same_anchor(state, anchor_visible) else None


def _peer_totals(history):
    groups = defaultdict(lambda: [0., 0, 0])
    for sector, value in history.values():
        if value is not None:
            stats = groups[sector]
            stats[0] += value
            stats[1] += value > 0.
            stats[2] += 1
    return groups


def _prior_peers(groups, sector, candidate):
    total, positives, count = groups.get(sector, (0., 0, 0))
    if candidate is not None:
        total -= candidate
        positives -= candidate > 0.
        count -= 1
    if count < MIN_OTHER_PEERS:
        return None, None, count
    return total / count, positives / count, count


class _PriorSlope:
    def __init__(self):
        self.pairs = deque()
        self.sx = self.sy = self.sxx = self.sxy = 0.

    def add(self, index, x, y):
        if x is not None and y is not None:
            self.pairs.append((index, x, y))
            self.sx += x
            self.sy += y
            self.sxx += x * x
            self.sxy += x * y

    def read(self, index):
        while self.pairs and self.pairs[0][0] < index - SLOPE_SESSIONS:
            _, x, y = self.pairs.popleft()
            self.sx -= x
            self.sy -= y
            self.sxx -= x * x
            self.sxy -= x * y
        n = len(self.pairs)
        denominator = n * self.sxx - self.sx * self.sx
        if n < MIN_SLOPE_PAIRS or denominator <= max(1e-18, 1e-12 * n * self.sxx):
            return None, n
        return (n * self.sxy - self.sx * self.sy) / denominator, n


def _additions(values):
    return tuple(0. if value is None else value for value in values) + tuple(
        float(value is not None) for value in values
    )


def _context_rows(rows, prices, sessions, cutoff, *, shared=True):
    days = sorted(sessions)
    index_for_day = {day: index for index, day in enumerate(days)}
    previous_index = -2
    previous_events, previous_rows, previous_slopes = {}, {}, {}
    for clock, candidates in groupby(rows, key=lambda row: row["decision_at"]):
        day = clock[:10]
        if day >= cutoff or day not in index_for_day or sessions[day][2] != clock:
            raise ValueError("Invalid T3 direction decision clock")
        index = index_for_day[day]
        if index <= previous_index:
            raise ValueError("T3 direction rows must be in decision order")
        if index != previous_index + 1:
            previous_events, previous_rows, previous_slopes = {}, {}, {}
        previous_index = index
        group_stats = _peer_totals(previous_rows) if shared else None
        current_events, current_rows, current_slopes = {}, {}, {}
        sector_context, sector_bars = {}, {}

        def stock_bar(asset, session):
            return _maybe_bar(prices, asset, session, clock)

        def sector_bar(sector, session):
            if not shared:
                return stock_bar(sector, session)
            key = (sector, session)
            if key not in sector_bars:
                sector_bars[key] = stock_bar(sector, session)
            return sector_bars[key]

        for row in candidates:
            asset, sector = row["asset"], row["benchmark"]
            if asset in current_rows:
                raise ValueError("Duplicate candidate in T3 direction cross-section")
            stock, own = _price_context(stock_bar, asset, days, index)
            sector_quote, industry = None, (None,) * 5
            if sector:
                if not shared or sector not in sector_context:
                    sector_context[sector] = _price_context(sector_bar, sector, days, index)
                sector_quote, industry = sector_context[sector]
            strength10, strength20, excess, overnight, daytime = (
                _difference(a, b) for a, b in zip(own, industry, strict=True)
            )
            current_rows[asset] = (sector, excess)
            prior_sector, prior_excess = previous_rows.get(asset, (None, None))
            direction = None if strength20 is None else _side(strength20)
            start_at = age = observed = relative = None
            if direction:
                event = previous_events.get(asset)
                if event is None or event[2:4] != (sector, direction):
                    event = (index, clock, sector, direction, stock, sector_quote)
                start, start_at, _, _, stock_anchor, sector_anchor = event
                age = index - start
                observed = _signal_change(stock_anchor, stock, stock if not age else stock_bar(asset, days[start]))
                sector_observed = _signal_change(
                    sector_anchor, sector_quote, sector_quote if not age else sector_bar(sector, days[start]),
                )
                relative = _difference(observed, sector_observed)
                current_events[asset] = event

            peer_mean = up_share = follow = slope = None
            peers = pairs = 0
            if sector and sector == prior_sector:
                groups = group_stats if shared else _peer_totals(previous_rows)
                peer_mean, up_share, peers = _prior_peers(groups, sector, prior_excess)
                if peer_mean is not None and excess is not None:
                    follow = _side(peer_mean) * excess
                rolling = previous_slopes.get(asset)
                if rolling is None:
                    rolling = _PriorSlope()
                slope, pairs = rolling.read(index)
                rolling.add(index, peer_mean, excess)
                current_slopes[asset] = rolling

            path = (strength10, strength20, direction, age, observed, relative, own[4], overnight, daytime)
            peer = (peer_mean, up_share, follow, slope)
            original = row["features"]
            available = row["features_available_at"]
            base = None
            if sector and not row["missing_reason"] and original is not None and all(
                value is not None and isfinite(value) for value in original
            ):
                if not available or available > clock or len(original) != len(BASE_FEATURES):
                    raise ValueError("Invalid source availability or standard T3 feature width")
                base = tuple(original)
            path_columns, peer_columns = _additions(path), _additions(peer)
            yield {
                **row,
                "direction_feature_version": FEATURE_VERSION,
                "base_features": base,
                "base_features_available_at": available if base is not None else None,
                "signal_path_features": None if base is None else base + path_columns,
                "peer_context_features": None if base is None else base + peer_columns,
                "enhanced_features": None if base is None else base + path_columns + peer_columns,
                "enhanced_features_available_at": clock if base is not None else None,
                "strength10": strength10,
                "strength20": strength20,
                "strength_available_at": clock if strength10 is not None or strength20 is not None else None,
                "signal_at": start_at,
                "signal_direction": direction if start_at is not None else None,
                "signal_age_sessions": age,
                "signal_realized_change": observed,
                "signal_realized_relative_change": relative,
                "signal_directional_realized_change": None if observed is None else direction * observed,
                "signal_directional_realized_relative_change": None if relative is None else direction * relative,
                "prior_other_peers": peers,
                "peer_slope_prior_pairs": pairs,
            }
        previous_events, previous_rows, previous_slopes = current_events, current_rows, current_slopes


def iter_rows(loaded):
    """Use the shared membership, base features and independent five-session labels."""
    from .t3_challenger import _member_items

    _, cutoff, sessions, _, prices = loaded
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("T3 direction features exceed the development cutoff")
    candidates = data._iter_loaded(loaded, 32, member_items=_member_items(loaded), independent_own=True)
    yield from _context_rows(candidates, prices, sessions, cutoff)


def benchmark():
    """Compare identical synthetic streamed rows with and without shared calculation."""
    from .t3_history import PricePanel

    first = date(2024, 1, 2)
    days = [day.isoformat() for i in range(155)
            if (day := first + timedelta(days=i)).weekday() < 5]
    sessions = {day: tuple(day + "T" + hhmm + ":00+00:00" for hhmm in ("14:30", "21:00", "21:05"))
                for day in days}
    roster = [(f"S{i:03d}", f"ETF{i % 8}") for i in range(160)]
    prices = PricePanel(sessions)
    for a, asset in enumerate([asset for asset, _ in roster] + sorted({sector for _, sector in roster})):
        for i, day in enumerate(days):
            opening = 40. + a / 8. + i / 10. + ((a + 5) * (i + 3) % 37) / 20.
            closing = opening * (1. + ((a * 19 + i * 31) % 89 - 44) / 10000.)
            prices.put(asset, day, opening, closing, 2000, 0., 1., 2)
    prices.finish()

    def candidates():
        for day in days[20:]:
            for asset, sector in roster:
                yield {"asset": asset, "benchmark": sector, "decision_at": sessions[day][2],
                       "features": (0.,) * len(BASE_FEATURES), "features_available_at": sessions[day][2],
                       "missing_reason": None}

    evidence = {}
    for mode, shared in (("without_shared_context", False), ("shared_context", True)):
        h = sha256()
        count = 0
        started = perf_counter()
        tracemalloc.start()
        try:
            for row in _context_rows(candidates(), prices, sessions, data.HARD_STOP, shared=shared):
                h.update(storage.encode(row) + b"\n")
                count += 1
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        evidence[mode] = {"seconds": round(perf_counter() - started, 5),
                          "peak_python_bytes": peak, "rows": count, "sha256": h.hexdigest()}
    reference, optimized = evidence.values()
    if reference["sha256"] != optimized["sha256"] or reference["rows"] != optimized["rows"]:
        raise ValueError("Shared T3 direction feature calculation changes the synthetic output")
    return {"identical_rows": True, "synthetic_only": True, "model_fits": 0, **evidence}
