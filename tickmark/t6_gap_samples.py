"""Daily, point-in-time T6 gap samples from the admitted as-published vintages."""
from bisect import bisect_left, insort
from datetime import date
from decimal import Decimal
from functools import lru_cache
import math

from . import data, labels, pipeline, t6_lines, t6_roster, t6_samples, t6_vintage
from . import t6_vintage_delivery as delivery
from .layout import safe_child


FEATURES = (
    "return_1", "return_5", "return_20", "downside_rms_20", "ewma_rms_20",
    "gap_events_20", "max_gap_depth_20", "observed_gap_pairs_20",
    "relative_dollar_volume_20", "reference_age_days",
)
GAP_THRESHOLD = .05
LINES = ("fixed_5pct", "volatility_2x", "history_q10")
LOOKBACK = t6_vintage.EWMA_DAYS
HORIZON = t6_samples.HORIZON


def preflight(root, *, cutoff=data.HARD_STOP):
    state = delivery.preflight(root, cutoff=cutoff, expanded=True, earlier_roster=True)
    return {**state, "gap_observation": "admitted_daily_vintages",
            "environment_coverage": "published_T1_T2_states_not_admitted_for_this_study",
            "minute_coverage": "existing_delivery_is_lagged_summary_only",
            "execution_coverage": "no_certified_first_executable_quotes"}


def _first_with(versions, *fields):
    return next((bar for bar in versions if all(bar[field] is not None for field in fields)), None)


def _gap(previous, current):
    if previous is None or current is None or previous["close"] is None:
        return None
    if current["open"] is None or current["split_ratio"] is None:
        return None
    depth = max(0., 1. - current["split_ratio"] * current["open"] / previous["close"])
    # Decimal prices may round a mathematically exact 5% drop to either side in binary.
    return GAP_THRESHOLD if math.isclose(depth, GAP_THRESHOLD, rel_tol=0., abs_tol=1e-14) else depth


def _gap_observations(versions, sessions):
    """Evaluate each adjacent pair once on its first usable vintages."""
    initial_close = [_first_with(bars, "close") for bars in versions]
    initial_open = [_first_with(bars, "open", "split_ratio") for bars in versions]
    observations = [None]
    for previous, current, session in zip(initial_close, initial_open[1:], sessions[1:]):
        depth = _gap(previous, current)
        observations.append(None if depth is None else
                            (depth, max(session[0], previous["published_at"], current["published_at"])))
    return observations


def _label(observations, days, sessions, i):
    future = observations[i + 1:i + HORIZON + 1]
    known = [(position, item) for position, item in enumerate(future, start=i + 1) if item is not None]
    depth = max((item[0] for _, item in known), default=None)
    stamp, event_session = min(((item[1], days[position]) for position, item in known
                                if item[0] >= GAP_THRESHOLD), default=(None, None))
    complete = len(known) == HORIZON
    maturity = max(sessions[i + HORIZON][1], *(item[1] for _, item in known)) if complete else None
    missing = ";".join(days[position] for position, item in enumerate(future, start=i + 1) if item is None)
    return {
        "gap_depth": depth if complete else None,
        "gap_event": depth >= GAP_THRESHOLD if complete else None,
        "label_available_at": maturity,
        "gap_first_confirmed_at": stamp,
        "gap_first_event_session": event_session,
        "observed_gap_depth_lower_bound": depth if not complete else None,
        "label_missing_reason": "missing_verified_gap_pair:" + missing if not complete else None,
    }


def _features(visible, reference_index):
    if reference_index is None:
        return (None,) * (len(FEATURES) - 1), None
    bars = visible[max(0, reference_index - LOOKBACK):reference_index + 1]
    returns, gaps = [], []
    for previous, current in zip(bars, bars[1:]):
        if previous and current and all(value is not None for value in
                                        (previous["close"], current["close"], current["split_ratio"])):
            returns.extend(t6_samples._price_returns((previous, current)))
        else:
            returns.append(None)
        gap = _gap(previous, current)
        if gap is not None:
            gaps.append(gap)

    def trailing_return(length):
        tail = returns[-length:]
        return math.prod(1. + value for value in tail) - 1. if len(tail) == length and None not in tail else None

    downside = ewma = relative = None
    if len(returns) == LOOKBACK and None not in returns:
        downside = math.sqrt(sum(min(0., value) ** 2 for value in returns) / LOOKBACK)
        ewma = math.sqrt(sum(weight * value ** 2 for weight, value in zip(t6_vintage._EWMA_WEIGHTS, returns))
                         / t6_vintage._EWMA_WEIGHT_SUM)
    if len(bars) == LOOKBACK + 1 and all(b and b["close"] is not None and b["volume"] is not None for b in bars):
        turnover = [bar["close"] * bar["volume"] for bar in bars]
        history = sum(turnover[:-1])
        relative = turnover[-1] * LOOKBACK / history if history > 0 else None
    values = (trailing_return(1), trailing_return(5), trailing_return(20), downside, ewma,
              sum(value >= GAP_THRESHOLD for value in gaps) if gaps else None,
              max(gaps, default=None), len(gaps), relative)
    return values, max(bar["published_at"] for bar in bars if bar is not None)


def _line_prices(reference, visible, reference_index, i, ewma, historical_q10):
    blank = dict.fromkeys(LINES)
    if reference is None:
        return blank, blank
    ratios = [bar["split_ratio"] if bar else None for bar in visible[reference_index + 1:i + 1]]
    ratio = math.prod(Decimal(str(value)) for value in ratios) if None not in ratios else None
    if ratio == 1:
        ratio = Decimal(1)
    volatility = -2 * ewma if ewma is not None and 0 < 2 * ewma < 1 else None
    distances = (-.05, volatility, historical_q10)
    lines = [t6_lines._price_lines(reference["close"], {"downside": distance, "upside": None}, ratio)["stop_loss"]
             for distance in distances]
    return ({name: line["price"] for name, line in zip(LINES, lines)},
            {name: line["price"] is not None and line["reference_unit_price"] for name, line in zip(LINES, lines)})


def _touches(active_lines, realized, days, i, reference_index):
    touches = dict.fromkeys(LINES)
    details = dict.fromkeys(LINES)
    pending = {name: price for name, price in active_lines.items() if price is not None and price is not False}
    if not pending:
        return touches, details
    ratio, observed_at = 1., ""
    for split, _, _ in realized[reference_index + 1:i + 1]:
        if split is None:
            return touches, details
        ratio *= split["split_ratio"]
        observed_at = max(observed_at, split["published_at"])

    complete = True
    for j in range(i + 1, i + HORIZON + 1):
        split, opening, low = realized[j]
        if split is None:
            return touches, details
        ratio *= split["split_ratio"]
        observed_at = max(observed_at, split["published_at"])
        for name, price in pending.copy().items():
            for bar, field in ((opening, "open"), (low, "low")):
                if bar is not None and math.isclose(bar["split_ratio"], split["split_ratio"], rel_tol=1e-12):
                    value = bar[field] * ratio
                    if value <= price or math.isclose(value, price, rel_tol=1e-14):
                        touches[name] = True
                        details[name] = {"source": "open" if field == "open" else "daily_low",
                                         "session": days[j], "observed_at": max(observed_at, bar["published_at"]),
                                         "prior_path_complete": complete}
                        del pending[name]
                        break
        if not pending:
            return touches, details
        complete &= (low is not None and math.isclose(low["split_ratio"], split["split_ratio"], rel_tol=1e-12))
    if complete:
        for name in pending:
            touches[name] = False
    return touches, details


def build_samples(calendar, members, prices, *, first_decision, last_decision, cutoff):
    """Emit each candidate once, with bounded per-security state and reused session observations."""
    days = sorted(calendar)
    start, stop = days.index(first_decision), days.index(last_decision) + 1
    if not first_decision <= last_decision < cutoff <= data.HARD_STOP or stop + HORIZON > len(days):
        raise ValueError("T6 gap study requires a complete five-session calendar before the cutoff")
    if days[-1] >= cutoff:
        raise ValueError("T6 gap study calendar exceeds the admitted cutoff")
    sessions = [calendar[day] for day in days]
    date_values = list(map(date.fromisoformat, days))
    prices = t6_vintage._bounded_prices(prices, calendar, cutoff)

    for asset, roster in sorted(members.items()):
        versions = [prices.get((asset, day), ()) for day in days]
        observations = _gap_observations(versions, sessions)
        realized = [(_first_with(bars, "split_ratio"), _first_with(bars, "open", "split_ratio"),
                     _first_with(bars, "low", "split_ratio")) for bars in versions]
        events = iter(sorted((bar["published_at"], j, bar) for j, bars in enumerate(versions) for bar in bars))
        event = next(events, None)
        visible = [None] * len(days)
        visible_closes = []
        main_features, feature_at = None, None

        @lru_cache(maxsize=t6_samples.BASELINE_LOOKBACK + HORIZON + 2)
        def historical_outcome(j):
            anchor = t6_vintage._reference(prices, asset, days, j, sessions[j][2])
            return t6_vintage._outcome(prices, asset, days, calendar, j, *anchor)

        for i in range(start, stop):
            day = days[i]
            clock = sessions[i][2]
            while event is not None and event[0] <= clock:
                _, j, bar = event
                if j > i:
                    raise ValueError("Daily feature vintage is known before the session")
                had_close = visible[j] is not None and visible[j]["close"] is not None
                has_close = bar["close"] is not None
                if has_close and not had_close:
                    insort(visible_closes, j)
                if had_close and not has_close:
                    del visible_closes[bisect_left(visible_closes, j)]
                visible[j] = bar
                main_features = None
                event = next(events, None)
            if data._membership(roster, day, clock) is None:
                continue
            ref_index = visible_closes[-1] if visible_closes else None
            reference = visible[ref_index] if ref_index is not None else None
            if main_features is None:
                main_features, feature_at = _features(visible, ref_index)
            age = (date_values[i] - date_values[ref_index]).days if ref_index is not None else None
            missing = None
            if reference is None:
                missing = "no_published_reference"
            elif all(value is None for value in (*main_features[:5], *main_features[6:7], main_features[8])):
                missing = "no_published_return_gap_or_volume_history"
            baselines = (t6_vintage._baselines(historical_outcome, i, clock)[0] if reference else {})
            line_prices, active_lines = _line_prices(reference, visible, ref_index, i, main_features[4],
                                                     baselines.get("downside"))
            touches, details = _touches(active_lines, realized, days, i, ref_index)
            yield {
                "asset": asset, "date": day, "decision_at": clock, "end_at": sessions[i + HORIZON][1],
                "features": (*main_features, age), "features_available_at": feature_at,
                "missing_reason": missing, "reference_at": reference["published_at"] if reference else None,
                "reference_close": reference["close"] if reference else None,
                "reference_session": days[ref_index] if reference else None,
                "line_prices": line_prices, "line_touches": touches, "line_touch_details": details,
                **_label(observations, days, sessions, i),
            }


def iter_samples(root, *, state, cutoff=data.HARD_STOP):
    root = pipeline.LAYOUT.delivery_path(root)
    current, roster, files, _, _ = delivery._snapshot(root, cutoff, expanded=True, earlier_roster=True)
    if not state["ready"] or current["delivery_id"] != state["delivery_id"]:
        raise ValueError("T6 gap input changed after registration")
    sessions, members = t6_roster.read(root, roster, current["cutoff"])
    prices, _ = delivery.load_daily(safe_child(root, "T6"), files, expanded=True, include_peers=False)
    yield from build_samples(sessions, members, prices, first_decision=current["daily_training_first_decision"],
                             last_decision=current["last_decision"], cutoff=current["cutoff"])
    if delivery._snapshot(root, cutoff, expanded=True, earlier_roster=True)[0]["delivery_id"] != state["delivery_id"]:
        raise ValueError("T6 gap source manifest changed during sample generation")
