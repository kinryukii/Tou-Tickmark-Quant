"""Five-session T6 tail samples from one frozen daily delivery and its minute partitions."""
from bisect import bisect_left, bisect_right
from datetime import timedelta
from functools import lru_cache
from itertools import groupby
import math
import statistics

from . import data, labels, minutes, t1_samples
from .layout import safe_child


OUTPUTS = ("downside", "upside")
FEATURE_VERSION = "t6-split-price-close-rth-observed-v1"
FEATURES = ("daily_price_volatility_20", "overnight_price_gap", "sector_joint_down_frequency_20",
            "log_mean_daily_dollar_volume_20", "observed_minute_mean_log_return",
            "observed_minute_rms_return", "observed_minute_log_mean_dollar_volume", "minute_session_coverage")
MIN_MINUTE_BARS = 30
HORIZON = 5
BASELINE_LOOKBACK = 60
MIN_BASELINE_LABELS = 20


def preflight(root, *, cutoff=data.HARD_STOP):
    root = safe_child(root)
    report = data.preflight(root, cutoff=cutoff)
    report["required_evidence"] = [
        "point-in-time permanent membership and sector benchmark", "regular session decision clocks",
        "versioned as-traded daily OHLCV with named source and effective split history",
        "physically bounded minute partitions with digest, source, price basis, timing, vintage and coverage",
    ]
    report["daily_delivery_id"] = report.get("delivery_id")
    if not safe_child(root, t1_samples.T1_MINUTES).is_file():
        report["missing"].append(t1_samples.T1_MINUTES)
    if report["missing"]:
        report.update(ready=False, status="waiting_for_data")
        return report
    try:
        _, limit, identity, parts = t1_samples._delivery(root, cutoff, require_cash_basis=False)
    except (KeyError, ValueError, TypeError, OSError) as error:
        return {**report, "ready": False, "status": "waiting_for_data", "missing": [str(error)]}
    return {**report, "cutoff": limit, "delivery_id": identity,
            "minute_partitions": sum(map(len, parts.values()))}


def _quantile(values, q):
    """Linear interpolation between empirical order statistics."""
    ordered = sorted(values)
    at = (len(ordered) - 1) * q
    left = int(at)
    return ordered[left] + (at - left) * (ordered[math.ceil(at)] - ordered[left])


def _price_returns(bars):
    return [labels.total_return(previous["close"], current["split_ratio"] * current["close"])
            for previous, current in zip(bars, bars[1:])]


def _daily_features(prices, asset, peer, days, i, clock):
    if i < 20:
        raise LookupError("insufficient 20-session risk history")
    dates = days[i-20:i+1]
    own = [data._asof(prices, asset, day, clock) for day in dates]
    sector = [data._asof(prices, peer, day, clock) for day in dates]
    own_returns, peer_returns = _price_returns(own), _price_returns(sector)
    current = own[-1]
    gap = labels.total_return(own[-2]["close"], current["split_ratio"] * current["open"])
    joint_down = sum(a < 0 and b < 0 for a, b in zip(own_returns, peer_returns)) / 20
    turnover = statistics.mean(bar["close"] * bar["volume"] for bar in own[1:])
    values = [statistics.pstdev(own_returns), gap, joint_down, math.log1p(turnover)]
    released = max(bar["published_at"] for bars in (own, sector) for bar in bars)
    stress = None
    if i >= 21:
        try:
            previous = data._asof(prices, peer, days[i-21], clock)
        except LookupError:
            pass
        else:
            prior_returns = _price_returns([previous, sector[0]]) + peer_returns[:-1]
            stress = peer_returns[-1] < _quantile(prior_returns, .1)
    return values, released, stress


def _realized(prices, asset, days, sessions, i):
    """Freeze reference at that decision; use the first complete-day vintage of each future bar."""
    day = days[i]
    try:
        anchor = data._asof(prices, asset, day, sessions[day][2])
        future = [data._initial(prices, asset, d) for d in days[i+1:i+1+HORIZON]]
    except LookupError as error:
        return {}, None, str(error)
    if len(future) != HORIZON:
        return {}, None, "incomplete five-session outcome"
    reference = anchor["close"]
    split_units = 1.0
    lows, highs = [], []
    for bar in future:
        split_units *= bar["split_ratio"]
        if bar["low"] is not None:
            lows.append(bar["low"] * split_units)
        if bar["high"] is not None:
            highs.append(bar["high"] * split_units)
    realized = labels.excursions(reference, min([reference, *lows]), max([reference, *highs]))
    if len(lows) < HORIZON:
        del realized["downside"]
    if len(highs) < HORIZON:
        del realized["upside"]
    maturity = max([anchor["published_at"], *(bar["published_at"] for bar in future)])
    return realized, maturity, "" if len(realized) == 2 else "incomplete five-session OHLC extrema"


def _baselines(outcome, i, clock):
    # Last 60 eligible origin sessions; no current or future outcome can enter.
    stop = i - HORIZON + 1
    history = {name: [] for name in OUTPUTS}
    for j in range(max(0, stop - BASELINE_LOOKBACK), max(0, stop)):
        results, known_at, _ = outcome(j)
        if known_at is not None and known_at <= clock:
            for name, value in results.items():
                history[name].append(value)
    return {name: _quantile(values, q) if len(values) >= MIN_BASELINE_LABELS else None
            for (name, values), q in zip(history.items(), (.1, .9))}


def _session_bars(session):
    op, close = (labels.timestamp(clock) for clock in session[:2])
    if op.second or op.microsecond or close.second or close.microsecond or close <= op:
        raise ValueError("off-grid regular session clocks")
    return int((close - op) / minutes.STEP)


def _observed_features(quotes, expected, source_label):
    count = 0
    sum_returns = sum_squares = turnover = 0.0
    previous_close = previous_end = None
    for stamp, quote in quotes:
        if quote["source"] != source_label:
            raise ValueError("minute row feed differs from frozen source label")
        close = float(quote["close"])
        # Missing intervals contribute no observations or price movement.
        base = previous_close if previous_end == stamp else float(quote["open"])
        log_return = math.log(close / base)
        sum_returns += log_return
        sum_squares += log_return * log_return
        turnover += close * float(quote["volume"])
        previous_close, previous_end = close, stamp + minutes.STEP
        count += 1
    if count < MIN_MINUTE_BARS:
        return None, count, "insufficient_observed_minutes"
    values = [sum_returns / count, math.sqrt(sum_squares / count), math.log1p(turnover / count),
              count / expected]
    return values, count, "complete" if count == expected else "partial"


def _asset_minutes(parts, sessions, active, limit, block_size):
    """Stream one daily summary at a time, from one certified asset partition at a time."""
    boundary = labels.timestamp(limit + "T00:00:00+00:00")
    for part in parts:
        first, last, path, entry, profile = part
        active_days = active[bisect_left(active, first):bisect_right(active, last)]
        if not active_days:
            continue
        t1_samples._verify_minute(part)
        delay = timedelta(microseconds=math.ceil(profile["publication_delay_seconds"] * 1_000_000))
        windows = []
        for day in active_days:
            op, close, decision = map(labels.timestamp, sessions[day])
            _session_bars(sessions[day])
            # A start-labelled bar is admissible when its end plus the attested
            # publication delay is no later than this individual day's decision.
            last_end = min(close, (decision - delay).replace(second=0, microsecond=0))
            if op < last_end:
                windows.append((op, last_end))
        if not windows:
            continue
        quotes = minutes._quotes(path, source=entry["source"], asset=entry["asset"], quarter=entry["quarter"],
                                 year=int(first[:4]), first=windows[0][0], last=windows[-1][1], limit=boundary,
                                 label=profile["bar_label"], block=block_size, windows=windows)
        for day, group in groupby(quotes, key=lambda pair: str(pair[1]["session"])):
            yield day, _observed_features(group, _session_bars(sessions[day]), profile["source_label"])


def prepare_t6(root, *, cutoff=data.HARD_STOP, block_size=2048):
    """Return one compact PIT row per active research security/decision, even on missing input."""
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError("invalid T6 minute chunk size")
    root = safe_child(root)
    manifest, limit, identity, parts = t1_samples._delivery(root, cutoff, require_cash_basis=False)
    daily, _, sessions, members, prices = data._load(root, limit, risk_prices=True)
    if daily != manifest:
        raise ValueError("daily delivery changed during T6 admission")
    days = sorted(sessions)
    first, last = data._day(manifest["first_decision"]), data._day(manifest["last_decision"])
    if first not in sessions or last not in sessions or first > last or len(days) <= HORIZON or last > days[-HORIZON-1]:
        raise ValueError("calendar cannot cover the declared T6 decisions and five-session endpoints")
    rows = []
    decisions = range(days.index(first), days.index(last) + 1)
    for asset, versions in sorted(members.items()):
        # A rolling baseline repeatedly asks for the same frozen historical label.
        # Keep only the relevant window for this security, never a second sample panel.
        @lru_cache(maxsize=BASELINE_LOOKBACK + HORIZON + 1)
        def outcome(j):
            return _realized(prices, asset, days, sessions, j)

        active = {}
        for i in decisions:
            day = days[i]
            member = data._membership(versions, day, sessions[day][2])
            if member is not None:
                active[day] = (i, member)
        partitions = parts.get(asset, ())
        summaries = _asset_minutes(partitions, sessions, list(active), limit, block_size)
        head = next(summaries, None)
        for day, (i, member) in active.items():
            clock = sessions[day][2]
            expected = _session_bars(sessions[day])
            if head is not None and head[0] == day:
                minute, count, minute_status = head[1]
                head = next(summaries, None)
            else:
                covered = any(p[0] <= day <= p[1] for p in partitions)
                minute, count = None, 0
                minute_status = "insufficient_observed_minutes" if covered else "no_partition"
            daily_values, daily_at, stress = None, None, None
            reasons = []
            try:
                daily_values, daily_at, stress = _daily_features(prices, asset, member["benchmark"], days, i, clock)
            except LookupError as error:
                reasons.append(str(error))
            if minute is None:
                reasons.append("minute_" + minute_status)
            features, available = None, None
            if daily_values is not None and minute is not None:
                features = [*daily_values, *minute]
                # Observed coverage and missing intervals are evaluated at the decision clock.
                available = max(daily_at, clock, member["published_at"])
            realized, maturity, label_reason = outcome(i)
            rows.append(dict(asset=asset, sample_id=f"T6|{asset}|{clock}", target="T6", unit="return",
                             benchmark="decision_reference", sector_benchmark=member["benchmark"],
                             market="US", sector=member["sector"],
                             decision_at=clock, available_at=sessions[days[i+1]][0], end_at=sessions[days[i+HORIZON]][1],
                             clock="daily_close_plus_five_minutes", horizon="5_sessions", delivery_id=identity,
                             features=features, features_available_at=available, missing_reason="; ".join(reasons),
                             feature_version=FEATURE_VERSION, daily_ready=daily_values is not None,
                             minute_ready=minute is not None, minute_status=minute_status,
                             minute_window_bars=count, minute_session_bars=expected, stress_at_decision=stress,
                             downside=realized.get("downside"), upside=realized.get("upside"),
                             label_available_at=maturity, label_missing_reason=label_reason,
                             baselines=_baselines(outcome, i, clock)))
    return sorted(rows, key=lambda r: (r["decision_at"], r["asset"]))


def output_rows(rows, output):
    if output not in OUTPUTS:
        raise ValueError("unknown T6 direction: " + str(output))
    for row in rows:
        y = row[output]
        yield {**row, "sample_id": row["sample_id"] + "|" + output,
               "label_version": "t6-five-session-first-vintage-" + output + "-v1",
               "simple_baseline": row["baselines"][output], "y": y,
               "label_available_at": row["label_available_at"] if y is not None else None,
               "label_missing_reason": "" if y is not None else row["label_missing_reason"]}
