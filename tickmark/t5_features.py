"""Project admitted daily TRI and regular-session minute bars at one T5 review clock."""
from bisect import bisect_left
from datetime import timedelta
from math import fsum
from statistics import pstdev

from . import data, labels, minutes, t4_samples


def _review(value, cutoff):
    clock = minutes._time(value)
    if not clock.date().isoformat() < data._day(cutoff) <= data.HARD_STOP:
        raise ValueError("T5 review crosses the development freeze")
    return clock


def daily_projection(*, asset, decision_at, sessions, prices, source, session_days=None,
                     cutoff=data.HARD_STOP):
    """Use data._load's admitted USD TRI version index and calendar. Pass its sorted days once."""
    clock = _review(decision_at, cutoff)
    day = clock.date().isoformat()
    if not str(source or "").strip() or day not in sessions:
        raise ValueError("T5 daily projection needs its delivery identity and review session")
    days = sorted(sessions) if session_days is None else session_days
    index = bisect_left(days, day) - 1
    known = clock.isoformat()
    # The immediately preceding calendar session must have a released TRI at review.
    if index < 20:
        raise LookupError("insufficient_published_daily_history")
    levels, releases = [], []
    for session in days[index - 20:index + 1]:
        row = data._asof(prices, asset, session, known)
        end = minutes._time(sessions[session][1])
        release = minutes._time(row["published_at"])
        if (row["asset"] != asset or row["session"] != session or row["currency"] != "USD"
                or row["price_basis"] != "as_traded" or not row.get("action_source")
                or not end <= release <= clock):
            raise ValueError("incompatible T5 daily identity, price basis or release")
        levels.append(labels.positive(row["tri_close"]))
        releases.append(release)
    returns = [labels.total_return(a, b) for a, b in zip(levels, levels[1:])]
    return dict(asset=asset, source=source, end_at=end.isoformat(), known_at=max(releases).isoformat(),
                daily_return_1d=returns[-1], daily_volatility_20d=pstdev(returns))


def minute_projection(*, asset, decision_at, session_open, session_close, bars, source,
                      clock_evidence, vintage_evidence, cutoff=data.HARD_STOP):
    """Consume read_minutes' PIT rows or a shared prepare_minutes session index.

    A frozen source supplies the venue, as-traded prices, share units, release clock and
    historical version. Missing observations are explicit in the normalized stream.
    Dollar volume is a close-price-times-shares proxy. No trade price is fabricated.
    """
    clock = _review(decision_at, cutoff)
    if not all(isinstance(value, str) and value.strip() for value in (source, clock_evidence, vintage_evidence)):
        raise ValueError("T5 minutes require a frozen source, clock and historical vintage")
    index = t4_samples.prepare_minutes(asset=asset, session_open=session_open,
                                       session_close=session_close, minutes=bars)
    window = timedelta(minutes=30)
    if (not index.opened + window <= clock < index.closed or (clock - index.opened) % window):
        raise ValueError("T5 decision is outside its regular half-hour grid")
    end = clock
    while end > clock - window and end - window >= index.opened:
        latest = index.get(end - minutes.STEP)
        if latest is not None:
            if latest["status"] == "missing" or not latest.get("published_at"):
                raise LookupError("minute_missing_or_unverified_at_review")
            if minutes._time(latest["published_at"]) <= clock:
                break
        end -= minutes.STEP
    else:
        raise LookupError("insufficient_published_minutes")
    start = end - window
    rows = t4_samples._bars(index, start, 30)
    releases, amounts = [], []
    for row in rows:
        release = t4_samples._admitted(row, asof=clock)
        if row.get("source") != source:
            raise ValueError("T5 minute source does not match its frozen partition")
        volume = labels.number(row["volume"])
        if volume < 0:
            raise ValueError("negative T5 minute shares")
        amounts.append(labels.positive(row["close"]) * volume if row["status"] == "observed" else 0.0)
        releases.append(release)
    if rows[0]["status"] != "observed" or rows[-1]["status"] != "observed":
        raise LookupError("no_executed_trade_at_minute_window_endpoint")
    return dict(asset=asset, source=source, start_at=start.isoformat(), end_at=end.isoformat(),
                known_at=max(releases).isoformat(), clock_evidence=clock_evidence,
                vintage_evidence=vintage_evidence, dollar_volume_basis="sum_minute_close_times_shares_usd",
                minute_return_30m=labels.total_return(labels.positive(rows[0]["open"]),
                                                      labels.positive(rows[-1]["close"])),
                minute_dollar_volume_30m=fsum(amounts))
