"""T6 on vintages actually published by each 2025 decision; inputs come from an admitted delivery."""
from datetime import date, timedelta
from functools import lru_cache
import math

from . import data, labels, t6_samples as common


FEATURE_VERSION = "t6-as-published-daily-minute60-hhi-age-v2"
FEATURES = (*common.FEATURES[:6], "mean_observed_daily_volume_hhi", "minute_window_calendar_coverage",
            "reference_age_days", "daily_age_days", "minute_age_days")
MINUTE_LOOKBACK = 60
DAILY_FEATURES = (*FEATURES[:4], *FEATURES[-3:-1])
EWMA_DAYS = 20
EWMA_DECAY = .94
_EWMA_WEIGHTS = tuple(EWMA_DECAY ** lag for lag in reversed(range(EWMA_DAYS)))
_EWMA_WEIGHT_SUM = sum(_EWMA_WEIGHTS)
LABEL_VERSION = "t6-five-session-extrema-from-last-published-close-split-v1"
OUTPUTS = common.OUTPUTS


def _bounded_prices(prices, sessions, limit):
    # Reuse unchanged records and tuples. Only a changed timestamp needs a new mapping.
    out = {}
    for (asset, day), versions in prices.items():
        if day not in sessions or day >= limit:
            raise ValueError("Daily partition outside admitted calendar")
        normalized = []
        for row in versions:
            published = data._stamp(row["published_at"])
            if published < sessions[day][1] or published[:10] >= limit:
                raise ValueError("Daily publication outside the admitted window")
            if normalized and published <= normalized[-1]["published_at"]:
                raise ValueError("Daily versions must have unique increasing publication times")
            if row.get("price_basis", "as_traded") != "as_traded":
                raise ValueError("T6 vintage prices must use verified as-traded units")
            changes = {} if published == row["published_at"] else {"published_at": published}
            for field in ("open", "high", "low", "close", "split_ratio", "volume"):
                value = row.get(field)
                if value is None:
                    if field not in row:
                        changes[field] = None
                    continue
                num = labels.number(value) if field == "volume" else labels.positive(value)
                if num < 0:
                    raise ValueError("Negative daily volume")
                if type(value) not in (float, int):
                    changes[field] = num
            bar = {**row, **changes} if changes else row
            low, high = bar["low"], bar["high"]
            for value in (bar["open"], bar["close"], high):
                if (value is not None and ((low is not None and value < low)
                                           or (high is not None and value > high))):
                    raise ValueError("Inconsistent daily OHLC range")
            normalized.append(bar)
        if normalized:
            out[asset, day] = normalized
    return out


def _minute_records(records, sessions, limit, asset):
    by_release = []
    seen = set()
    for r in records:
        day = data._day(r["observation_session"])
        released = data._stamp(r["available_at_utc"])
        if day >= limit or released[:10] >= limit or r.get("asset", asset) != asset:
            raise ValueError("Minute version outside the admitted identity or window")
        if (released < sessions[day][1] if day in sessions else released[:10] <= day):
            raise ValueError("Historical full-session summary requires release after its session")
        key = day, released
        if key in seen:
            raise ValueError("Conflicting minute versions at one release time")
        seen.add(key)
        count, expected, vector = r["minute_count"], r["expected_minutes"], r["features"]
        source, version = r["source_symbol"], r["upstream_lfs_sha256"]
        if (not source or not version or not r.get("tape_sha256")
                or type(count) is not int or type(expected) is not int or not 0 <= count <= expected
                or expected <= 0):
            raise ValueError("Incomplete minute version or coverage evidence")
        if vector is not None and (len(vector) != 4 or not all(math.isfinite(x) for x in vector)
                                   or count < common.MIN_MINUTE_BARS or vector[1] < 0
                                   or not 1 / count - 1e-12 <= vector[2] <= 1 + 1e-12
                                   or not math.isclose(vector[3], count / expected)):
            raise ValueError("Invalid vintage minute summary")
        by_release.append((released, day, r))
    return sorted(by_release, key=lambda event: event[:2])


def _minute_window(visible, asset, days, positions, expected_prefix):
    if not visible:
        return None
    end = max(visible)
    last = positions[end]
    first = max(0, last + 1 - MINUTE_LOOKBACK)
    eligible = [(d, visible[d][1]) for d in days[first:last+1] if d in visible]
    observed = sum(r["minute_count"] for _, r in eligible)
    expected = expected_prefix[last+1] - expected_prefix[first]
    vector = [sum(r["minute_count"] * r["features"][0] for _, r in eligible) / observed,
              math.sqrt(sum(r["minute_count"] * r["features"][1] ** 2 for _, r in eligible) / observed),
              sum(r["features"][2] for _, r in eligible) / len(eligible), observed / expected]
    return {"last": end, "first": days[first], "sessions": last+1-first, "vector": vector,
            "observed": observed, "expected": expected, "latest": visible[end][1],
            "components": tuple((asset, d, r["tape_sha256"], r["minute_count"]) for d, r in eligible)}


def _reference(prices, asset, days, i, clock):
    for j in range(i, -1, -1):
        for row in reversed(prices.get((asset, days[j]), ())):
            if row["published_at"] <= clock:
                if row.get("close") is not None:
                    return j, row
                break
    return None, None


def _latest_daily(prices, asset, peer, days, i, clock):
    for j in range(i, 19, -1):
        own = prices.get((asset, days[j]))
        sector = prices.get((peer, days[j]))
        if not own or not sector or max(own[0]["published_at"], sector[0]["published_at"]) > clock:
            continue
        try:
            values, stamp, stress = common._daily_features(prices, asset, peer, days, j, clock)
        except LookupError:
            continue
        except TypeError:
            # Stress uses one optional earlier peer close. A missing stress scalar cannot discard
            # an otherwise complete feature window. Missing required OHLCV still skips this end.
            try:
                values, stamp, stress = common._daily_features(prices, asset, peer, days[j-20:j+1], 20, clock)
            except (LookupError, TypeError):
                continue
        return days[j], values, stamp, stress
    return None, None, None, None


def _outcome(prices, asset, days, sessions, i, reference_index, reference):
    values, maturities, reasons = {}, {}, {}
    for side, field in (("downside", "low"), ("upside", "high")):
        if reference is None or i + common.HORIZON >= len(days):
            reasons[side] = "missing_decision_reference_or_horizon"
            continue
        anchor = reference["close"]
        levels, ratio, released = [], 1.0, reference["published_at"]
        for j in range(reference_index + 1, i + common.HORIZON + 1):
            # Bridge split units from the stale reference. Only sessions after the decision enter extrema.
            realized = j > i
            r = next((v for v in prices.get((asset, days[j]), ())
                      if v.get("split_ratio") is not None and (not realized or v.get(field) is not None)), None)
            if r is None:
                reasons[side] = "missing_split_bridge_or_five_session_" + field
                break
            ratio *= r["split_ratio"]
            released = max(released, r["published_at"])
            if realized:
                levels.append(r[field] * ratio)
        else:
            lo = min(anchor, *levels) if side == "downside" else anchor
            hi = max(anchor, *levels) if side == "upside" else anchor
            values[side] = labels.excursions(anchor, lo, hi)[side]
            maturities[side] = max(released, sessions[days[i + common.HORIZON]][1])
    return values, maturities, reasons


def _ewma_scale(prices, asset, days, reference_index, clock):
    if reference_index is None or reference_index < EWMA_DAYS:
        return None
    try:
        bars = [data._asof(prices, asset, day, clock)
                for day in days[reference_index - EWMA_DAYS:reference_index + 1]]
        returns = common._price_returns(bars)
    except (LookupError, TypeError):
        return None
    weighted_variance = sum(weight * value ** 2 for weight, value in zip(_EWMA_WEIGHTS, returns))
    return math.sqrt(weighted_variance / _EWMA_WEIGHT_SUM) or None


def _baselines(outcome, i, clock, scale=None):
    stop = max(0, i - common.HORIZON + 1)
    current = scale(i) if scale is not None else None
    histories = {side: [] for side in OUTPUTS}
    normalized = {side: [] for side in OUTPUTS}
    for j in range(max(0, stop - common.BASELINE_LOOKBACK), stop):
        values, times, _ = outcome(j)
        mature = {side: value for side, value in values.items() if times[side] <= clock}
        historical = scale(j) if current is not None and mature else None
        for side, value in mature.items():
            histories[side].append(value)
            if historical is not None:
                normalized[side].append(value / historical)

    bases, adjusted = {}, {}
    for side, q in zip(OUTPUTS, (.1, .9)):
        history = histories[side]
        bases[side] = common._quantile(history, q) if len(history) >= common.MIN_BASELINE_LABELS else None
        values = normalized[side]
        adjusted[side] = None
        if len(values) >= common.MIN_BASELINE_LABELS:
            prediction = current * common._quantile(values, q)
            adjusted[side] = max(-1., min(0., prediction)) if side == "downside" else max(0., prediction)
    return bases, adjusted


def prepare_vintage(sessions, members, prices, minute_summaries, *, first_decision, last_decision,
                    delivery_id, cutoff=data.HARD_STOP, peer_members=None, study_features=False):
    """Join bounded, producer-attested mappings. Remain in the research universe when features are absent."""
    if not delivery_id or not ("2025-01-01" <= first_decision <= last_decision < data._day(cutoff) <= data.HARD_STOP):
        raise ValueError("T6 vintage decisions require an admitted 2025 development window")
    clocks = {}
    for day, raw in sessions.items():
        if data._day(day) >= cutoff:
            raise ValueError("Session outside the development boundary")
        op, cl, decision = map(data._stamp, raw)
        if (not op[:10] == cl[:10] == decision[:10] == day or not op < cl < decision
                or labels.timestamp(decision) - labels.timestamp(cl) != timedelta(minutes=5)):
            raise ValueError("Decision must be five minutes after that regular-session close")
        clocks[day] = (op, cl, decision)
    days = sorted(clocks)
    if first_decision not in clocks or last_decision not in clocks or days.index(last_decision) + common.HORIZON >= len(days):
        raise ValueError("Need the five real sessions after every requested decision before cutoff")
    first, last = days.index(first_decision), days.index(last_decision)
    positions = {d: i for i, d in enumerate(days)}
    expected_prefix = [0]
    for day in days:
        expected_prefix.append(expected_prefix[-1] + common._session_bars(clocks[day]))
    prices = _bounded_prices(prices, clocks, cutoff)
    priced_assets = {asset for asset, _ in prices}
    empty_baselines = {side: None for side in OUTPUTS}
    dates = {d: date.fromisoformat(d) for d in days}
    def age(day, source_day):
        return (dates[day] - date.fromisoformat(source_day)).days if source_day else None

    rows = []
    for asset, records in sorted(members.items()):
        priced = asset in priced_assets
        roster = []
        for member in records:
            pub = data._stamp(member["published_at"])
            if pub[:10] >= cutoff:
                raise ValueError("Membership publication outside development boundary")
            roster.append(member if pub == member["published_at"] else {**member, "published_at": pub})

        @lru_cache(maxsize=common.BASELINE_LOOKBACK + common.HORIZON + 2)
        def anchor(i):
            return _reference(prices, asset, days, i, clocks[days[i]][2]) if priced else (None, None)

        @lru_cache(maxsize=common.BASELINE_LOOKBACK + common.HORIZON + 2)
        def outcome(i):
            return _outcome(prices, asset, days, clocks, i, *anchor(i))

        @lru_cache(maxsize=common.BASELINE_LOOKBACK + common.HORIZON + 2)
        def scale(i):
            return _ewma_scale(prices, asset, days, anchor(i)[0], clocks[days[i]][2])

        peer_versions = []
        for record in (peer_members or {}).get(asset, ()):
            stamp = data._stamp(record["published_at"])
            if stamp[:10] >= cutoff:
                raise ValueError("Peer classification publication outside development")
            peer_versions.append({**record, "published_at": stamp})
        events = iter(_minute_records(minute_summaries.get(asset, ()), clocks, cutoff, asset))
        event = next(events, None)
        published_minutes = {}
        freshest_minute = window = minute_pub = None
        for i in range(first, last + 1):
            day = days[i]
            clock = clocks[day][2]
            changed = False
            while event is not None and event[0] <= clock:
                pub, observed, r = event
                if observed not in positions or r["expected_minutes"] != common._session_bars(clocks[observed]):
                    raise ValueError("Minute day or expected RTH minutes disagree with admitted calendar")
                changed, minute_pub = True, pub
                if freshest_minute is None or observed >= freshest_minute[0]:
                    freshest_minute = (observed, pub, r)
                if r["features"] is None:
                    published_minutes.pop(observed, None)
                else:
                    published_minutes[observed] = (pub, r)
                event = next(events, None)
            if changed:
                window = _minute_window(published_minutes, asset, days, positions, expected_prefix)
            member = data._membership(roster, day, clock)
            if member is None:
                continue
            if peer_members is not None:
                industry = data._membership(peer_versions, day, clock)
                member = {**member, "sector": industry["sector"] if industry else "unclassified",
                          "benchmark": industry["benchmark"] if industry else None,
                          "published_at": max(member["published_at"], industry["published_at"]) if industry else member["published_at"]}
            reference_index, ref = anchor(i)
            reference_day = days[reference_index] if ref is not None else None
            peer = member.get("benchmark")
            daily_day, daily, daily_pub, stress = (_latest_daily(prices, asset, peer, days, i, clock)
                                                  if priced and peer in priced_assets else (None, None, None, None))
            minute_day = window["last"] if window else None
            minute = window["latest"] if window else None
            ages = [age(day, d) for d in (reference_day, daily_day, minute_day)]
            reasons = []
            if ref is None:
                reasons.append("no_published_reference")
            if daily is None:
                reasons.append("no_contiguous_published_daily_and_peer_history" if peer else "no_published_sector_benchmark")
            daily_reason = "; ".join(reasons) if study_features else None
            if minute is None:
                reasons.append(freshest_minute[2].get("missing_reason") or "no_verified_published_minute_window"
                               if freshest_minute else "no_published_minute_window")
            features, feature_at = None, None
            if not reasons:
                features = [*daily, *window["vector"], *ages]
                feature_at = max(ref["published_at"], daily_pub, minute_pub, member["published_at"])
            values, times, missing = outcome(i)
            evidence = minute if minute else (freshest_minute[2] if freshest_minute else None)
            count = window["observed"] if window else (evidence["minute_count"] if evidence else 0)
            expected = window["expected"] if window else (evidence["expected_minutes"] if evidence else 0)
            minute_status = ("complete" if count == expected else "partial") if minute else "not_available"
            baselines, adjusted = (_baselines(outcome, i, clock, scale if study_features else None)
                                   if priced else (empty_baselines, empty_baselines))
            study = {}
            if study_features:
                study = dict(daily_features=[*daily, *ages[:2]] if not daily_reason else None,
                             daily_features_available_at=(
                                 max(ref["published_at"], daily_pub, member["published_at"])
                                 if not daily_reason else None),
                             daily_missing_reason=daily_reason,
                             ewma_baseline_down=adjusted["downside"], ewma_baseline_up=adjusted["upside"])
            rows.append(dict(
                asset=asset, sample_id=f"T6|{asset}|{clock}", target="T6", unit="return", market="US",
                sector=member.get("sector") or "unknown", benchmark="last_published_decision_reference", sector_benchmark=peer,
                decision_at=clock, available_at=clocks[days[i+1]][0], end_at=clocks[days[i+common.HORIZON]][1],
                clock="daily_close_plus_five_minutes", horizon="5_sessions", delivery_id=delivery_id,
                feature_version=FEATURE_VERSION, features=features, features_available_at=feature_at,
                reference_session=reference_day, reference_close=ref["close"] if ref else None, reference_age_days=ages[0],
                reference_published_at=ref["published_at"] if ref else None, daily_session=daily_day,
                daily_age_days=ages[1], daily_published_at=daily_pub, minute_session=minute_day,
                minute_age_days=ages[2], minute_published_at=minute_pub,
                minute_source=(minute.get("source") or minute["source_symbol"]) if minute else None,
                minute_source_symbol=minute["source_symbol"] if minute else None,
                minute_version=minute["upstream_lfs_sha256"] if minute else None,
                minute_tape_sha256=minute["tape_sha256"] if minute else None,
                minute_window_first=window["first"] if window else None,
                minute_window_sessions=window["sessions"] if window else 0,
                minute_components=window["components"] if window else (),
                minute_observed_sessions=len(window["components"]) if window else 0,
                latest_minute_session=freshest_minute[0] if freshest_minute else None,
                latest_minute_reason=freshest_minute[2].get("missing_reason") if freshest_minute else None,
                daily_ready=daily is not None, minute_ready=minute is not None, minute_status=minute_status,
                minute_window_bars=count, minute_session_bars=expected, stress_at_decision=stress,
                missing_reason="; ".join(reasons), downside=values.get("downside"), upside=values.get("upside"),
                label_available_at=max(times.values(), default=None), label_available_by_output=times,
                label_missing_reason="; ".join(sorted(set(missing.values()))), label_missing_by_output=missing,
                baselines=baselines, **study))
    return sorted(rows, key=lambda row: (row["decision_at"], row["asset"]))


def output_rows(rows, output):
    for row in common.output_rows(rows, output):
        yield {**row, "label_version": LABEL_VERSION + "-" + output,
               "label_available_at": row["label_available_by_output"].get(output),
               "label_missing_reason": row["label_missing_by_output"].get(output, "")}
