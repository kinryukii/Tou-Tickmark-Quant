"""Explicit T6 releases for the shared T7/M4 account. No file discovery, fitting or order authority."""
from functools import lru_cache
from math import sqrt

from . import account, data, labels, storage, t4_routing as timing, t6_open_history as gaps, t6_vintage as vintage

SCHEMA = "t6-overnight-release-v1"
OFF = "t6_no_added_stop_v1"
Q05 = "t6_stock_q05_rms20_v1"
EARLY = "t6_stock_q05_first_review_v1"
POOLED = "t6_oof_d_rms20_v1"
MODES = (OFF, Q05, EARLY, POOLED)
MIN_RETURNS = 15
DELAY = timing.clock.execution


def register(commands):
    cli = commands.add_parser("t6-backtest", help="describe the T6 overnight component (read-only)")
    cli.add_subparsers(dest="action", required=True).add_parser("describe")


def describe():
    return dict(schema=SCHEMA, target="T6", cutoff_exclusive=data.HARD_STOP, candidate=Q05,
                controls=[OFF, EARLY], optional_challenger=POOLED, activation="explicit registration only",
                freeze="previous regular close + 5 minutes", lookback=gaps.LOOKBACK,
                minimum_pairs=gaps.MIN_PAIRS, recent_sessions=gaps.STALE_SESSIONS, quantile=.05,
                trigger="confirmed next regular open <= effective stop, in common share units",
                high_open="Q95 and Q90 diagnostic only, ordinary T4 timing unchanged",
                recovery=dict(metric="close return RMS", sessions=vintage.EWMA_DAYS,
                              decay=vintage.EWMA_DECAY, minimum_returns=MIN_RETURNS,
                              test="at or below last pre-trigger RMS, then a fresh T7 review"),
                delay_minutes=[DELAY.NORMAL_DELAY, DELAY.STRESS_DELAY], order_owner="T7",
                ledger="M4", comparison="T8", trade_authority=False, fitting=False,
                evidence="exploratory development candidate, volume-capped minute simulation")


def _visible(versions, close, at, published):
    # Inspect publication clocks before the payload. Never substitute the prior bar for a missing day.
    chosen = last = None
    for item in versions:
        stamp = published(item["published_at"])
        if stamp > at:
            break
        if stamp < close or last is not None and stamp <= last:
            raise ValueError("Invalid T6 daily publication sequence")
        chosen, last = item, stamp
    if chosen is None:
        return None
    if chosen.get("currency", "USD") != "USD" or chosen.get("price_basis") != "as_traded":
        raise ValueError("T6 requires USD as-traded daily prices")
    return {k: labels.positive(chosen[k]) if chosen.get(k) is not None else None
            for k in ("open", "close", "split_ratio")}


def _rms(bars):
    window = bars[-(vintage.EWMA_DAYS+1):]
    weights = vintage._EWMA_WEIGHTS[-(len(window)-1):]
    used = numerator = denominator = 0
    for prev, cur, w in zip(window, window[1:], weights):
        if not (prev and cur and prev["close"] and cur["close"] and cur["split_ratio"]):
            continue
        ret = labels.total_return(prev["close"], cur["close"] * cur["split_ratio"])
        numerator += w * ret * ret
        denominator += w
        used += 1
    return used, sqrt(numerator / denominator) if used >= MIN_RETURNS else None


def _price(close, fraction):
    # Remove binary interpolation noise before an inclusive Decimal barrier comparison.
    return format(close * (1. + labels.number(fraction)), ".15g")


class History:
    """Index an admitted calendar once. Prices are caller-owned, ordered point-in-time versions."""
    def __init__(self, sessions, prices, *, source_id, cutoff=data.HARD_STOP):
        if not isinstance(source_id, str) or not source_id.strip() or data._day(cutoff) > data.HARD_STOP:
            raise ValueError("Missing T6 source or unsafe cutoff")
        self.source_id, self.cutoff, self.prices = source_id, cutoff, prices
        # Calendar and daily deliveries repeat the same clocks across assets and rolling windows.
        self._published = lru_cache(maxsize=512)(data._stamp)
        self.days = sorted(sessions)
        self.index = {d: i for i, d in enumerate(self.days)}
        self.sessions = {}
        for d in self.days:
            if data._day(d) >= cutoff:
                raise ValueError("T6 calendar exceeds the frozen boundary")
            opened, closed, decision = map(data._stamp, sessions[d])
            if (not opened[:10] == closed[:10] == decision[:10] == d or not opened < closed
                    or timing.instant(decision) != timing.instant(closed) + 5 * timing.MINUTE):
                raise ValueError("T6 needs the regular close plus five minutes")
            self.sessions[d] = opened, closed, decision

    def bind(self, row, *, authorization, pooled=None):
        """Attach a compact forecast, never the full price panel, realized open or future return."""
        if "t6" in row:
            raise ValueError("A T6 release is already bound")
        asset, at = row["asset"], data._stamp(row["decision_at"])
        i = self.index.get(at[:10])
        if i is None or i+1 >= len(self.days) or self.sessions[self.days[i]][2] != at:
            raise ValueError("No adjacent T6 calendar pair at this decision")
        op, end, _ = self.sessions[self.days[i+1]]
        window = self.days[max(0, i-gaps.LOOKBACK):i+1]
        bars = [_visible(self.prices.get((asset, d), ()), self.sessions[d][1], at, self._published)
                for d in window]
        close = bars[-1]["close"] if bars[-1] else None
        pairs = [gaps.signed_gap(a, b) for a, b in zip(bars, bars[1:])]
        ordered = sorted(x for x in pairs if x is not None)
        count, hi, resume, reason = gaps.summarize(ordered, pairs[-gaps.STALE_SESSIONS:])
        used, rms = _rms(bars)
        stop = upper = lower = None
        if close is None:
            reason = "missing_adjacent_close"
        elif not reason:
            q05 = gaps._quantile(ordered, .05)
            if -1 < q05 < 0:
                stop = _price(close, q05)
            else:
                reason = "invalid_lower_tail"
            upper, lower = _price(close, max(0., hi)), _price(close, max(0., resume))
        release = dict(schema=SCHEMA, source_id=self.source_id, cutoff=self.cutoff, asset=asset,
                       sample_id=row["sample_id"], available_at=at, close_at=self.sessions[self.days[i]][1],
                       open_at=op, end_at=end, close=close, pairs=count, returns=used, rms=rms,
                       stop=stop, high=upper, resume=lower, missing=reason,
                       authorization=None if authorization is None else dict(authorization),
                       pooled=None if pooled is None else dict(pooled))
        result = dict(row, t6=dict(release, release_id=storage.digest(release)))
        verify(result, result, self.cutoff)
        return result


def verify(row, meta, cutoff):
    """Check the small release again when consumed, including its T7 approval and OOF identity."""
    r = meta.get("t6")
    if not r or r.get("schema") != SCHEMA or not r.get("source_id") or r["cutoff"] != cutoff:
        raise ValueError("Missing or incompatible T6 release")
    if storage.digest({k:v for k,v in r.items() if k != "release_id"}) != r["release_id"]:
        raise ValueError("Changed T6 release")
    at = timing.instant(r["available_at"])
    day = meta["execution_day"]
    op, end = timing.session(day["open_at"], day["close_at"], cutoff)
    earliest = row.get("earliest") or timing.instant(row["available_at"])
    if (not r["asset"] or r["asset"] != row["asset"] or r["asset"] != day["asset"]
            or r["sample_id"] != row["sample_id"] or timing.instant(row["decision_at"]) != at
            or at != timing.instant(r["close_at"]) + 5*timing.MINUTE or not at.date() < op.date()
            or op != timing.instant(r["open_at"]) or end != timing.instant(r["end_at"])
            or not op <= earliest < end or day["currency"] != "USD" or day["price_basis"] != "as_traded"
            or meta.get("end_at") and timing.instant(meta["end_at"]).date().isoformat() >= cutoff):
        raise ValueError("T6 release differs from the instrument, units or session")
    review = meta.get("review") or {}
    if review.get("risk") or review.get("protection") or day.get("risk_events"):
        raise ValueError("Do not combine generated T6 actions and manual risk events")
    auth = r["authorization"]
    if auth is not None:
        required = {"available_at", "rule_id", "trigger", "quantity", "limit_price"}
        if set(auth) - {"loss_floor"} != required or auth["trigger"] != "open":
            raise ValueError("T6 requires a prior T7 opening authorization")
        from . import t7_review
        t7_review.validate_protection(auth, at)
        if "loss_floor" in auth:
            floor = account.positive(auth["loss_floor"])
            if r["close"] is not None and floor >= account.positive(r["close"]):
                raise ValueError("T7 loss floor must be below the close")
    model = r["pooled"]
    if model is not None:
        if (set(model) != {"kind","method","asset","decision_at","available_at","trained_through",
                           "fold_id","model_id","source_id","q05"}
                or model["kind"] != "oof" or model["method"] != "D" or model["asset"] != row["asset"]
                or timing.instant(model["decision_at"]) != at or timing.instant(model["available_at"]) > at
                or data._day(model["trained_through"]) >= at.date().isoformat()
                or not all(model[k] for k in ("fold_id", "model_id", "source_id"))
                or not -1 < labels.number(model["q05"]) < 0):
            raise ValueError("Incompatible T6 D out-of-fold forecast")
    return r


def registrations(template, *, include_pooled=False):
    """Hold the T7 risk-budget input fixed. Change only the registered overnight intervention."""
    from . import t8_portfolio
    base = [b for b in template["branches"] if b["role"] == "complete"]
    if (len(base) != 1 or template["schema"] != t8_portfolio.SCHEMA
            or "common_support" in template or "t6_budget_source" in template
            or base[0]["components"]["T4"] not in timing.MODES
            or template.get("execution_model", account.VOLUME_CAPPED) != account.VOLUME_CAPPED):
        raise ValueError("T6 needs a single complete T7 template with volume-capped minute execution")
    full = base[0]
    settings = {k:v for k,v in template.items() if k not in ("study_id", "branches")}
    settings.update(execution_model=account.VOLUME_CAPPED, paired_component="T6",
                    t6_budget_source=full["components"]["T6"])

    def branch(role, mode):
        return dict(full, role=role, name=mode, replaced=None, components=dict(full["components"], T6=mode))

    def pair(control, candidate):
        spec = dict(settings, branches=[branch("baseline", control), branch("complete", candidate)])
        return dict(spec, study_id="t6_" + storage.digest(spec))

    result = [pair(OFF, Q05), pair(EARLY, Q05)]
    if include_pooled:
        result.append(pair(Q05, POOLED))
    return t8_portfolio.bind_family(result)


def execute(project, args):
    if args.action == "describe":
        return describe()
    raise ValueError("Only static T6 component metadata is available")
