"""Target economics. Returns and portfolio weights use fractions (0.01 means 1%)."""
from math import isclose, isfinite
from datetime import datetime, timedelta, timezone

TARGETS = {
    "T1": ("5 sessions", "own and cash-relative total return", "return", "cash"),
    "T2": ("5 sessions", "industry minus parent total return", "return", "parent"),
    "T3": ("5 sessions", "security minus sector total return", "return", "historical sector"),
    "T4": ("immediate or 10 minutes later", "immediate execution advantage", "bps", "wait"),
    "T5": ("next session, same review clock", "hold minus sell now", "after-tax wealth", "cash path"),
    "T6": ("5 sessions", "downside and upside excursions", "return", "decision reference"),
    "T7": ("decision time", "portfolio targets and feasible trade plans", "fraction of NAV and shares",
           "current account and effective open orders"),
    "T8": ("frozen evaluation period", "portfolio comparison and component attribution",
           "account performance", "same-account benchmark"),
}


LEGACY_CAPACITY_LABEL = ("next 10 minutes", "actual market shares", "shares", "market volume")
LEGACY_ACTION_LABEL = ("5 sessions", "alternative minus maintain", "after-tax wealth", "maintain path")


def number(value):
    value = float(value)
    if not isfinite(value):
        raise ValueError("non-finite input")
    return value


def positive(value):
    value = number(value)
    if value <= 0:
        raise ValueError("expected a positive value")
    return value


def timestamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("timestamp must include timezone")
    return stamp.astimezone(timezone.utc)


def total_return(start, end):
    end = number(end)
    if end < 0:
        raise ValueError("terminal total wealth cannot be negative")
    return end / positive(start) - 1.0


def relative(own_return, benchmark_return):
    return number(own_return) - number(benchmark_return)


def market_return(start, end, cash_return):
    own = total_return(start, end)
    return {"own_return": own, "cash_relative": relative(own, cash_return)}


def sector_return(start, end, parent_start, parent_end):
    return relative(total_return(start, end), total_return(parent_start, parent_end))


def t3_return(start, end, peer_start, peer_end):
    return {"own_return": total_return(start, end),
            "benchmark_return": total_return(peer_start, peer_end),
            "y": sector_return(start, end, peer_start, peer_end)}


def intraday_residual(realized, daily_oof):
    """A residual uses an OOF base prediction for the same instrument and return interval."""
    if (daily_oof["fold"] < 1 or daily_oof["prediction"] is None or
            daily_oof.get("missing_reason") or daily_oof["target"] != "T3"):
        raise ValueError("T3 intraday correction requires a valid daily OOF prediction")
    if any(realized[k] != daily_oof[k] for k in ("asset", "benchmark", "target", "unit")):
        raise ValueError("T3 correction identity mismatch")
    start, end = (timestamp(realized[k]) for k in ("available_at", "end_at"))
    if (start >= end or timestamp(daily_oof["available_at"]) != start or
            timestamp(daily_oof["end_at"]) != end or timestamp(daily_oof["decision_at"]) > start):
        raise ValueError("T3 correction requires the same executable origin and endpoint")
    return relative(realized["y"], daily_oof["prediction"])


def _paired(alternative, baseline, keys):
    for k in keys:
        a, b = alternative[k], baseline[k]
        if k.endswith("_at"):
            a, b = timestamp(a), timestamp(b)
        if a != b:
            raise ValueError("incomparable path snapshots: " + k)
    return number(alternative["net_wealth"]) - number(baseline["net_wealth"])


def execution_bps(immediate, delayed, order_value=None):
    """net_wealth includes fees, residual marked quantities and opportunity costs."""
    if timestamp(delayed["start_at"]) - timestamp(immediate["start_at"]) != timedelta(minutes=10):
        raise ValueError("T4 requires a ten-minute wait")
    keys = ("account_state", "asset", "side", "quantity", "window_minutes",
            "participation", "end_at", "policy", "cost_version", "reference_price")
    if immediate["side"] not in ("buy", "sell") or min(number(immediate[k]) for k in
            ("quantity", "window_minutes", "participation")) <= 0:
        raise ValueError("invalid paired execution terms")
    if number(immediate["participation"]) > 1:
        raise ValueError("participation exceeds market volume")
    reference_value = positive(immediate["reference_price"]) * positive(immediate["quantity"])
    if order_value is not None and not isclose(positive(order_value), reference_value, rel_tol=1e-12):
        raise ValueError("T4 denominator must match the planned order at its decision reference")
    if timestamp(delayed["start_at"]) + timedelta(minutes=number(immediate["window_minutes"])) > timestamp(delayed["end_at"]):
        raise ValueError("endpoint precedes delayed execution window")
    return 10000.0 * _paired(immediate, delayed, keys) / reference_value


def account_difference(alternative, baseline):
    """T5 hold–sell or T8 action–maintain from independently replayed tax-paid states."""
    if alternative["target"] not in {"T5", "T8"}:
        raise ValueError("account difference requires T5 or T8")
    if timestamp(alternative["end_at"]) <= timestamp(alternative["start_at"]):
        raise ValueError("endpoint precedes the decision")
    return _paired(alternative, baseline,
                   ("target", "account_state", "start_at", "end_at", "policy",
                    "cost_version", "tax_version", "currency"))


def excursions(reference, low, high):
    if number(low) < 0 or number(high) < number(low):
        raise ValueError("invalid five-session price range")
    return {"downside": min(0.0, total_return(reference, low)),
            "upside": max(0.0, total_return(reference, high))}


def volume_label(volume, status):
    if status not in {"observed", "zero", "halt", "missing"}:
        raise ValueError("unknown volume status")
    if status == "missing":
        if volume is not None:
            raise ValueError("missing volume must remain missing")
        return None, status
    if volume is None or number(volume) < 0 or not number(volume).is_integer():
        raise ValueError("invalid executed market shares")
    if (status in {"zero", "halt"}) != (number(volume) == 0):
        raise ValueError("volume/status disagreement")
    return int(volume), status
