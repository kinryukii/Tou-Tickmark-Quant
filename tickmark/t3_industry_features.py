"""Point-in-time sector ETF and candidate breadth features for T3 daily replay."""
from collections import defaultdict
from itertools import groupby
from statistics import pstdev

from . import data, labels

FEATURE_VERSION = "t3-historical-sector-context-v1"
FEATURES = (
    "industry_etf_ret_5", "industry_etf_ret_20", "industry_etf_volatility_20",
    "industry_member_breadth_1", "industry_member_dispersion_1", "industry_member_coverage_1",
)


def _closes(prices, asset, days, clock):
    bars = [data._asof(prices, asset, day, clock) for day in days]
    if days[0] < bars[-1]["tri_segment_start"]:
        raise LookupError("incomplete continuous return history")
    return [bar["tri_close"] for bar in bars]


def _industry_features(prices, benchmark, dates, clock, members):
    context = dict(features=None, features_available_at=None, missing_reason=None,
                   member_count=len(members), observed_member_count=0)
    daily_returns = []
    if len(dates) >= 2:
        for asset in members:
            try:
                previous, current = _closes(prices, asset, dates[-2:], clock)
            except LookupError:
                continue
            daily_returns.append(labels.total_return(previous, current))
    context["observed_member_count"] = len(daily_returns)

    if len(dates) < 21:
        context["missing_reason"] = "insufficient 20-session industry history"
        return context
    try:
        closes = _closes(prices, benchmark, dates, clock)
    except LookupError:
        context["missing_reason"] = "missing or discontinuous as-of industry ETF history"
        return context
    if not daily_returns:
        context["missing_reason"] = "no candidate with an as-of one-session return"
        return context

    etf_returns = [labels.total_return(start, end) for start, end in zip(closes, closes[1:])]
    # Membership is resolved by the caller at the scheduled decision clock. Record that
    # clock as a conservative common upper bound for the complete context.
    context.update(features=(
        labels.total_return(closes[-6], closes[-1]),
        labels.total_return(closes[0], closes[-1]),
        pstdev(etf_returns),
        sum(value > 0 for value in daily_returns) / len(daily_returns),
        pstdev(daily_returns),
        len(daily_returns) / len(members),
    ), features_available_at=clock)
    return context


def iter_context(rows, prices):
    """Pair each original row with its context, shared within its decision and industry.

    Input must retain all candidates in each decision from the same historical T3
    delivery as the PricePanel, prior to any feature, outcome or tradability filtering.
    """
    previous = ""
    for clock, group in groupby(rows, key=lambda row: row["decision_at"]):
        day = clock[:10]
        if clock <= previous or day >= data.HARD_STOP or prices.sessions[day][2] != clock:
            raise ValueError("Out-of-order or invalid historical T3 decision clock")
        previous = clock
        index = prices.index[day]
        dates = prices.days[max(0, index - 20):index + 1]
        section = list(group)
        assets = set()
        members = defaultdict(list)
        for row in section:
            asset, benchmark = row["asset"], row["benchmark"]
            if asset in assets:
                raise ValueError("Duplicate candidate in the T3 decision")
            assets.add(asset)
            if benchmark:
                members[benchmark].append(asset)
        contexts = {benchmark: _industry_features(prices, benchmark, dates, clock, candidates)
                    for benchmark, candidates in members.items()}
        for row in section:
            context = contexts.get(row["benchmark"])
            if context is None:
                context = dict(features=None, features_available_at=None, missing_reason="no historical industry ETF",
                               member_count=0, observed_member_count=0)
            yield row, context
