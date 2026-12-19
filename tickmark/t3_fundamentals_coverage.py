"""Measure decision-time financial completeness on the frozen T3 technology cohort."""

from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation

from .methods import HARD_CUTOFF, _utc


ANNUAL = {"10-K", "20-F", "40-F"}
DURATION_QUARTERS = {"Q1": 1, "Q2": 2, "Q3": 3, "FY": 4}
OPERATING_CASH_FLOW = (
    "NetCashProvidedByUsedInOperatingActivities",
    "CashFlowsFromUsedInOperatingActivities", "NetCashFlowsFromUsedInOperatingActivities",
)
NET_INCOME = ("NetIncomeLoss", "ProfitLossAttributableToOwnersOfParent", "ProfitLoss")
CURRENT_DEBT = ("DebtCurrent", "CurrentBorrowings")
SHORT_BORROWING = ("ShortTermBorrowings", "ShortTermDebtCurrent", "CommercialPaper")
CURRENT_TERM_DEBT = (
    "LongTermDebtCurrent", "CurrentPortionOfNoncurrentBorrowings",
    "LongTermDebtAndFinanceLeaseObligationsCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent",
)
DOWNSIDE_THRESHOLD = -0.05

RULES = {
    "short_term_debt_pressure": (
        "Reported current financial debt divided by total liabilities. Prefer the reported "
        "aggregate. Otherwise require separately reported short borrowings (including commercial "
        "paper when it is the only reported short borrowing) and the current portion of term debt. "
        "Use a reported term-debt-and-finance-lease balance only when term debt alone is unavailable."
    ),
    "operating_cash_flow_over_liabilities": (
        "Reported fiscal year-to-date or annual operating cash flow divided by period-end total "
        "liabilities. Match the same duration and dates for current and comparative net income and cash flow."
    ),
    "earnings_deterioration": "(prior fiscal-period net income - current) / abs(prior net income)",
    "financial_vintage": (
        "Use the latest tracked reporting period published by decision time. A failed or "
        "incomplete newer report blocks carry-forward for that period. Known non-reliance "
        "blocks older reports until a report for at least that period is published."
    ),
    "cohort": "Frozen XLK top-150 development candidates; coverage counts are before any model fit.",
}


def _fact_index(facts):
    amounts = defaultdict(set)
    for fact in facts:
        if not isinstance(fact, dict) or fact.get("unit") != "USD":
            continue
        try:
            start = date.fromisoformat(fact["start"]) if fact.get("start") else None
            end = date.fromisoformat(fact["end"])
            amount = Decimal(fact["value"])
            tag = fact["tag"]
        except (KeyError, TypeError, ValueError, InvalidOperation):
            continue
        if isinstance(tag, str) and amount.is_finite() and (start is None or start <= end):
            local_tag = tag.rsplit("}", 1)[-1]
            amounts[local_tag, start, end].add(amount)
    return amounts


def _select(index, tags, start, end):
    for tag in tags:
        amounts = index.get((tag, start, end))
        if amounts:
            return tag, next(iter(amounts)) if len(amounts) == 1 else None
    return None, None


def _debt(index, end):
    tag, aggregate = _select(index, CURRENT_DEBT, None, end)
    if tag is not None:
        return aggregate
    _, short = _select(index, SHORT_BORROWING, None, end)
    _, term = _select(index, CURRENT_TERM_DEBT, None, end)
    if short is not None and term is not None and short >= 0 and term >= 0:
        return short + term
    return None


def _duration(start, end):
    return (end - start).days + 1


def _flow_periods(index, filing, end):
    form = filing.get("form", "").upper().split("/", 1)[0]
    fiscal_reference = DURATION_QUARTERS.get(filing.get("fiscal_period"))
    quarters = {4} if form in ANNUAL else {1, 2, 3}
    if fiscal_reference is not None:
        quarters &= {fiscal_reference}

    ranges = {(start, last) for tag, start, last in index if tag in OPERATING_CASH_FLOW and start}
    current = [start for start, last in ranges if last == end and any(
        abs(_duration(start, end) - 91 * q) <= 14 for q in quarters
    )]
    if not current:
        return None
    start = min(current)
    prior = [(first, last) for first, last in ranges if (
        350 <= (start - first).days <= 380 and 350 <= (end - last).days <= 380
        and abs(_duration(start, end) - _duration(first, last)) <= 10
    )]
    if len(prior) != 1:
        return None
    return (start, end), prior[0]


def _financial_features(filing, end):
    if filing["status"] != "ok":
        return None, ("filing_unavailable",)
    index = _fact_index(filing.get("facts") or ())
    debt = _debt(index, end)
    _, liabilities = _select(index, ("Liabilities",), None, end)

    missing = []
    if debt is None or debt < 0:
        missing.append("missing_or_conflicting_current_debt")
    if liabilities is None or liabilities <= 0:
        missing.append("missing_or_invalid_total_liabilities")
    periods = _flow_periods(index, filing, end)
    if periods is None:
        missing.append("missing_or_ambiguous_comparable_cash_flow_periods")
    else:
        current, prior = periods
        cash_tag, operating_cash_flow = _select(index, OPERATING_CASH_FLOW, *current)
        _, prior_cash_flow = _select(index, (cash_tag,), *prior)
        if operating_cash_flow is None or prior_cash_flow is None:
            missing.append("missing_or_conflicting_comparable_cash_flow_values")
        income_tag, income = _select(index, NET_INCOME, *current)
        _, prior_income = _select(index, (income_tag,), *prior)
        if income is None or prior_income is None or prior_income == 0:
            missing.append("missing_or_undefined_comparable_net_income_values")
    if missing:
        return None, tuple(missing)
    return {
        "short_term_debt_pressure": debt / liabilities,
        "operating_cash_flow_over_liabilities": operating_cash_flow / liabilities,
        "earnings_deterioration": (prior_income - income) / abs(prior_income),
        "flow_duration_days": _duration(*current),
    }, ()


def _timeline(filings, cutoff):
    events = []
    accessions = set()
    for filing in filings:
        known = _utc(filing["known_at"])
        accepted = _utc(filing["accepted_at"]) if filing.get("accepted_at") else known
        accession = filing["accession"]
        invalidated = filing["status"] == "invalidated"
        period = None if invalidated else date.fromisoformat(filing["period"])
        if (known >= cutoff or accepted > known or not accession or accession in accessions
                or (period is not None and period > known.date())):
            raise ValueError("Financial filing clock or accession exceeds its registered development scope")
        accessions.add(accession)
        events.append((known, accepted, invalidated, accession, period, filing))

    clocks, states = [], []
    latest_period = None
    state = (None, ("no_financial_filing_known_by_decision",))
    for known, _, invalidated, _, period, filing in sorted(events):
        if invalidated:
            state = (None, ("financial_statements_nonreliance",))
        elif latest_period is None or period >= latest_period:
            latest_period = period
            state = _financial_features(filing, period)
        clocks.append(known)
        states.append(state)
    return clocks, states


class _Coverage:
    def __init__(self):
        self.candidate_assets = set()
        self.candidate_dates = set()
        self.finance_assets = set()
        self.finance_dates = set()
        self.counts = Counter()

    def add(self, asset, day, own, complete):
        self.candidate_assets.add(asset)
        self.candidate_dates.add(day)
        self.counts["candidate_stock_days"] += 1
        event = own is not None and own <= DOWNSIDE_THRESHOLD
        self.counts["mature_label_stock_days"] += own is not None
        self.counts["candidate_five_day_downside_events"] += event
        if complete:
            self.finance_assets.add(asset)
            self.finance_dates.add(day)
            self.counts["admitted_complete_stock_days"] += 1
            self.counts["admitted_complete_mature_stock_days"] += own is not None
            self.counts["admitted_complete_five_day_downside_events"] += event

    def report(self):
        return {
            "candidate_stock_count": len(self.candidate_assets),
            "candidate_decision_days": len(self.candidate_dates),
            "admitted_complete_stock_count": len(self.finance_assets),
            "admitted_complete_decision_days": len(self.finance_dates),
            **{name: self.counts[name] for name in (
                "candidate_stock_days", "mature_label_stock_days", "candidate_five_day_downside_events",
                "admitted_complete_stock_days", "admitted_complete_mature_stock_days",
                "admitted_complete_five_day_downside_events",
            )},
        }


def summarize(layout, source, binding, cohorts, vintages):
    """Measure stock-day support and outcome coverage without fitting or ranking."""
    from . import t3_rank_fusion

    if source["cutoff"] != HARD_CUTOFF:
        raise ValueError("T3 financial coverage requires the registered cutoff")
    cutoff = _utc(source["cutoff"], cutoff=True)
    timelines = {asset: _timeline(filings, cutoff) for asset, filings in vintages.items()}
    t3_rank_fusion._outcomes(layout, source, binding, cohorts)

    total, by_year, by_fold = _Coverage(), defaultdict(_Coverage), defaultdict(_Coverage)
    missing = Counter()
    for row in cohorts.values():
        asset, day, fold = row["asset"], row["decision_at"][:10], row["fold"]
        decision = _utc(row["decision_at"])
        if not decision < cutoff:
            raise ValueError("T3 financial coverage candidate exceeds the registered cutoff")
        clocks, states = timelines.get(asset, ((), ()))
        latest = bisect_right(clocks, decision) - 1
        features, reasons = states[latest] if latest >= 0 else (
            None, ("no_financial_filing_known_by_decision",)
        )
        missing.update(reasons)
        for counts in (total, by_year[day[:4]], by_fold[fold]):
            counts.add(asset, day, row["own"], features is not None)

    return {
        **total.report(),
        "by_year": {key: counts.report() for key, counts in sorted(by_year.items())},
        "by_fold": {key: counts.report() for key, counts in sorted(by_fold.items())},
        "missing_financial_requirements_by_stock_day": dict(sorted(missing.items())),
        "feature_rules": RULES,
        "downside_threshold_inclusive": DOWNSIDE_THRESHOLD,
    }
