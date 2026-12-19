"""One-pass T4 path summaries and common moving-block resamples."""
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from math import ceil, isfinite

import numpy as np


BLOCK_DAYS = 5
DRAWS = 400
SEED = 47
CONFIDENCE = 0.95
FAMILY_SIZE = 5
MIN_SUPPORTED_DAYS = 2 * BLOCK_DAYS
MIN_VALID_DRAWS = DRAWS // 2
SCENARIOS = ("base", "stress")
PAIRED_METRICS = ("cost_saving_bps", "fill_fraction_change", "joint_cost_saving_bps",
                  "joint_fill_fraction_change", "unfilled_opportunity_saving_bps")
PAIR_INFERENCE_METRICS = PAIRED_METRICS[:-1]

SCORE_PROTOCOL = {
    "means": "equal weight per exchange session with support",
    "tail": "date-equal weighted empirical 90th percentile and worst-decile conditional mean",
    "cost_sign": "baseline costs minus challenger costs",
    "fill_sign": "challenger fraction minus baseline fraction on complete evidence",
    "bootstrap": {"block_sessions": BLOCK_DAYS, "draws": DRAWS, "seed": SEED,
                  "confidence": CONFIDENCE, "min_supported_sessions": MIN_SUPPORTED_DAYS,
                  "min_valid_draws": MIN_VALID_DRAWS, "family_size": FAMILY_SIZE,
                  "family_method": "shared draws, centered maximum-deviation approximation by stratum and metric"},
}


def _number(value):
    return float(value) if value is not None and isfinite(value) else None


@dataclass
class _Means:
    sums: Counter = field(default_factory=Counter)
    counts: Counter = field(default_factory=Counter)

    def add(self, name, value):
        if value is not None:
            self.sums[name] += value
            self.counts[name] += 1

    def mean(self, name):
        count = self.counts[name]
        return self.sums[name] / count if count else None


@dataclass
class _Absolute:
    totals: Counter = field(default_factory=Counter)
    action_reasons: Counter = field(default_factory=Counter)
    outcome_reasons: Counter = field(default_factory=Counter)
    days: dict = field(default_factory=dict)
    daily_costs: dict = field(default_factory=dict)

    def add(self, day, action, outcome, values):
        cost, known_fill, confirmed_fill, opportunity = values
        totals = self.totals
        totals["plans"] += 1
        totals["started"] += action.get("start") is not None
        totals["fallback"] += action.get("fallback_at") is not None
        totals["complete_fill_evidence"] += bool(outcome.get("fill_complete_evidence"))
        self.action_reasons[action.get("reason") or "unspecified"] += 1
        reason = outcome.get("reason")
        if reason or cost is None:
            self.outcome_reasons[reason or "unscorable"] += 1
        stats = self.days.get(day)
        if stats is None:
            self.days[day] = stats = _Means()
        stats.add("cost_observed", float(cost is not None))
        stats.add("fill_evidence", float(bool(outcome.get("fill_complete_evidence"))))
        stats.add("cost_bps", cost)
        stats.add("known_fill_fraction", known_fill)
        stats.add("known_residual_upper_bound", None if known_fill is None else 1 - known_fill)
        stats.add("fill_fraction", confirmed_fill)
        stats.add("residual_fraction", None if confirmed_fill is None else 1 - confirmed_fill)
        stats.add("zero_fill_rate", None if confirmed_fill is None else float(confirmed_fill == 0))
        stats.add("full_fill_rate", None if confirmed_fill is None else float(confirmed_fill == 1))
        stats.add("unfilled_opportunity_bps", opportunity)
        if cost is not None:
            costs = self.daily_costs.get(day)
            if costs is None:
                self.daily_costs[day] = costs = array("d")
            costs.append(cost)

    def summary(self):
        metrics = {}
        support = {}
        for name in ("cost_bps", "known_fill_fraction", "known_residual_upper_bound",
                     "fill_fraction", "residual_fraction", "zero_fill_rate", "full_fill_rate",
                     "unfilled_opportunity_bps"):
            valid = [stats.mean(name) for stats in self.days.values() if stats.counts[name]]
            metrics[name] = float(np.mean(valid)) if valid else None
            support[name] = dict(plans=sum(stats.counts[name] for stats in self.days.values()),
                                 sessions=len(valid))
        p90, worst_decile = _upper_tail(self.daily_costs.values())
        return {**metrics, "cost_p90_bps": p90, "worst_decile_cost_bps": worst_decile,
                "plans": self.totals["plans"], "sessions": len(self.days),
                "cost_coverage": float(np.mean([stats.mean("cost_observed") for stats in self.days.values()])),
                "fill_evidence_coverage": float(np.mean([stats.mean("fill_evidence") for stats in self.days.values()])),
                "complete_fill_evidence_plans": self.totals["complete_fill_evidence"],
                "started_plans": self.totals["started"], "fallback_plans": self.totals["fallback"],
                "support": support, "action_reasons": dict(self.action_reasons),
                "outcome_reasons": dict(self.outcome_reasons)}


def _upper_tail(days):
    # Each supported decision date contributes total mass 1 to the cost distribution.
    days = tuple(days)
    if not days:
        return None, None
    values = np.concatenate(days)
    weights = np.concatenate([np.full(len(costs), 1 / len(costs)) for costs in days])
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    mass = np.cumsum(weights)
    threshold = 0.9 * mass[-1]
    position = np.searchsorted(mass, threshold)
    top_weight = mass[position] - threshold
    top_cost = top_weight * values[position] + weights[position + 1:] @ values[position + 1:]
    return float(values[position]), float(top_cost / (mass[-1] - threshold))


def _values(outcome):
    cost = _number(outcome.get("cost_bps"))
    known_fill = _number(outcome.get("known_fill_fraction"))
    if known_fill is not None and not 0 <= known_fill <= 1:
        raise ValueError("T4 evidence fill fractions must be in [0,1]")
    confirmed = known_fill if outcome.get("fill_complete_evidence") else None
    return cost, known_fill, confirmed, _number(outcome.get("unfilled_opportunity_bps"))


@dataclass
class _Pair:
    plans: int = 0
    days: dict = field(default_factory=dict)
    missing_cost: Counter = field(default_factory=Counter)
    missing_fill: Counter = field(default_factory=Counter)

    def add(self, day, left, right):
        self.plans += 1
        stats = self.days.get(day)
        if stats is None:
            self.days[day] = stats = _Means()
        left_cost, _, left_fill, left_unfilled = left
        right_cost, _, right_fill, right_unfilled = right
        cost = _difference(right_cost, left_cost)
        fill = _difference(left_fill, right_fill)
        stats.add("cost_saving_bps", cost)
        stats.add("fill_fraction_change", fill)
        if cost is None:
            self.missing_cost[_missing(left_cost, right_cost)] += 1
        if fill is None:
            self.missing_fill[_missing(left_fill, right_fill)] += 1
        if cost is not None and fill is not None:
            stats.add("joint_cost_saving_bps", cost)
            stats.add("joint_fill_fraction_change", fill)
        stats.add("unfilled_opportunity_saving_bps", _difference(right_unfilled, left_unfilled))


def _difference(left, right):
    return left - right if left is not None and right is not None else None


def _missing(challenger, baseline):
    if challenger is None and baseline is None:
        return "both_missing"
    return "challenger_missing" if challenger is None else "baseline_missing"


def _blocks(days):
    if len(days) < MIN_SUPPORTED_DAYS:
        return None
    generator = np.random.default_rng(SEED)
    starts = generator.integers(0, len(days) - BLOCK_DAYS + 1, size=(DRAWS, ceil(len(days) / BLOCK_DAYS)),
                                dtype=np.int32)
    return (starts[:, :, None] + np.arange(BLOCK_DAYS, dtype=np.int32)).reshape(DRAWS, -1)[:, :len(days)]


def _sample_means(series, draws):
    if draws is None or np.isfinite(series).sum() < MIN_SUPPORTED_DAYS:
        return None
    values = series[draws]
    counts = np.isfinite(values).sum(axis=1)
    return np.divide(np.nansum(values, axis=1), counts, out=np.full(len(values), np.nan), where=counts > 0)


def _interval(samples):
    if samples is None:
        return None
    values = samples[np.isfinite(samples)]
    if len(values) < MIN_VALID_DRAWS:
        return None
    tails = (1 - CONFIDENCE) / 2
    low, high = np.quantile(values, (tails, 1 - tails))
    return dict(lower=float(low), upper=float(high), draws=len(values))


def _pair_result(pair, days, draws):
    result = dict(plans=pair.plans, sessions=len(pair.days), missing_cost=dict(pair.missing_cost),
                  missing_fill=dict(pair.missing_fill), support={}, intervals={})
    inference = {}
    for name in PAIRED_METRICS:
        values = np.full(len(days), np.nan)
        count = 0
        for day, stat in pair.days.items():
            if stat.counts[name]:
                values[days[day]] = stat.mean(name)
                count += stat.counts[name]
        available = np.isfinite(values)
        estimate = float(values[available].mean()) if available.any() else None
        samples = _sample_means(values, draws)
        result[name] = estimate
        result["support"][name] = dict(plans=count, sessions=int(available.sum()))
        result["intervals"][name] = _interval(samples)
        if samples is not None and name in PAIR_INFERENCE_METRICS:
            inference[name] = samples - estimate
    return result, inference


def _family_margins(inferences, family):
    if len(family) != FAMILY_SIZE or any(pair not in inferences for pair in family):
        return {}
    margins = {}
    for name in PAIR_INFERENCE_METRICS:
        centered = [inferences[pair].get(name) for pair in family]
        if any(row is None for row in centered):
            continue
        errors = np.asarray(centered)
        complete = np.isfinite(errors).all(axis=0)
        if complete.sum() >= MIN_VALID_DRAWS:
            worst = np.max(np.abs(errors[:, complete]), axis=0)
            margins[name] = dict(margin=float(np.quantile(worst, CONFIDENCE)), draws=int(complete.sum()))
    return margins


def _keys(group):
    scenario, side, quantity, capacity = group
    return dict(scenario=scenario, side=side, quantity=quantity, capacity_group=capacity)


def summarize(evidence, comparisons, *, exchange_days=None, family_five=None):
    """Summarize ordered path evidence without retaining any full order records."""
    comparisons = tuple(tuple(pair) for pair in comparisons)
    if (len(set(comparisons)) != len(comparisons)
            or any(len(pair) != 2 or pair[0] == pair[1] for pair in comparisons)):
        raise ValueError("T4 comparisons must be unique challenger/baseline pairs")
    family = tuple(tuple(pair) for pair in family_five) if family_five is not None else comparisons
    if family_five is not None and (len(family) != FAMILY_SIZE or len(set(family)) != FAMILY_SIZE
                                    or not set(family).issubset(comparisons)):
        raise ValueError("T4 simultaneous family must be five registered comparisons")
    if len(family) != FAMILY_SIZE:
        family = ()

    registered = {policy for pair in comparisons for policy in pair}
    absolute, paired = {}, {}
    observed = []
    previous = ""
    for day, row in evidence():
        day = str(day)
        if day != previous:
            date.fromisoformat(day)
            if day < previous:
                raise ValueError("T4 evidence must be ordered by exchange session")
            observed.append(day)
            previous = day
        policies = row["policies"]
        stratum = str(row["side"]), str(row["quantity"]), str(row["capacity_group"])
        for scenario in SCENARIOS:
            group = (scenario, *stratum)
            outcomes = {}
            for policy in policies.keys() | registered:
                entry = policies.get(policy, {})
                outcome = entry.get(scenario) or {}
                values = _values(outcome)
                outcomes[policy] = values
                key = (group, policy)
                if key not in absolute:
                    absolute[key] = _Absolute()
                absolute[key].add(day, entry.get("action") or {}, outcome, values)
            for challenger, baseline in comparisons:
                key = (group, challenger, baseline)
                if key not in paired:
                    paired[key] = _Pair()
                paired[key].add(day, outcomes[challenger], outcomes[baseline])

    calendar = list(map(str, exchange_days)) if exchange_days is not None else observed
    if calendar != sorted(set(calendar)) or not set(observed).issubset(calendar):
        raise ValueError("T4 ordered exchange calendar must contain all evidence sessions")
    days = {day: i for i, day in enumerate(calendar)}
    draws = _blocks(calendar)
    absolute_results = [{**_keys(group), "policy": policy, **absolute.pop((group, policy)).summary()}
                        for group, policy in sorted(absolute)]
    paired_results = []
    group_inference = defaultdict(dict)
    for (group, challenger, baseline), pair in sorted(paired.items()):
        comparison = (challenger, baseline)
        result, inference = _pair_result(pair, days, draws)
        if comparison in family:
            group_inference[group][comparison] = inference
        paired_results.append({**_keys(group), "challenger": challenger, "baseline": baseline, **result})
    simultaneous = []
    for group, inferences in sorted(group_inference.items()):
        margins = _family_margins(inferences, family)
        if margins:
            simultaneous.append({**_keys(group), "metrics": margins})
    return {
        "absolute": absolute_results, "paired": paired_results, "simultaneous_margins": simultaneous,
        "bootstrap": {"exchange_sessions": len(calendar), "evidence_sessions": len(observed),
                      "calendar_source": "supplied_exchange_calendar" if exchange_days is not None else "ledger_sessions",
                      "block_sessions": BLOCK_DAYS, "draws": DRAWS, "seed": SEED,
                      "confidence": CONFIDENCE, "min_supported_sessions": MIN_SUPPORTED_DAYS,
                      "min_valid_draws": MIN_VALID_DRAWS, "family": [list(pair) for pair in family],
                      "family_method": "shared draws, centered maximum-deviation approximation by stratum and metric"},
    }
