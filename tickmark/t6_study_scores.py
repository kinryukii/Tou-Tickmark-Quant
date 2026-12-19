"""Paired and coverage reports for the T6 development study."""
from collections import Counter, defaultdict
import math
from statistics import mean

import numpy as np

from .t6_fit import _Score


def _loss(alpha, actual, prediction):
    error = actual - prediction
    return max(alpha * error, (alpha - 1) * error)


def _intervals(values):
    usable = np.isfinite(values)
    if not usable.any():
        return None
    summary = {"mean_improvement": float(np.mean(values[usable])), "paired_dates": int(usable.sum())}
    rng = np.random.default_rng(47)
    blocks = {}
    n = len(values)
    for size in (10, 5, 20):
        if n < size or int(usable.sum()) < size:
            blocks[str(size)] = None
            continue
        chunks = (n + size - 1) // size
        starts = rng.integers(0, n - size + 1, size=(3000, chunks, 1))
        draws = values[(starts + np.arange(size)).reshape(3000, -1)[:, :n]]
        counts = np.isfinite(draws).sum(axis=1)
        bootstrap = np.nansum(draws, axis=1)[counts > 0] / counts[counts > 0]
        blocks[str(size)] = {"one_sided_95_lower": float(np.quantile(bootstrap, .05)),
                             "central_95_high": float(np.quantile(bootstrap, .975)),
                             "draws": len(bootstrap)}
    summary["moving_block_intervals"] = blocks
    summary["nonoverlapping_five_session_offsets"] = [
        {"offset": offset, "mean": float(np.nanmean(values[offset::5])),
         "dates": int(np.isfinite(values[offset::5]).sum())}
        for offset in range(5) if np.isfinite(values[offset::5]).any()
    ]
    return summary


def _cohort(row):
    value = row["stress_at_decision"]
    yield "stress" if value is True else "ordinary" if value is False else "stress_unknown"
    age = row["minute_age_days"]
    if age is not None:
        yield "minute_age_up_to_30" if age <= 30 else "minute_age_31_to_90" if age <= 90 else "minute_age_over_90"


class _Comparison:
    def __init__(self, alpha, methods):
        self.alpha = alpha
        self.methods = methods
        self.metrics = {name: _Score(alpha) for name in methods}
        self.days = defaultdict(dict)
        self.assets = set()
        self.equal = Counter()
        self.stress = defaultdict(Counter)
        self.groups = defaultdict(dict)

    def add(self, row, actual, forecasts):
        date = row["decision_at"][:10]
        self.assets.add(row["asset"])
        for name in self.methods:
            prediction = forecasts[name]
            crossed = self.metrics[name].observe(actual, prediction)
            self.equal[name] += int(actual == prediction)
            loss = _loss(self.alpha, actual, prediction)
            daily = self.days[date].setdefault(name, [0, 0.0])
            daily[0] += 1
            daily[1] += loss
            if row["stress_at_decision"] is True:
                self.stress[date]["predictions"] += int(name == self.methods[0])
                self.stress[date][name] += int(crossed)
            for group in _cohort(row):
                stats = self.groups[group].setdefault(name, _Score(self.alpha))
                stats.observe(actual, prediction)

    def report(self, dates):
        details = {}
        for name, metrics in self.metrics.items():
            daily = [observed[name][1] / observed[name][0] for observed in self.days.values()]
            current = longest = 0
            for day in dates:
                stats = self.stress.get(day, {})
                count = stats.get("predictions", 0)
                current = current + 1 if count and stats.get(name, 0) * 10 > count else 0
                longest = max(longest, current)
            details[name] = {**metrics.report(), "date_equal_pinball": mean(daily) if daily else None,
                             "exact_matches": self.equal[name], "longest_stress_underestimate_run": longest}
        result = {"metrics": details, "paired_dates": len(self.days), "securities": len(self.assets),
                  "groups": {group: {key: val.report() for key, val in scores.items()}
                             for group, scores in self.groups.items()}}
        if len(self.methods) == 2:
            baseline, candidate = self.methods
            def daily_loss(day, name):
                entry = self.days.get(day, {}).get(name)
                return entry[1] / entry[0] if entry else math.nan
            series = np.asarray([daily_loss(day, baseline) - daily_loss(day, candidate) for day in dates])
            result["improvement"] = _intervals(series)
        return result


def summarize(rows, tails, methods):
    """Keep paired scoring populations aligned and preserve all prediction coverage."""
    comparisons = {
        tail: {key: _Comparison(alpha, names) for key, names in {
            "B_vs_A_with_fallback": ("A", "B"),
            "D_vs_C_native": ("C", "D"),
            "all_four_native": ("A", "B", "C", "D"),
            "C_full_vs_A_native": ("A", "C_full"),
            "C_vs_B_native": ("B", "C"),
        }.items()}
        for tail, alpha in tails
    }
    all_days, count = set(), 0
    coverage = {tail: {name: Counter() for name in methods} for tail, _ in tails}
    missing = {tail: {name: Counter() for name in methods} for tail, _ in tails}
    for row in rows:
        count += 1
        all_days.add(row["decision_at"][:10])
        for tail, _ in tails:
            entry = row["tails"][tail]
            label, native = entry["y"], entry["native"]
            published = {**native, "B": native["B"] if native["B"] is not None else native["A"]}
            for name in methods:
                prediction = native[name]
                counts = coverage[tail][name]
                counts["native"] += int(prediction is not None)
                counts["native_scored"] += int(prediction is not None and label is not None)
                fallback = native["A"] if name != "A" and prediction is None else None
                counts["A_fallback"] += int(fallback is not None)
                counts["A_fallback_scored"] += int(fallback is not None and label is not None)
                counts["unavailable_after_fallback"] += int(prediction is None and fallback is None)
                if prediction is None:
                    reason = entry["reasons"][name]
                    missing[tail][name][reason] += 1
            if label is None:
                continue
            for name, comparison in comparisons[tail].items():
                forecasts = published if name == "B_vs_A_with_fallback" else native
                if all(forecasts[m] is not None for m in comparison.methods):
                    comparison.add(row, label, forecasts)
    days = sorted(all_days)
    scores = {tail: {key: vals.report(days) for key, vals in tests.items()}
              for tail, tests in comparisons.items()}
    counts = {tail: {method: {**record, "missing_native_reasons": dict(missing[tail][method])}
                     for method, record in values.items()} for tail, values in coverage.items()}
    return scores, {"candidate_security_days": count, "decision_days": len(days), "tails": counts}
