"""Paired development scoring for the T6 historical-quantile calibration."""

from collections import Counter, defaultdict
from datetime import date
import math
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from .t6_fit import _Score
from .t6_study_scores import _intervals


TAILS = {"downside": .10, "upside": .90}
METHODS = ("A", "fixed", "calibrated", "C_full")
COMPARISONS = {
    "calibrated_vs_A": ("calibrated", None),
    "calibrated_active_vs_A": ("calibrated", "active"),
    "fixed_vs_A": ("fixed", None),
    "C_full_vs_A": ("C_full", None),
}
GROUPS = ("stress", "ordinary", "stress_unknown")


def _longest_run(days, daily, name):
    best = {"days": 0, "first_date": None, "last_date": None}
    first, length = None, 0
    for day in days:
        stats = daily[day][name] if day in daily else None
        if stats is None or stats.exceeded * 10 <= stats.n:
            first, length = None, 0
            continue
        first = first or day
        length += 1
        if length > best["days"]:
            best = {"days": length, "first_date": first, "last_date": day}
    return best


class _Population:
    def __init__(self, alpha, candidate):
        self.alpha = alpha
        self.names = ("A", candidate)
        self.metrics = {name: _Score(alpha) for name in self.names}
        self.daily = defaultdict(lambda: {name: _Score(alpha) for name in self.names})
        self.assets = set()
        self.equal = Counter()

    def observe(self, day, asset, actual, base, candidate):
        self.assets.add(asset)
        for name, prediction in zip(self.names, (base, candidate), strict=True):
            self.metrics[name].observe(actual, prediction)
            self.daily[day][name].observe(actual, prediction)
            self.equal[name] += int(actual == prediction)

    def report(self, days):
        output = {}
        for name, stats in self.metrics.items():
            daily = [pair[name] for pair in self.daily.values()]
            output[name] = {
                **stats.report(),
                "date_equal_pinball": mean(val.loss / val.n for val in daily) if daily else None,
                "date_equal_exceedance_rate": mean(val.exceeded / val.n for val in daily) if daily else None,
                "mean_excess_including_zero": stats.total_excess / stats.n if stats.n else None,
                "date_equal_mean_excess_including_zero": (
                    mean(val.total_excess / val.n for val in daily) if daily else None
                ),
                "exact_matches": self.equal[name],
                "longest_run": _longest_run(days, self.daily, name),
            }
        observed_dates = sorted(self.daily)
        return {
            "metrics": output,
            "paired_rows": self.metrics["A"].n,
            "paired_dates": len(self.daily),
            "securities": len(self.assets),
            "first_paired_date": observed_dates[0] if observed_dates else None,
            "last_paired_date": observed_dates[-1] if observed_dates else None,
        }

    def improvement(self, days):
        def difference(day):
            base, candidate = self.names
            daily = self.daily.get(day)
            return ((daily[base].loss - daily[candidate].loss) / daily[base].n
                    if daily is not None else math.nan)

        values = np.array([difference(day) for day in days], dtype=float)
        limits = _intervals(values)
        if limits is None:
            return None
        # Negation with the same seed reuses the same block draws to get the other endpoints.
        reverse = _intervals(-values)["moving_block_intervals"]
        for size, interval in limits["moving_block_intervals"].items():
            if interval is not None:
                interval["one_sided_95_upper"] = -reverse[size]["one_sided_95_lower"]
                interval["central_95_low"] = -reverse[size]["central_95_high"]
        return limits


def _tied_pairs(values, *, axis=None):
    _, counts = np.unique(values, return_counts=True, axis=axis)
    return int(np.sum(counts * (counts - 1) // 2))


def _rho(left, right):
    if np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    return float(np.clip(np.corrcoef(left, right)[0, 1], -1, 1))


def _rank_report(pairs):
    daily = []
    for day, values in sorted(pairs.items()):
        actual, base, candidate = np.array(values, dtype=float).T
        ranks = rankdata((actual, base, candidate), axis=1)
        shared = _tied_pairs(np.column_stack((base, candidate)), axis=0)
        tied_base, tied_candidate = _tied_pairs(base), _tied_pairs(candidate)
        order = np.lexsort((candidate, base))
        sorted_base, sorted_candidate = base[order], candidate[order]
        reversal = np.any((sorted_base[:-1] < sorted_base[1:])
                          & (np.maximum.accumulate(sorted_candidate)[:-1] > sorted_candidate[1:]))
        daily.append({
            "date": day,
            "rows": len(actual),
            "spearman_A_vs_actual": _rho(ranks[1], ranks[0]),
            "spearman_candidate_vs_actual": _rho(ranks[2], ranks[0]),
            "spearman_candidate_vs_A": _rho(ranks[2], ranks[1]),
            "tied_pairs_actual": _tied_pairs(actual),
            "tied_pairs_A": tied_base,
            "tied_pairs_candidate": tied_candidate,
            "new_tied_pairs_vs_A": tied_candidate - shared,
            "resolved_tied_pairs_vs_A": tied_base - shared,
            "any_order_reversal_vs_A": bool(reversal),
        })
    averages = {}
    for metric in ("spearman_A_vs_actual", "spearman_candidate_vs_actual", "spearman_candidate_vs_A"):
        available = [row[metric] for row in daily if row[metric] is not None]
        averages[metric] = {"date_equal_mean": mean(available) if available else None,
                            "usable_dates": len(available)}
    return {
        "daily": daily,
        **averages,
        "dates_with_order_reversal": sum(row["any_order_reversal_vs_A"] for row in daily),
    }


class _Comparison:
    def __init__(self, alpha, method, active_field):
        self.method = method
        self.active_field = active_field
        self.overall = _Population(alpha, method)
        self.groups = {name: _Population(alpha, method) for name in GROUPS}
        self.ranking_pairs = defaultdict(list)

    def observe(self, entry, day, asset, group):
        actual, base, candidate = (entry[name] for name in ("actual", "A", self.method))
        if self.active_field is not None and not entry[self.active_field]:
            return
        if any(value is None for value in (actual, base, candidate)):
            return
        self.overall.observe(day, asset, actual, base, candidate)
        self.groups[group].observe(day, asset, actual, base, candidate)
        self.ranking_pairs[day].append((actual, base, candidate))

    def report(self, days):
        return {
            **self.overall.report(days),
            "groups": {name: group.report(days) for name, group in self.groups.items()},
            "improvement": self.overall.improvement(days),
            "ranking": _rank_report(self.ranking_pairs),
        }


class _Coverage:
    def __init__(self):
        self.counts = Counter({
            "predictions": 0,
            "scored": 0,
            "active_or_native": 0,
            "active_or_native_scored": 0,
            "A_fallback": 0,
            "A_fallback_scored": 0,
            "unavailable": 0,
        })
        self.reasons = Counter()
        self.assets = set()
        self.days = set()

    def observe(self, entry, method, day, asset):
        prediction = entry[method]
        if method == "fixed":
            active = entry["fixed_active"]
            reason = entry.get("fixed_reason")
        elif method == "calibrated":
            active = entry["active"]
            reason = entry.get("reason")
        else:
            active = True
            reason = None
        if prediction is None:
            self.counts["unavailable"] += 1
            self.reasons[reason or "prediction_unavailable"] += 1
            return
        observed = int(entry["actual"] is not None)
        self.assets.add(asset)
        self.days.add(day)
        self.counts["predictions"] += 1
        self.counts["scored"] += observed
        source = "active_or_native" if active else "A_fallback"
        self.counts[source] += 1
        self.counts[source + "_scored"] += observed
        if not active:
            self.reasons[reason or "calibration_inactive"] += 1

    def report(self):
        return {**self.counts, "prediction_dates": len(self.days), "prediction_securities": len(self.assets),
                "unavailable_or_fallback_reasons": dict(self.reasons)}


class _Period:
    def __init__(self, first, last):
        self.first = date.fromisoformat(str(first)).isoformat() if first is not None else None
        self.last = date.fromisoformat(str(last)).isoformat() if last is not None else None
        if self.first is not None and self.last is not None and self.first > self.last:
            raise ValueError("T6 calibration comparison start is after its end")
        self.coverage = {tail: {name: _Coverage() for name in METHODS} for tail in TAILS}
        self.comparisons = {
            tail: {name: _Comparison(alpha, *spec) for name, spec in COMPARISONS.items()}
            for tail, alpha in TAILS.items()
        }
        self.rows = 0
        self.days = set()
        self.assets = set()

    def includes(self, day):
        return ((self.first is None or day >= self.first)
                and (self.last is None or day <= self.last))

    def observe(self, day, row):
        asset = row["asset"]
        stress = row["stress_at_decision"]
        group = "stress" if stress is True else "ordinary" if stress is False else "stress_unknown"
        self.rows += 1
        self.days.add(day)
        self.assets.add(asset)
        for tail, entry in row["tails"].items():
            if any(entry[name] is not None and not math.isfinite(entry[name]) for name in ("actual", *METHODS)):
                raise ValueError("T6 scoring requires finite predictions and realized outcomes")
            for method, coverage in self.coverage[tail].items():
                coverage.observe(entry, method, day, asset)
            for comparison in self.comparisons[tail].values():
                comparison.observe(entry, day, asset, group)

    def report(self):
        days = sorted(self.days)
        return (
            {tail: {name: test.report(days) for name, test in tests.items()}
             for tail, tests in self.comparisons.items()},
            {"candidate_security_days": self.rows,
             "decision_days": len(self.days),
             "securities": len(self.assets),
             "first_date_inclusive": self.first,
             "last_date_inclusive": self.last,
             "tails": {tail: {name: method.report() for name, method in methods.items()}
                       for tail, methods in self.coverage.items()}},
        )


def summarize(rows, *, comparison_periods):
    """Return paired scores and coverage indexed by inclusive comparison period."""
    periods = {name: _Period(*bounds) for name, bounds in comparison_periods.items()}
    for row in rows:
        day = str(row["decision_at"])[:10]
        for period in periods.values():
            if period.includes(day):
                period.observe(day, row)
    scores, coverage = {}, {}
    for name, period in periods.items():
        scores[name], coverage[name] = period.report()
    return scores, coverage
