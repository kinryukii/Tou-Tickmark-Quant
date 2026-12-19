"""Score T3 own-return forecasts and within-industry choices from frozen development predictions."""
from collections import Counter, defaultdict
from itertools import groupby
from math import isclose, isfinite

from . import data
from .evaluation import rank_ic
from .t3_rank_evaluation import ordering, percentiles

FLAT_RETURN = 0.001
CLASSES = ("down", "flat", "up")
CALLS = (*CLASSES, "unavailable")
COMPONENTS = ("more_earned", "less_earned", "loss_avoided", "more_lost")
RELIABILITY_BINS = 5
RANK_METRICS = ("relative_rank_ic", "top_relative_bps", "bottom_relative_bps", "top_minus_bottom_relative_bps",
                "top_own_bps", "bottom_own_bps", "top_minus_bottom_own_bps")


def _ratio(total, count):
    return total / count if count else None


def _number(value):
    if value is None:
        return None
    value = float(value)
    if not isfinite(value):
        raise ValueError("Non-finite T3 evaluation input")
    return value


def _class(value):
    return 0 if value < -FLAT_RETURN else (2 if value > FLAT_RETURN else 1)


def _probabilities(values):
    if values is None:
        return None
    values = tuple(map(float, values))
    if (len(values) != len(CLASSES) or not all(isfinite(x) and 0 <= x <= 1 for x in values)
            or not isclose(sum(values), 1., rel_tol=0., abs_tol=1e-8)):
        raise ValueError("T3 probabilities must be ordered down, flat, up and sum to one")
    return values


def _brier(probabilities, actual):
    return sum((p - (i == actual)) ** 2 for i, p in enumerate(probabilities))


class _Direction:
    def __init__(self):
        self.counts = Counter()
        self.confusion = Counter()
        self.down_returns = Counter()
        self.bins = defaultdict(Counter)

    def add(self, outcome, prediction, historical):
        probabilities = _probabilities(prediction.get("probabilities"))
        forecast, gain, loss = (_number(prediction.get(field)) for field in ("return", "gain", "loss"))
        if (gain is None) != (loss is None) or any(x is not None and x < 0 for x in (gain, loss)):
            raise ValueError("T3 gain and loss contributions must both be nonnegative")
        if gain is not None:
            if forecast is not None and not isclose(forecast, gain - loss, abs_tol=1e-12):
                raise ValueError("T3 paired net must equal gain minus loss")
            forecast = gain - loss
        self.counts["available"] += int(probabilities is not None or forecast is not None)
        if outcome is None:
            return
        actual = _class(outcome)
        if probabilities is not None:
            # Resolve probability ties toward flat, then towards down.
            call = max((1, 0, 2), key=probabilities.__getitem__)
        else:
            call = _class(forecast) if forecast is not None else 3
        self.confusion[actual, call] += 1
        if actual == 0:
            self.down_returns[call] += outcome
        if forecast is not None:
            self.counts["return_rows"] += 1
            self.counts["return_abs_error"] += abs(forecast - outcome)
        if gain is not None:
            self.counts["contribution_rows"] += 1
            for side, predicted, realized in (("gain", gain, max(outcome, 0.)),
                                              ("loss", loss, max(-outcome, 0.))):
                self.counts[side + "_abs_error"] += abs(predicted - realized)
                self.counts[side + "_bias"] += predicted - realized
        if probabilities is None:
            return
        score = _brier(probabilities, actual)
        self.counts["probability_rows"] += 1
        self.counts["brier"] += score
        if historical is not None:
            self.counts["paired_rows"] += 1
            self.counts["paired_model_brier"] += score
            self.counts["paired_historical_brier"] += _brier(historical, actual)
        for i, p in enumerate(probabilities):
            bucket = self.bins[i, min(int(p * RELIABILITY_BINS), RELIABILITY_BINS - 1)]
            bucket["rows"] += 1
            bucket["predicted"] += p
            bucket["observed"] += i == actual

    def report(self):
        counts = self.counts
        matched = sum(self.confusion[i, i] for i in range(len(CLASSES)))
        labelled = sum(self.confusion.values())
        called = labelled - sum(self.confusion[i, 3] for i in range(len(CLASSES)))
        down = {name: {"rows": self.confusion[0, i],
                       "mean_own_return_bps": _ratio(10000 * self.down_returns[i], self.confusion[0, i])}
                for i, name in enumerate(CALLS)}
        base = counts["paired_historical_brier"]
        return {
            "predicted_rows": counts["available"], "labelled_rows": labelled, "direction_scored_rows": called,
            "accuracy": _ratio(matched, called),
            "by_class": {name: {
                "calls": sum(self.confusion[i, j] for i in range(len(CLASSES))),
                "realized": sum(self.confusion[j, i] for i in range(len(CALLS))),
                "precision": _ratio(self.confusion[j, j], sum(self.confusion[i, j] for i in range(len(CLASSES)))),
                "recall": _ratio(self.confusion[j, j], sum(self.confusion[j, i] for i in range(len(CALLS))))}
                for j, name in enumerate(CLASSES)},
            "confusion": {actual: {call: self.confusion[i, j] for j, call in enumerate(CALLS)}
                          for i, actual in enumerate(CLASSES)},
            "realized_drops": {"rows": sum(self.confusion[0, i] for i in range(len(CALLS))),
                               "missed_with_a_call": self.confusion[0, 1] + self.confusion[0, 2],
                               "prediction_unavailable": self.confusion[0, 3], "by_call": down},
            "return_regression": {"rows": counts["return_rows"],
                                  "mae_bps": _ratio(10000 * counts["return_abs_error"], counts["return_rows"])},
            "positive_contributions": {"rows": counts["contribution_rows"], **{
                side: {"mae_bps": _ratio(10000 * counts[side + "_abs_error"], counts["contribution_rows"]),
                       "bias_bps": _ratio(10000 * counts[side + "_bias"], counts["contribution_rows"])}
                for side in ("gain", "loss")}},
            "calibration": {"rows": counts["probability_rows"],
                            "brier": _ratio(counts["brier"], counts["probability_rows"]),
                            "historical_pair": {"rows": counts["paired_rows"],
                                "model_brier": _ratio(counts["paired_model_brier"], counts["paired_rows"]),
                                "historical_brier": _ratio(base, counts["paired_rows"]),
                                "skill": 1 - counts["paired_model_brier"] / base if base else None},
                            "reliability": {name: [
                                {"bin": k, "rows": b["rows"], "probability": b["predicted"] / b["rows"],
                                 "frequency": b["observed"] / b["rows"]}
                                for (i, k), b in sorted(self.bins.items()) if i == index]
                                for index, name in enumerate(CLASSES)}},
        }


class _Rank:
    def __init__(self):
        self.counts = Counter()
        self.metrics = defaultdict(Counter)

    def metric(self, name, value, sector_days=1):
        if value is not None:
            stat = self.metrics[name]
            stat["sum"] += value
            stat["days"] += 1
            stat["sector_days"] += sector_days

    def merge_day(self, day):
        self.counts.update(day.counts)
        for name, stat in day.metrics.items():
            self.metric(name, stat["sum"] / stat["days"], stat["sector_days"])

    def report(self):
        return {"coverage": dict(self.counts),
                "metrics": {name: {"date_equal_mean": _ratio(stat["sum"], stat["days"]), "dates": stat["days"],
                                   "sector_dates": stat["sector_days"]}
                            for name in RANK_METRICS for stat in [self.metrics.get(name, Counter())]}}


class _Gross:
    def __init__(self):
        self.counts = Counter()
        self.components = Counter()
        self.nonzero = Counter()

    def add(self, reference, alternative):
        self.counts["eligible_pairs"] += 1
        changed = reference["asset"] != alternative["asset"]
        self.counts["different_selections"] += int(changed)
        before, after = reference["own_return"], alternative["own_return"]
        if before is None or after is None:
            return
        self.counts["observed_pairs"] += 1
        self.counts["observed_changes"] += int(changed)
        gain = (max(before, 0.), max(after, 0.))
        loss = (max(-before, 0.), max(-after, 0.))
        for name, improvement in zip(COMPONENTS, (gain[1]-gain[0], gain[0]-gain[1],
                                                  loss[0]-loss[1], loss[1]-loss[0]), strict=True):
            if improvement > 0:
                self.components[name] += 10000 * improvement
                self.nonzero[name] += 1
        self.counts["delta_bps"] += 10000 * (after - before)

    def report(self):
        counts = self.counts
        return {**{key: counts[key] for key in ("eligible_pairs", "different_selections", "observed_pairs",
                                               "observed_changes", "delta_bps")},
                "mean_delta_bps": _ratio(counts["delta_bps"], counts["observed_pairs"]),
                "gross_contributions": {name: {"pairs": self.nonzero[name], "sum_bps": self.components[name]}
                                        for name in COMPONENTS}}


def _rank_panel(rows, names, sector, daily, *, common):
    common_pool = [r for r in rows if all(r.get(m) is not None for m in names)] if common else None
    ordered = {m: ordering(common_pool if common else [r for r in rows if r.get(m) is not None], m)
               for m in names}
    choices = {m: (pool[0], pool[-1]) for m, pool in ordered.items() if len(pool) >= 2}
    for name, pool in ordered.items():
        relative = [r for r in pool if r["y"] is not None]
        coverage = Counter(sector_dates=1, candidate_rows=len(rows), scored_rows=len(pool),
                           relative_labelled_rows=len(relative),
                           own_labelled_rows=sum(r["own_return"] is not None for r in pool),
                           singleton_candidate_dates=int(len(rows) == 1),
                           singleton_scored_dates=int(len(pool) == 1),
                           zero_score_dates=int(not pool), choice_dates=int(len(pool) >= 2))
        ic = rank_ic([(r[name], r["y"]) for r in relative])
        for stats in (sector[name], daily[name]):
            stats.counts.update(coverage)
            stats.metric("relative_rank_ic", ic)
        if name not in choices:
            continue
        head, tail = choices[name]
        for stats in (sector[name], daily[name]):
            stats.counts["tied_top_dates"] += int(pool[0][name] == pool[1][name])
            stats.counts["tied_bottom_dates"] += int(pool[-1][name] == pool[-2][name])
        for field, kind in (("y", "relative"), ("own_return", "own")):
            head_ok = head[field] is not None and (not common or all(h[field] is not None for h, _ in choices.values()))
            tail_ok = tail[field] is not None and (not common or all(t[field] is not None for _, t in choices.values()))
            for stats in (sector[name], daily[name]):
                if head_ok:
                    stats.metric("top_" + kind + "_bps", 10000 * head[field])
                if tail_ok:
                    stats.metric("bottom_" + kind + "_bps", 10000 * tail[field])
                if head_ok and tail_ok:
                    stats.metric("top_minus_bottom_" + kind + "_bps", 10000 * (head[field] - tail[field]))


def _gross_panel(rows, comparisons, sector, aggregate):
    for name, reference in comparisons.items():
        pool = [r for r in rows if r.get(name) is not None and r.get(reference) is not None]
        if len(pool) < 2:
            continue
        alt = ordering(pool, name)
        base = ordering(pool, reference)
        for book in (sector, aggregate):
            book[name, "head"].add(base[0], alt[0])
            # A change in the excluded name swaps the two gross marks in the opposite order.
            book[name, "bottom_exclusion"].add(alt[-1], base[-1])


class _Scope:
    def __init__(self, direction_methods, rank_methods):
        self.coverage = Counter()
        self.direction = {name: _Direction() for name in direction_methods}
        self.rank = {mode: {name: _Rank() for name in rank_methods} for mode in ("available", "common")}
        self.gross = defaultdict(_Gross)

    def add(self, row, own, relative, historical):
        self.coverage["candidate_rows"] += 1
        self.coverage["own_labelled_rows"] += int(own is not None)
        self.coverage["relative_labelled_rows"] += int(relative is not None)
        self.coverage["historical_probability_rows"] += int(historical is not None)
        forecasts = row.get("direction_predictions", {})
        for method, direction in self.direction.items():
            direction.add(own, forecasts.get(method) or {}, historical)

    def report(self, comparisons):
        return {"coverage": dict(self.coverage),
                "own_direction": {method: parts.report() for method, parts in self.direction.items()},
                "within_industry_rank": {mode: {method: parts.report() for method, parts in series.items()}
                                         for mode, series in self.rank.items()},
                "gross_decision_diagnostics": {method: {"reference": reference,
                    "top_selection": self.gross[method, "head"].report(),
                    "bottom_exclusion": self.gross[method, "bottom_exclusion"].report()}
                    for method, reference in comparisons.items()}}


def evaluate(rows, *, direction_methods, rank_methods, rank_baseline="relative_20", rank_fusion=None,
             rank_comparisons=None, cutoff=data.HARD_STOP):
    """Consume chronological ex-ante roster rows with attached out-of-fold scores and mature outcomes.

    The optional historical probabilities must already be constructed from labels mature before the
    corresponding decision. Each fusion specifies two input methods and uses equal within-sector
    midrank percentiles on their jointly scored candidates. Comparisons map alternatives to references.
    """
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("T3 evaluation cutoff crosses the development boundary")
    direction_methods, rank_methods = tuple(direction_methods), tuple(rank_methods)
    fusions = rank_fusion or {}
    if (len(set(direction_methods)) != len(direction_methods) or len(set(rank_methods)) != len(rank_methods)
            or any(len(parts) != 2 or not set(parts) <= set(rank_methods) for parts in fusions.values())
            or set(rank_methods).intersection(("asset", "own_return", "y"))
            or set(fusions).intersection(("asset", "own_return", "y"))):
        raise ValueError("Invalid T3 evaluation method or fusion")
    rank_methods = tuple(dict.fromkeys((*rank_methods, *fusions)))
    comparisons = (rank_comparisons if rank_comparisons is not None else
                   {m: rank_baseline for m in rank_methods if m != rank_baseline and rank_baseline in rank_methods})
    if any(m == reference or m not in rank_methods or reference not in rank_methods
           for m, reference in comparisons.items()):
        raise ValueError("T3 rank comparison uses an unknown method")
    sectors = {}
    aggregate = _Scope(direction_methods, rank_methods)
    first = previous = None
    for clock, day_rows in groupby(rows, key=lambda r: r["decision_at"]):
        if clock[:10] >= cutoff or (previous is not None and previous >= clock):
            raise ValueError("T3 evaluation rows must be strictly ordered by decision before cutoff")
        first, previous = first or clock, clock
        groups = defaultdict(list)
        seen = set()
        observed_industries = set()
        for row in day_rows:
            industry = row.get("industry", row.get("benchmark")) or "unclassified"
            observed_industries.add(industry)
            asset = row["asset"]
            if asset in seen:
                raise ValueError("Duplicate asset in the T3 evaluation decision")
            seen.add(asset)
            if industry not in sectors:
                sectors[industry] = _Scope(direction_methods, rank_methods)
            scope = sectors[industry]
            for outcome, maturity in (("own_return", "own_label_available_at"), ("y", "label_available_at")):
                if row.get(outcome) is not None and row.get(maturity) and row[maturity][:10] >= cutoff:
                    raise ValueError("T3 evaluation outcome matures outside the development cutoff")
            own, relative = (_number(row.get(field)) for field in ("own_return", "y"))
            historical = _probabilities(row.get("historical_probabilities"))
            for pack in (aggregate, scope):
                pack.add(row, own, relative, historical)
            if industry != "unclassified":
                forecasts = row.get("rank_predictions", {})
                groups[industry].append({"asset": asset, "own_return": own, "y": relative,
                                         **{m: _number(forecasts.get(m)) for m in rank_methods}})
        aggregate.coverage["decision_dates"] += 1
        for industry in observed_industries:
            sectors[industry].coverage["decision_dates"] += 1
        daily = {mode: {name: _Rank() for name in rank_methods} for mode in aggregate.rank}
        for industry, group in groups.items():
            scope = sectors[industry]
            for fused, (a, b) in fusions.items():
                pool = [r for r in group if r[a] is not None and r[b] is not None]
                left, right = percentiles(pool, a), percentiles(pool, b)
                for r in pool:
                    r[fused] = (left[r["asset"]] + right[r["asset"]]) / 2
            for mode in aggregate.rank:
                _rank_panel(group, rank_methods, scope.rank[mode], daily[mode], common=mode == "common")
            _gross_panel(group, comparisons, scope.gross, aggregate.gross)
        for mode, by_method in daily.items():
            for name, total in by_method.items():
                aggregate.rank[mode][name].merge_day(total)
    return {"flat_threshold": FLAT_RETURN, "probability_order": list(CLASSES),
            "reliability_bin_edges": [i / RELIABILITY_BINS for i in range(RELIABILITY_BINS + 1)],
            "term": [first[:10], previous[:10]] if first is not None else [],
            "gross_diagnostic_basis": "equal-notional standalone five-session choices, with overlapping horizons",
            "actual_account": {"status": "unavailable",
                               "missing_inputs": ["point-in-time held positions", "executable prices and costs",
                                                  "account and tax-basis state"]},
            "aggregate": aggregate.report(comparisons),
            "by_industry": {name: scope.report(comparisons) for name, scope in sorted(sectors.items())}}
