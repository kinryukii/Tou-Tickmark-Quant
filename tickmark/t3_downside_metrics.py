"""Paired development scoring for five-day own-return downside probabilities."""
from collections.abc import Mapping

import numpy as np


THRESHOLDS = (0.0, -0.001)
BIN_EDGES = tuple(i / 10 for i in range(11))
BLOCK_DAYS = 20
BOOTSTRAP_REPEATS = 2000


def _metric(probability, event, weight, *, reliability):
    error = probability - event
    result = {
        "brier": float(weight @ (error ** 2)),
        "mean_probability": float(weight @ probability),
        "event_rate": float(weight @ event),
        "mean_probability_minus_event_rate": float(weight @ error),
    }
    if not reliability:
        return result

    bucket = np.searchsorted(BIN_EDGES[1:-1], probability, side="right")
    count = np.bincount(bucket, minlength=len(BIN_EDGES) - 1)
    weighted_rows = np.bincount(bucket, weights=weight, minlength=len(count))
    weighted_probability = np.bincount(bucket, weights=weight * probability, minlength=len(count))
    weighted_events = np.bincount(bucket, weights=weight * event, minlength=len(count))
    result["ece"] = float(np.abs(weighted_probability - weighted_events).sum())
    result["reliability"] = [
        {
            "range": [BIN_EDGES[i], BIN_EDGES[i + 1]],
            "rows": int(rows),
            "weight": float(weighted_rows[i]),
            "mean_probability": float(weighted_probability[i] / weighted_rows[i]) if rows else None,
            "observed_frequency": float(weighted_events[i] / weighted_rows[i]) if rows else None,
        }
        for i, rows in enumerate(count)
    ]
    return result


def _draws(dates, calendar, seed):
    segment = calendar[(calendar >= dates[0]) & (calendar <= dates[-1])]
    if len(dates) < 2 * BLOCK_DAYS:
        return None
    positions = np.searchsorted(segment, dates)
    if np.any(positions >= len(segment)) or not np.array_equal(segment[positions], dates):
        raise ValueError("Calendar omits a scored decision date")

    # Retain unscored dates within blocks, with equal weight on each scored date.
    blocks, remainder = divmod(len(segment), BLOCK_DAYS)
    lengths = np.full(blocks + bool(remainder), BLOCK_DAYS, dtype=int)
    if remainder:
        lengths[-1] = remainder
    starts = np.random.default_rng(seed).integers(
        0, len(segment) - BLOCK_DAYS + 1, size=(BOOTSTRAP_REPEATS, len(lengths)))
    stops = starts + lengths
    scored = np.zeros(len(segment), dtype=int)
    scored[positions] = 1
    cumulative = np.r_[0, scored.cumsum()]
    counts = np.sum(cumulative[stops] - cumulative[starts], axis=1)
    return positions, len(segment), starts, stops, counts


def _interval(daily_delta, draws):
    if draws is None:
        return None
    positions, n_days, starts, stops, counts = draws
    delta = np.zeros(n_days)
    delta[positions] = daily_delta
    cumulative = np.r_[0, delta.cumsum()]
    included = counts > 0
    boot = np.sum(cumulative[stops[included]] - cumulative[starts[included]], axis=1) / counts[included]
    return np.quantile(boot, [0.025, 0.975]).tolist() if len(boot) else None


def _scope(event, pred, day, comparisons, calendar, seed, *, reliability=True, paired=True):
    dates, date_index, sizes = np.unique(day, return_inverse=True, return_counts=True)
    report = {"rows": len(day), "dates": len(dates), "methods": {}, "paired": []}
    if not len(day):
        return report
    if paired:
        draws = _draws(dates, calendar, seed)
        daily_loss = {}
    weight = 1.0 / (sizes[date_index] * len(dates))
    for name, probability in pred.items():
        report["methods"][name] = _metric(probability, event, weight, reliability=reliability)
        if paired:
            daily_loss[name] = np.bincount(date_index, weights=(probability - event) ** 2) / sizes

    if paired:
        for reference, candidate in comparisons:
            daily_delta = daily_loss[candidate] - daily_loss[reference]
            report["paired"].append({
                "reference": reference,
                "candidate": candidate,
                "candidate_minus_reference": float(daily_delta.mean()),
                "interval_95": _interval(daily_delta, draws),
            })
    return report


def _threshold(y, threshold, pred, day, sector, comparisons, calendar, seed):
    common = np.logical_and.reduce([np.isfinite(p) for p in pred.values()])
    coverage = {name: int(np.isfinite(p).sum()) for name, p in pred.items()}
    pred = {name: p[common] for name, p in pred.items()}
    event = (y[common] < threshold).astype(float)
    day, sector = day[common], sector[common]
    annual, by_sector = {}, {}
    years = np.array([d[:4] for d in day])
    for year in np.unique(years):
        use = years == year
        annual[year] = _scope(event[use], {n: p[use] for n, p in pred.items()}, day[use], comparisons, calendar, seed)
    for group in np.unique(sector):
        use = sector == group
        by_sector[group] = _scope(event[use], {n: p[use] for n, p in pred.items()}, day[use], (), calendar, seed,
                                  reliability=False, paired=False)
    return {"threshold": threshold, "eligible_rows": len(y), "finite_by_method": coverage,
            "all": _scope(event, pred, day, comparisons, calendar, seed), "annual": annual,
            "by_sector": by_sector}


def _probability(values, shape):
    probability = np.asarray(values, dtype=float)
    if probability.shape != shape or np.any(np.isinf(probability) | (probability < 0) | (probability > 1)):
        raise ValueError("Expected a probability array with values in [0, 1] or NaN")
    return probability


def evaluate(y, pred, day, sector, comparisons, *, three_class=None, calendar=None, seed=173):
    """Score daily-equal Brier and reliability on fixed common arms within each threshold.

    ``pred`` maps arm names to two probability columns ordered as THRESHOLDS.
    A classifier comparison uses its frozen P(Down) and a distinct intersection.
    ``comparisons`` contains ordered (reference, candidate) method pairs.
    ``calendar`` should include unscored trading dates inside the scoring window.
    """
    y, day, sector = np.asarray(y, dtype=float), np.asarray(day, dtype=str), np.asarray(sector, dtype=str)
    if y.ndim != 1 or day.shape != y.shape or sector.shape != y.shape or not np.isfinite(y).all() or not pred:
        raise ValueError("Missing or invalid aligned mature return, date, industry or prediction data")
    pred = {name: _probability(p, (len(y), len(THRESHOLDS))) for name, p in pred.items()}
    comparisons = tuple(comparisons)
    if any(reference not in pred or candidate not in pred for reference, candidate in comparisons):
        raise ValueError("A requested comparison references an unknown binary method")
    calendar = np.unique(day if calendar is None else np.asarray(calendar, dtype=str))
    keys = ("zero", "minus_10bp")
    results = {key: _threshold(y, threshold, {name: p[:, i] for name, p in pred.items()}, day, sector,
                               comparisons, calendar, seed)
               for i, (key, threshold) in enumerate(zip(keys, THRESHOLDS, strict=True))}
    classifier_results = {}
    if three_class is not None:
        classifiers = three_class if isinstance(three_class, Mapping) else {"three_class": three_class}
        for name, p in classifiers.items():
            if name in pred:
                raise ValueError("Classifier name collides with a binary method name")
            combined = {**{method: prob[:, 1] for method, prob in pred.items()}, name: _probability(p, y.shape)}
            paired = (*comparisons, *((name, candidate) for candidate in pred))
            classifier_results[name] = _threshold(y, THRESHOLDS[1], combined, day, sector, paired, calendar, seed)
    results["three_class_minus_10bp"] = classifier_results
    return results
