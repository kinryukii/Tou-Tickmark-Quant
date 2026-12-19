"""Paired date-weighted scores for the T6 historical daily-proxy tree study."""

import numpy as np

from .t6_gap import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
from .t6_overnight_proxy_fit import METHODS, QUANTILES, _metrics, _quantile_losses


BLOCK_DAYS = (10, 5, 20)
SCORE_PROTOCOL = {
    "primary_endpoint": "mean_pinball_over_Q05_Q90_Q95_on_native_tree_and_linear_paired_stock_days",
    "improvement": "reference_mean_pinball_minus_tree_mean_pinball",
    "stock_weights": "equal_daily_total_equal_within_date",
    "bootstrap": {
        "block_days": list(BLOCK_DAYS), "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
        "minimum_dates_per_pair": "twice_block_length",
        "multiplicity": "bonferroni_three_pairs_shared_trading_date_draws",
    },
    "replay_gate": [
        "positive_lower_bound_of_simultaneous_95_percent_interval_with_10_day_blocks",
        "positive_improvement_over_E_on_all_layers_common_scored_panel",
        "positive_after_dropping_each_scored_fold_when_other_folds_remain",
    ],
    "matched_increment": "control_train_and_test_coverage_equal_to_added_layer",
}


def _valid(matrix):
    return np.isfinite(matrix).all(axis=1)


def _daily(values, day_ids, size):
    counts = np.bincount(day_ids, minlength=size)
    totals = np.column_stack([
        np.bincount(day_ids, weights=column, minlength=size) for column in values.T
    ])
    return np.divide(totals, counts[:, None], where=counts[:, None] > 0,
                     out=np.full(totals.shape, np.nan))


def _intervals(daily, *, simultaneity=1):
    """Sample contiguous trading-date blocks with one stream shared by every pair.

    Keep gaps in the trading calendar in the blocks. A pair is averaged over its
    available dates in each draw. The primary mean uses all its original dates.
    """
    n_dates, n_pairs, _ = daily.shape
    blocks = [dict() for _ in range(n_pairs)]
    for width in BLOCK_DAYS:
        active = np.isfinite(daily[:, :, 0]).sum(axis=0) >= 2 * width
        if not active.any():
            for item in blocks:
                item[str(width)] = (None, None)
            continue
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        starts = rng.integers(0, n_dates - width + 1,
                              size=(BOOTSTRAP_DRAWS, (n_dates + width - 1) // width))
        draws = (starts[..., None] + np.arange(width)).reshape(BOOTSTRAP_DRAWS, -1)[:, :n_dates]
        for pair, item in enumerate(blocks):
            if not active[pair]:
                item[str(width)] = (None, None)
                continue
            sample = daily[draws, pair]
            counts = np.isfinite(sample[:, :, 0]).sum(axis=1)
            eligible = counts > 0
            means = np.nansum(sample[eligible], axis=1) / counts[eligible, None]
            q = .025 / simultaneity
            item[str(width)] = (np.quantile(means, [.025, .975], axis=0),
                                np.quantile(means[:, 0], [q, 1. - q]).tolist())
    return blocks


def _batch(actual, day_ids, size, pairs, *, simultaneity=1):
    daily = []
    for newer, reference, use in pairs:
        target = actual[use]
        gains = _quantile_losses(target, reference[use]) - _quantile_losses(target, newer[use])
        daily.append(_daily(np.column_stack((gains.mean(axis=1), gains)), day_ids[use], size))
    aligned = np.stack(daily, axis=1)
    available_days = np.flatnonzero(np.isfinite(aligned[:, :, 0]).any(axis=1))
    if available_days.size:
        aligned = aligned[available_days[0]:available_days[-1] + 1]
    return daily, _intervals(aligned, simultaneity=simultaneity)


def _average(daily):
    if not daily.size:
        return {key: None for key in ("mean_pinball_improvement", *(str(tau) for tau in QUANTILES))}
    return dict(zip(("mean_pinball_improvement", *(str(tau) for tau in QUANTILES)),
                    daily.mean(axis=0).tolist()))


def _comparison(daily, intervals, use, row_folds, fold_ids):
    finite = np.isfinite(daily[:, 0])
    unique_days, first = np.unique(row_folds[0][use], return_index=True)
    folds = row_folds[1][use][first]
    if not np.array_equal(unique_days, np.flatnonzero(finite)):
        raise ValueError("T6 paired date identities changed during scoring")
    values = daily[finite]
    averages = _average(values)
    return {
        "rows": int(use.sum()),
        "dates": int(finite.sum()),
        "mean_pinball_improvement": averages["mean_pinball_improvement"],
        "ci95_by_block": {key: ci[:, 0].tolist() if ci is not None else None
                          for key, (ci, _) in intervals.items()},
        "simultaneous_ci95_by_block": {key: corrected for key, (_, corrected) in intervals.items()},
        "by_quantile": {
            str(tau): {"mean_pinball_improvement": averages[str(tau)],
                       "ci95_by_block": {key: ci[:, i].tolist() if ci is not None else None
                                         for key, (ci, _) in intervals.items()}}
            for i, tau in enumerate(QUANTILES, 1)
        },
        "by_fold": {
            str(fold): {"rows": int((row_folds[1][use] == fold).sum()),
                        "dates": int((folds == fold).sum()), **_average(values[folds == fold])}
            for fold in fold_ids
        },
        "leave_one_fold_out": {
            str(fold): {"dates": int((folds != fold).sum()), **_average(values[folds != fold])}
            for fold in np.unique(folds)
        },
    }


def _fallback(predictions):
    values = np.full_like(predictions["E"], np.nan)
    sources = np.full(len(values), "", dtype="<U1")
    for method in METHODS:
        available = _valid(predictions[method])
        values[available] = predictions[method][available]
        sources[available] = method
    return values, sources


def score(rows, linear, trees, raw, matched, day_ids, folds):
    """Evaluate native methods and operational fallback with the frozen proxy target."""
    actual = np.asarray([np.nan if row["gap"] is None else row["gap"] for row in rows])
    day_ids = np.asarray(day_ids, dtype=int)
    day_labels = np.asarray([row["day"] for row in rows], dtype="U10")
    size = int(day_ids.max()) + 1 if day_ids.size else 0
    fold_ids = tuple(fold["fold"] for fold in folds)
    if len(set(fold_ids)) != len(fold_ids):
        raise ValueError("Duplicate T6 tree score folds")
    row_fold_ids = np.full(len(rows), -1, dtype=int)
    for fold in folds:
        within = (day_labels >= fold["first_day"]) & (day_labels <= fold["last_day"])
        if np.any(row_fold_ids[within] >= 0):
            raise ValueError("Overlapping T6 tree score folds")
        row_fold_ids[within] = fold["fold"]
    if np.any(row_fold_ids < 0):
        raise ValueError("Unassigned T6 tree score row")
    row_folds = day_ids, row_fold_ids
    observed = np.isfinite(actual)
    eligible = {method: observed & _valid(trees[method]) & _valid(linear[method])
                for method in METHODS}
    common = np.logical_and.reduce(list(eligible.values()))
    layers = METHODS[1:]

    def comparisons(pairs, simultaneity=1):
        daily, intervals = _batch(actual, day_ids, size, pairs, simultaneity=simultaneity)
        return [_comparison(day, ci, pair[2], row_folds, fold_ids)
                for day, ci, pair in zip(daily, intervals, pairs, strict=True)]

    def metrics(prediction, use, unordered=None):
        changed = np.zeros(int(use.sum()), dtype=bool) if unordered is None else np.any(
            unordered[use] != prediction[use], axis=1)
        entry = _metrics(prediction[use], actual[use], day_ids[use], changed, intervals=False)
        if use.any():
            entry["mean_pinball"] = float(np.mean([q["pinball"] for q in entry["quantiles"].values()]))
            entry["reordered_share"] = float(changed.mean())
        return entry

    primary = dict(zip(layers, comparisons(
        [(trees[method], linear[method], eligible[method]) for method in layers], len(layers))))
    own_e = comparisons([(trees[method], trees["E"], eligible[method] & eligible["E"])
                         for method in layers])
    common_e = comparisons([(trees[method], trees["E"], common) for method in layers])
    for method, paired_e, shared_e in zip(layers, own_e, common_e, strict=True):
        entry = primary[method]
        use = eligible[method]
        entry["versus_E_on_same_pair"] = paired_e
        entry["versus_E_on_all_layer_common_panel"] = shared_e
        entry["scores_on_pair"] = {"linear": metrics(linear[method], use),
                                   "tree": metrics(trees[method], use, raw[method])}
        ci = entry["simultaneous_ci95_by_block"]["10"]
        lower = None if ci is None else ci[0]
        above_e = shared_e["mean_pinball_improvement"]
        fold_sensitive = any(item["mean_pinball_improvement"] is not None and
                             item["mean_pinball_improvement"] <= 0.
                             for item in entry["leave_one_fold_out"].values())
        entry["price_line_replay_gate"] = {
            "corrected_tree_vs_linear_lower_bound_positive": lower is not None and lower > 0.,
            "tree_vs_E_on_common_panel_positive": above_e is not None and above_e > 0.,
            "requires_cross_fold_confirmation": fold_sensitive,
            "eligible": (lower is not None and lower > 0. and above_e is not None and above_e > 0.
                         and not fold_sensitive),
        }

    incremental_layers = ("B", "C")
    incremental = dict(zip(incremental_layers, comparisons([
        (trees[method], matched[method], observed & _valid(trees[method]) & _valid(matched[method]))
        for method in incremental_layers
    ])))
    for method, control in zip(incremental_layers, ("A", "B"), strict=True):
        entry = incremental[method]
        entry["control"] = f"tree_{control}_fitted_on_{method}_training_coverage"
        ci = entry["ci95_by_block"]["10"]
        entry["supports_increment"] = ci is not None and bool(ci[0] > 0.)

    linear_fallback, linear_source = _fallback(linear)
    tree_fallback, tree_source = _fallback(trees)
    fallback_comparison, = comparisons([
        (tree_fallback, linear_fallback, observed & _valid(tree_fallback) & _valid(linear_fallback))
    ])

    def fallback_entry(values, sources):
        return {
            "prediction_rows": int(np.count_nonzero(sources != "")),
            "source_rows": {method: int(np.count_nonzero(sources == method)) for method in METHODS},
            "missing_prediction_rows": int(np.count_nonzero(sources == "")),
            "scored": metrics(values, observed & _valid(values)),
        }

    return {
        "scope": "historical_proxy_exposed_development",
        "weighting": "quantiles_equal_weight_and_dates_equal_weight_stocks_equal_within_date",
        "primary_bootstrap": SCORE_PROTOCOL["bootstrap"],
        "improvement": SCORE_PROTOCOL["improvement"],
        "primary": primary,
        "common_scored_panel": {
            "rows": int(common.sum()), "dates": int(np.unique(day_ids[common]).size),
            "E": metrics(trees["E"], common),
            "linear": {method: metrics(linear[method], common) for method in layers},
            "tree": {method: metrics(trees[method], common, raw[method]) for method in layers},
        },
        "tree_native": {
            method: {"prediction_rows": int(_valid(trees[method]).sum()),
                     "prediction_dates": int(np.unique(day_ids[_valid(trees[method])]).size),
                     "scored": metrics(trees[method], observed & _valid(trees[method]), raw.get(method))}
            for method in METHODS
        },
        "incremental": incremental,
        "fallback_candidate_pool": {"candidate_rows": len(rows),
                                    "linear": fallback_entry(linear_fallback, linear_source),
                                    "tree": fallback_entry(tree_fallback, tree_source),
                                    "paired": fallback_comparison},
    }
