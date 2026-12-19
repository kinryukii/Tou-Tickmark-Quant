"""Pinned, opt-in fit accelerations for T4 numerical tree shards."""
from copy import deepcopy
from functools import wraps

import numpy as np


def _fit_extra(model, x, y, jobs):
    original = model.n_jobs
    try:
        model.n_jobs = jobs
        model.fit(x, y)
    finally:
        model.n_jobs = original


def _fit_hist(model, x, y, cache, key):
    """Reuse the bin mapper and pre-growth training buffer for the same mask."""
    original = model._bin_data

    def bin_data(features, sample_weight, is_training_data):
        if not is_training_data or sample_weight is not None or model._preprocessor is not None:
            return original(features, sample_weight, is_training_data)
        if key not in cache:
            binned = original(features, sample_weight, is_training_data)
            cache[key] = deepcopy(model._bin_mapper), binned.copy(order="F")
            return binned
        mapper, binned = cache[key]
        model._bin_mapper = deepcopy(mapper)
        return binned.copy(order="F")

    model._bin_data = bin_data
    try:
        model.fit(x, y)
    finally:
        del model._bin_data


def _fit_chunk(name, x, y, *, extra_jobs=1, duplicate_heads=False, histogram_bins=False):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from tickmark import t4_research_models as reference

    tail = name == "quantile"
    outcomes = (y[:, 2] - y[:, 0])[:, None] if tail else y
    fitted = [None] * outcomes.shape[1]
    use_dupes = duplicate_heads and not tail
    use_bins = histogram_bins and name == "hist_gbdt"
    duplicates, bins = {}, {}

    for index, target in enumerate(outcomes.T):
        keep = np.isfinite(target)
        observed = target[keep]
        if not len(observed):
            continue
        key = np.packbits(keep).tobytes() if use_dupes or use_bins else None
        if use_dupes:
            bits = observed.view(np.uint64)
            matches = duplicates.get(key, ())
            for prior_bits, prior_model in matches:
                if np.array_equal(bits, prior_bits):
                    fitted[index] = len(observed), prior_model
                    break
            if fitted[index] is not None:
                continue

        features = x[keep]
        if name == "extra_trees":
            model = ExtraTreesRegressor(**reference.EXTRA_TREES)
            _fit_extra(model, features, observed, extra_jobs)
        else:
            loss = {"loss": "quantile", "quantile": reference.TAIL_Q} if tail else {"loss": "squared_error"}
            model = HistGradientBoostingRegressor(**reference.HIST_GBDT, **loss)
            if use_bins:
                _fit_hist(model, features, observed, bins, key)
            else:
                model.fit(features, observed)

        fitted[index] = len(observed), model
        if use_dupes:
            duplicates.setdefault(key, []).append((bits, model))
    return fitted


def install(*, extra_jobs=1, duplicate_heads=False, histogram_bins=False):
    """Select measured changes for this process without changing saved estimator parameters."""
    import sklearn
    from tickmark import t4_research_models as reference

    if sklearn.__version__ != "1.9.0":
        return False
    if type(extra_jobs) is not int or extra_jobs not in (1, 2):
        raise ValueError("T4 ExtraTrees fit workers must be 1 or 2")
    saved = reference._trees
    original = getattr(saved, "_t4_original_trees", saved)
    if extra_jobs == 1 and not duplicate_heads and not histogram_bins:
        reference._trees = original
        return True

    @wraps(original)
    def trees(name, batches):
        if (name == "extra_trees" and extra_jobs == 1 and not duplicate_heads
                or name == "hist_gbdt" and not duplicate_heads and not histogram_bins
                or name == "quantile"):
            return original(name, batches)
        members = [[] for _ in reference.TARGETS]
        for x, y in reference._tree_chunks(batches):
            fitted = _fit_chunk(name, x, y, extra_jobs=extra_jobs,
                                duplicate_heads=duplicate_heads, histogram_bins=histogram_bins)
            for head, fit in zip(members, fitted):
                if fit is not None:
                    head.append(fit)
        reference._required(reference.TARGETS, [len(head) for head in members])
        return reference._TreeHeads(tuple(map(tuple, members)))

    trees._t4_original_trees = original
    reference._trees = trees
    return True
