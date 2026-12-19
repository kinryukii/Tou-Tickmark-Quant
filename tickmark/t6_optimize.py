"""Pre-registered, point-in-time parameter search for the two T6 tree variants."""

from functools import lru_cache

import numpy as np

from . import methods


_PROPOSALS = (
    ("shorter_ensemble", {"n_estimators": 24}),
    ("shallower_trees", {"max_depth": 1}),
    ("minimum_leaf_support", {"min_samples_leaf": 20}),
    ("slower_boosting", {"n_estimators": 72, "learning_rate": .03, "min_samples_leaf": 10}),
    ("deeper_regularized_trees", {"max_depth": 3, "min_samples_leaf": 25}),
)


def search_plan(alpha, *, min_train_dates=30, fold_dates=20):
    if alpha not in (.1, .9) or min_train_dates < 1 or fold_dates < 1:
        raise ValueError("T6 optimization needs a registered tail and positive fold sizes")
    baseline = dict(methods.PARAMS[f"quantile_{round(alpha * 100)}"])
    return {
        "baseline": baseline,
        "rounds": [
            {"name": name, "params": {**baseline, **updates}}
            for name, updates in _PROPOSALS
        ],
        "inner_window": {
            "kind": "most_recent_eligible_joint_feature_dates",
            "min_mature_train_dates": min_train_dates,
            "max_validation_dates": fold_dates,
        },
        "criterion": "mean_daily_pinball_equal_daily_and_dual_feature_weights",
        "tie_break": "keep_incumbent",
    }


def predict(model, features, alpha):
    """Return predictions in the signed five-session excursion range."""
    if alpha not in (.1, .9):
        raise ValueError("T6 prediction requires the .10 or .90 tail")
    values = model.predict(features)
    return np.clip(values, -1, 0) if alpha == .1 else np.maximum(values, 0)


@lru_cache(maxsize=1024)
def _timestamp(value):
    if value is None or str(value) == "NaT":
        return np.datetime64("NaT", "us")
    if isinstance(value, np.datetime64) and value.dtype != np.dtype("datetime64[D]"):
        # Explicit NumPy datetime values represent UTC at the documented API boundary.
        value = str(value.astype("datetime64[us]")) + "+00:00"
    stamp = methods._utc(value, cutoff=True)
    return np.datetime64(stamp.replace(tzinfo=None), "us")


def _inner_window(decisions, maturities, labels, cutoff, min_train_dates, fold_dates):
    days = decisions.astype("datetime64[D]")
    candidates = (decisions < cutoff) & (maturities < cutoff)
    if np.any(candidates & np.isinf(labels)) or np.any(candidates & (maturities <= decisions)):
        raise ValueError("T6 inner window received an invalid label or maturity")
    eligible = candidates & np.isfinite(labels)
    eligible_days = np.unique(days[eligible])

    # A gap for label maturity can make the intended first day infeasible.
    for first_day in eligible_days[max(min_train_dates, len(eligible_days) - fold_dates):]:
        anchor = decisions[days == first_day].min()
        train = eligible & (decisions < anchor) & (maturities < anchor)
        train_dates = np.unique(days[train]).size
        if train.sum() >= 2 and train_dates >= min_train_dates:
            score = eligible & (days >= first_day)
            score_days, groups = np.unique(days[score], return_inverse=True)
            details = {
                "anchor": str(anchor) + "Z",
                "train_dates": int(train_dates),
                "train_rows": int(train.sum()),
                "latest_training_label_maturity": str(maturities[train].max()) + "Z",
                "validation_first_date": str(score_days[0]),
                "validation_last_date": str(score_days[-1]),
                "validation_dates": int(len(score_days)),
                "validation_rows": int(score.sum()),
                "latest_validation_label_maturity": str(maturities[score].max()) + "Z",
            }
            return train, score, groups, details
    return None


def _daily_loss(labels, predictions, alpha, date_groups, daily_counts):
    residuals = labels - predictions
    loss = np.maximum(alpha * residuals, (alpha - 1) * residuals)
    return float(np.mean(np.bincount(date_groups, weights=loss) / daily_counts))


def select_parameters(*, dates, maturity, labels, daily, dual, cutoff, alpha,
                      min_train_dates=30, fold_dates=20):
    """Select one common tree configuration per tail on an earlier time window.

    Both feature matrices refer to the same rows. Date-only cutoffs denote UTC
    midnight. Prefer explicit UTC decision and label availability timestamps,
    or pass NumPy datetime values already normalized to UTC. Missing labels or
    maturities are excluded. The cutoff is the outer decision time, or the
    exclusive development cutoff for the final refit.
    """
    plan = search_plan(alpha, min_train_dates=min_train_dates, fold_dates=fold_dates)
    limit = _timestamp(cutoff)
    if np.isnat(limit) or limit > _timestamp(methods.HARD_CUTOFF):
        raise ValueError("T6 optimization cutoff extends into the protected window")
    decisions = np.array([_timestamp(value) for value in dates], dtype="datetime64[us]")
    maturities = np.array([_timestamp(value) for value in maturity], dtype="datetime64[us]")
    outcomes = np.asarray(labels, dtype=float)
    size = len(decisions)
    if (maturities.shape != (size,) or outcomes.shape != (size,) or len(daily) != size
            or len(dual) != size or np.any(np.isnat(decisions))):
        raise ValueError("T6 optimization needs aligned decisions, labels and paired features")

    initial = plan["baseline"]
    window = _inner_window(decisions, maturities, outcomes, limit, min_train_dates, fold_dates)
    if window is None:
        return {
            "params": initial,
            "rounds": [
                {**proposal, "status": "insufficient_inner_history", "selected": initial}
                for proposal in plan["rounds"]
            ],
            "scored_rounds": 0,
            "fit_count": 0,
            "validation": None,
        }

    from sklearn.ensemble import GradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    train, score, groups, details = window
    matrices = []
    for features in (daily, dual):
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or not array.shape[1] or not np.isfinite(array[train | score]).all():
            raise ValueError("C and D both require finite features on the scored common sample")
        matrices.append((array[train], array[score]))
    train_outcomes = outcomes[train]
    score_outcomes = outcomes[score]
    daily_counts = np.bincount(groups)
    cache = {}

    def evaluate(params):
        identity = tuple(sorted(params.items()))
        if identity not in cache:
            scores = {}
            for view, (train_x, score_x) in zip(("daily", "dual"), matrices, strict=True):
                model = GradientBoostingRegressor(**params).fit(train_x, train_outcomes)
                scores[view] = _daily_loss(score_outcomes, predict(model, score_x, alpha),
                                           alpha, groups, daily_counts)
            scores["joint"] = (scores["daily"] + scores["dual"]) / 2
            cache[identity] = scores
        return cache[identity]

    rounds = []
    selected = initial
    with threadpool_limits(limits=1):
        for proposal in plan["rounds"]:
            challenger = proposal["params"]
            incumbent_scores = evaluate(selected)
            challenger_scores = evaluate(challenger)
            better = challenger_scores["joint"] < incumbent_scores["joint"]
            winner = challenger if better else selected
            rounds.append({
                **proposal,
                "status": "scored",
                "incumbent": selected,
                "incumbent_scores": incumbent_scores,
                "challenger_scores": challenger_scores,
                "selected": winner,
            })
            selected = winner
    return {
        "params": selected,
        "rounds": rounds,
        "scored_rounds": len(rounds),
        "fit_count": len(cache) * len(matrices),
        "validation": details,
    }
