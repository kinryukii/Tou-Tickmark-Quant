"""Fixed T3 within-industry linear ranking and its common-support Ridge control."""

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .methods import HARD_CUTOFF, _encode, _utc


FEATURES = ("relative20", "residual20", "previous_published_vote_count_delta",
            "volatility20", "turnover_change20")
PAIRWISE, RIDGE = METHODS = ("pairwise_logistic", "same_feature_ridge")
PARAMS = {
    PAIRWISE: {"l2": 0.01, "solver": "L-BFGS-B", "maxiter": 100, "ftol": 1e-11, "gtol": 1e-7,
               "pair_block": 131072, "intercept": False, "ties": "omit",
               "loss_weight": "equal_decision_date_industry_then_equal_pair",
               "standardization": "equal_decision_date_industry_then_equal_stock"},
    RIDGE: {"alpha": 0.01, "solver": "cholesky", "intercept": True,
            "loss_weight": "equal_decision_date_industry_then_equal_stock",
            "standardization": "equal_decision_date_industry_then_equal_stock"},
}


@dataclass(frozen=True)
class LinearScore:
    scaler: StandardScaler
    coefficients: np.ndarray
    intercept: float

    def predict(self, features):
        return self.scaler.transform(features) @ self.coefficients + self.intercept


def _mature_groups(rows, start):
    groups = defaultdict(list)
    seen = set()
    clock = lru_cache(maxsize=1024)(_utc)
    for row in rows:
        decision = clock(row["decision_at"])
        if decision >= start or row.get("missing_reason") or row.get("features") is None:
            continue
        maturity = row.get("label_available_at")
        if not maturity:
            if row.get("y") is not None:
                raise ValueError(f"Observed T3 target lacks actual label availability: {row['sample_id']}")
            continue
        maturity = clock(maturity)
        if maturity >= start:
            continue
        outcome = row.get("y")
        if outcome is None:
            continue
        key = row["sample_id"]
        endpoint = clock(row["end_at"])
        feature_time = row.get("features_available_at")
        if not feature_time or clock(feature_time) > decision or not decision < endpoint <= maturity:
            raise ValueError(f"T3 training clock contract failed: {key}")
        outcome = float(outcome)
        if not math.isfinite(outcome) or row.get("label_missing_reason"):
            raise ValueError(f"Invalid T3 training outcome: {key}")
        industry = row["industry"]
        if not isinstance(industry, str) or not industry:
            raise ValueError(f"Missing T3 training industry: {key}")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"Invalid or duplicate T3 training sample ID: {key}")
        seen.add(key)
        groups[(decision.date(), industry)].append(
            (outcome, key, row["features"], decision, maturity, clock(feature_time)))
    return groups


def _pairwise_coefficients(standardized, group_start, group_pair_count, pair_offsets, group_count):
    pair_ends = pair_offsets[1:]
    settings = PARAMS[PAIRWISE]

    def objective(coefficients):
        scores = standardized @ coefficients
        score_gradient = np.zeros(len(standardized))
        loss = 0.0
        # Each row beats the earlier strictly lower outcomes in its group. Generate pair indices
        # in bounded blocks to avoid retaining a quadratic feature matrix for the optimizer.
        for start in range(0, int(pair_offsets[-1]), settings["pair_block"]):
            stop = min(start + settings["pair_block"], pair_offsets[-1])
            first = np.searchsorted(pair_ends, start, side="right")
            last = np.searchsorted(pair_ends, stop - 1, side="right") + 1
            counts = np.minimum(pair_ends[first:last], stop) - np.maximum(pair_offsets[first:last], start)
            winners = np.repeat(np.arange(first, last), counts)
            losers = group_start[winners] + np.arange(start, stop) - pair_offsets[winners]
            weights = 1.0 / (group_count * group_pair_count[winners])
            negative_margin = scores[losers] - scores[winners]
            loss += np.logaddexp(0, negative_margin) @ weights
            derivatives = expit(negative_margin) * weights
            left = group_start[first]
            score_gradient[left:last] += np.bincount(losers - left, weights=derivatives, minlength=last - left)
            score_gradient[first:last] -= np.bincount(winners - first, weights=derivatives, minlength=last - first)
        l2 = settings["l2"]
        return (loss + 0.5 * l2 * (coefficients @ coefficients),
                standardized.T @ score_gradient + l2 * coefficients)

    fit = minimize(objective, np.zeros(standardized.shape[1]), method=settings["solver"], jac=True,
                   options={key: settings[key] for key in ("maxiter", "ftol", "gtol")})
    if not fit.success or not np.all(np.isfinite(fit.x)):
        raise RuntimeError(f"T3 pairwise optimization failed: {fit.message}")
    return fit.x


def fit_fold(rows, validation_start, *, min_train_dates, feature_names=FEATURES, fit_ridge=True):
    """Fit matched estimators from observed labels mature strictly before validation_start.

    Rows are dictionaries with the declared feature vector, decision and feature timestamps,
    end_at, label_available_at, industry, sample_id, and y. Pass the effective development
    cutoff as validation_start for a final fit. The default preserves the original matched Ridge control.
    """
    if type(min_train_dates) is not int or min_train_dates < 1:
        raise ValueError("A positive T3 minimum training date count is required")
    start = _utc(validation_start, cutoff=True)
    if start > _utc(HARD_CUTOFF, cutoff=True):
        raise ValueError("T3 pairwise fitting exceeds the development cutoff")
    groups = _mature_groups(rows, start)
    # An informative group contains at least two distinct labels. Every stock in such a group
    # belongs to a non-tied pair and enters the shared scaler and Ridge.
    keys = sorted(key for key, group in groups.items()
                  if any(row[0] != group[0][0] for row in group[1:]))
    train_dates = len({key[0] for key in keys})
    train_rows = [row for key in keys for row in sorted(groups[key], key=lambda row: (row[0], row[1]))]
    digest = hashlib.sha256()
    for row in train_rows:
        digest.update(_encode(row[1]) + b"\n")
    history = {
        "status": "insufficient_mature_training",
        "train_dates": train_dates, "train_groups": len(keys), "train_rows": len(train_rows),
        "excluded_uninformative_groups": len(groups) - len(keys),
        "train_decisions_through": max((row[3].isoformat() for row in train_rows), default=None),
        "training_labels_mature_through": max((row[4].isoformat() for row in train_rows), default=None),
        "training_features_available_through": max((row[5].isoformat() for row in train_rows), default=None),
        "training_sample_ids_sha256": digest.hexdigest(),
    }
    sizes = np.asarray([len(groups[key]) for key in keys], dtype=np.intp)
    starts = np.cumsum(sizes, dtype=np.intp) - sizes
    outcomes = np.fromiter((row[0] for row in train_rows), dtype=float, count=len(train_rows))
    lower_counts = np.empty(len(train_rows), dtype=np.int64)
    for offset, size in zip(starts, sizes, strict=True):
        group_outcomes = outcomes[offset:offset + size]
        lower_counts[offset:offset + size] = group_outcomes.searchsorted(group_outcomes, side="left")
    pair_offsets = np.concatenate(([0], np.cumsum(lower_counts, dtype=np.int64)))
    history["train_pairs"] = int(pair_offsets[-1])
    if train_dates < min_train_dates:
        return {}, history

    features = np.asarray([row[2] for row in train_rows], dtype=float)
    if features.shape != (len(train_rows), len(feature_names)) or not np.all(np.isfinite(features)):
        raise ValueError("Invalid T3 pairwise feature matrix")
    stock_weights = np.repeat(1.0 / (len(keys) * sizes), sizes)
    pair_counts = pair_offsets[starts + sizes] - pair_offsets[starts]
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(features, sample_weight=stock_weights)
        standardized = scaler.transform(features)
        pairwise = _pairwise_coefficients(standardized, np.repeat(starts, sizes), np.repeat(pair_counts, sizes),
                                          pair_offsets, len(keys))
        scores = {PAIRWISE: LinearScore(scaler, pairwise, 0.0)}
        if fit_ridge:
            ridge = Ridge(alpha=PARAMS[RIDGE]["alpha"], solver=PARAMS[RIDGE]["solver"],
                          fit_intercept=PARAMS[RIDGE]["intercept"])
            ridge.fit(standardized, outcomes, sample_weight=stock_weights)
            scores[RIDGE] = LinearScore(scaler, ridge.coef_, float(ridge.intercept_))
    history["status"] = "fitted"
    return scores, history

