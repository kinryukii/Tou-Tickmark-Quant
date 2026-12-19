"""Fold-local T3 sector probabilities with a historical log-prior offset."""

from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from . import t3_direction_models as direction
from .methods import HARD_CUTOFF, _utc


SECTORS = ("XLC", "XLF", "XLI", "XLK", "XLV", "XLY")
CLASSES = direction.CLASSES
FEATURES = ("ret_5", "volatility_20", "overnight_total_return_gap")
BASE_INDEXES = (1, 5, 7)
METHODS = ("gam", "linear_three_offset", "restricted_historical", "full_historical")
PARAMS = {
    "flat_abs_return": direction.PARAMS["flat_abs_return"],
    "historical_additive_count": direction.PARAMS["historical_additive_count"],
    "minimum_rows_per_direction_class": direction.PARAMS["minimum_rows_per_direction_class"],
    "stock_weights": direction.PARAMS["stock_weights"],
    "offset_prior": "all_mature_sector_own_outcomes",
    "fit_intercept": False,
    "mean_logloss_l2": 0.25,
    "spline": {"n_knots": 3, "degree": 2, "knots": "uniform", "extrapolation": "constant",
               "include_bias": False},
    "spline_scale": "standardize_each_column_then_divide_by_sqrt_columns_per_predictor",
    "constant_feature_span": 1e-12,
    "optimizer": {"method": "L-BFGS-B", "maxiter": 150, "ftol": 1e-12, "gtol": 1e-8},
}


def extract(base_features):
    """Take the three inputs from the established eight-column T3 base vector."""
    if base_features is None:
        return None
    if len(base_features) != BASE_INDEXES[-1] + 1:
        raise ValueError("Expected the eight-column T3 base vector")
    return _three_features(tuple(base_features[index] for index in BASE_INDEXES))


def _three_features(values):
    if values is None:
        return None
    if len(values) != len(FEATURES):
        raise ValueError("Expected three T3 GAM features")
    if None in values:
        return None
    features = tuple(map(float, values))
    if not np.isfinite(features).all():
        raise ValueError("Non-finite T3 GAM features")
    return features


def _summarize(block, start):
    size = block.before(start)
    classes = direction.classify(block.outcomes[:size])
    counts = np.bincount(classes, minlength=len(CLASSES))
    evidence = {
        **block.describe(size),
        "direction_counts": dict(zip(CLASSES, map(int, counts), strict=True)),
    }
    smoothed = counts + PARAMS["historical_additive_count"]
    prior = smoothed / smoothed.sum() if size else None
    return size, classes, counts, prior, evidence


@dataclass(frozen=True)
class _Transform:
    active: np.ndarray
    spline: SplineTransformer | None
    scaler: StandardScaler | None
    divisor: float

    def apply(self, features):
        if self.scaler is None:
            return np.empty((len(features), 0), dtype=float)
        raw = features[:, self.active]
        basis = self.spline.transform(raw) if self.spline is not None else raw
        return self.scaler.transform(basis) / self.divisor


def _transformed(features, *, additive):
    active = np.ptp(features, axis=0) > PARAMS["constant_feature_span"]
    raw = features[:, active]
    if raw.shape[1] == 0:
        return _Transform(active, None, None, 1.0), raw
    spline = SplineTransformer(**PARAMS["spline"]).fit(raw) if additive else None
    basis = spline.transform(raw) if spline is not None else raw
    divisor = np.sqrt(basis.shape[1] / raw.shape[1])
    scaler = StandardScaler()
    standardized = scaler.fit_transform(basis) / divisor
    return _Transform(active, spline, scaler, float(divisor)), standardized


def _coefficients(features, classes, offset):
    shape = features.shape[1], len(CLASSES)
    if not shape[0]:
        return np.zeros(shape, dtype=float)
    rows = np.arange(len(classes))
    penalty = PARAMS["mean_logloss_l2"]

    def objective(flat):
        coefficients = flat.reshape(shape)
        logits = features @ coefficients + offset
        log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -log_probs[rows, classes].mean() + 0.5 * penalty * (flat @ flat)
        residuals = np.exp(log_probs)
        residuals[rows, classes] -= 1
        gradient = features.T @ residuals / len(classes) + penalty * coefficients
        return loss, gradient.ravel()

    settings = PARAMS["optimizer"]
    fitted = minimize(objective, np.zeros(np.prod(shape), dtype=float), jac=True, method=settings["method"],
                      options={key: settings[key] for key in ("maxiter", "ftol", "gtol")})
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise RuntimeError(f"T3 GAM offset optimization failed: {fitted.message}")
    return fitted.x.reshape(shape)


@dataclass(frozen=True)
class _Offset:
    transform: _Transform
    coefficients: np.ndarray

    def predict(self, features, offset):
        return softmax(self.transform.apply(features) @ self.coefficients + offset, axis=1)


@dataclass(frozen=True)
class SectorModel:
    all_own_probabilities: np.ndarray
    restricted_probabilities: np.ndarray
    gam: _Offset | None
    linear: _Offset | None

    def predict(self, features):
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
            raise ValueError("Expected a finite observations-by-three T3 GAM feature matrix")
        result = {
            "restricted_historical": np.repeat(self.restricted_probabilities[None, :], len(x), axis=0),
            "full_historical": np.repeat(self.all_own_probabilities[None, :], len(x), axis=0),
        }
        if self.gam is not None:
            offset = np.log(self.all_own_probabilities)
            for name, estimator in zip(METHODS[:2], (self.gam, self.linear), strict=True):
                result[name] = estimator.predict(x, offset) if len(x) else np.empty((0, len(CLASSES)))
        return result


@dataclass(frozen=True)
class Training:
    cutoff: datetime
    sectors: dict

    def fit(self, validation_start, *, min_train_dates):
        start = _utc(validation_start, cutoff=True)
        if start > self.cutoff or type(min_train_dates) is not int or min_train_dates < 1:
            raise ValueError("Invalid T3 GAM fold start or minimum training dates")
        stamp = direction._clock_key(start)
        models, history = {}, {}
        with threadpool_limits(limits=1):
            for industry, (historic, blocks) in self.sectors.items():
                _, _, _, prior, all_evidence = _summarize(historic, stamp)
                block = blocks.get(("base", "own"))
                evidence = history[industry] = {"all_own": all_evidence, "restricted_own": None,
                                                "status": "no_mature_restricted_examples"}
                if block is None:
                    continue
                size, classes, counts, restricted, details = _summarize(block, stamp)
                evidence["restricted_own"] = details
                if size == 0:
                    continue
                gam, linear = None, None
                if details["dates"] < min_train_dates:
                    evidence["status"] = "insufficient_mature_training"
                elif counts.min() < PARAMS["minimum_rows_per_direction_class"]:
                    evidence["status"] = "insufficient_direction_classes"
                else:
                    features = block.matrix[:size]
                    offset = np.log(prior)
                    additive_transform, additive = _transformed(features, additive=True)
                    linear_transform, standardized = _transformed(features, additive=False)
                    gam = _Offset(additive_transform, _coefficients(additive, classes, offset))
                    linear = _Offset(linear_transform, _coefficients(standardized, classes, offset))
                    evidence["status"] = "fitted"
                models[industry] = SectorModel(prior, restricted, gam, linear)
        return models, history


def pack(rows, *, cutoff=HARD_CUTOFF):
    """Retain fold training blocks using explicit three-field inputs when the row supplies them."""
    limit = _utc(cutoff, cutoff=True)
    if limit > _utc(HARD_CUTOFF, cutoff=True):
        raise ValueError("T3 GAM input exceeds the development cutoff")
    clock = lru_cache(maxsize=2048)(_utc)

    fields = ("sample_id", "industry", "decision_at", "end_at", "own_return", "own_label_available_at")

    def projected():
        for row in rows:
            if row.get("industry") not in SECTORS or clock(row["decision_at"]) >= limit:
                continue
            available = row.get("own_label_available_at")
            if row.get("own_return") is None or (available and clock(available) >= limit):
                continue
            if "gam_features" in row:
                features = _three_features(row["gam_features"])
                published = row.get("gam_features_available_at")
            else:
                features = extract(row.get("base_features"))
                published = row.get("base_features_available_at", row.get("features_available_at"))
            yield {**{field: row.get(field) for field in fields},
                   "base_features": features, "features_available_at": published}

    prepared = direction.pack(projected(), cutoff=limit)
    return Training(limit, prepared.sectors)

