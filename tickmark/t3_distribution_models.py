"""T3 conditional distributions from forest leaves and historically dated neighbors."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .t3_direction_models import PARAMS as DIRECTION_PARAMS

OPTIONS = {"qrf": (10, 25), "knn": (25, 50)}
_BATCH_SIZE = 96
_MIN_DATES = 20
_MIN_CLASS = DIRECTION_PARAMS["minimum_rows_per_direction_class"]
_QUANTILE = 0.10
PARAMS = {
    "qrf": {
        "options": OPTIONS["qrf"],
        "estimator": {"n_estimators": 100, "max_depth": 7, "max_features": "sqrt",
                      "random_state": 63319, "bootstrap": True, "n_jobs": 1},
        "tree_budget": "fixed 100 for both representative and all rolling folds to bound repeat fitting",
        "split_targets": "own total return and sector-relative total return in separate forests",
        "bootstrap": "scikit-learn 1.9 samples with probability proportional to inverse rows per historical date",
        "quantile": _QUANTILE,
        "leaf_weight": "normalized training bootstrap multiplicities in each leaf, then equal weight over trees",
    },
    "knn": {
        "options": OPTIONS["knn"],
        "scaling": "separate fold-local equal-date StandardScaler for own and relative labels",
        "distance": "Euclidean across the full standardized feature vector",
        "selection": "all observations up to and including the kth distance",
        "weights": "equal total mass per represented date, distributed within each date by inverse distance",
        "zero": "if any training distances are exactly zero, use only the exact matches",
    },
    "eligibility": {"minimum_decision_dates": _MIN_DATES, "minimum_own_rows_per_class": _MIN_CLASS,
                    "qrf_min_rows": "twice minimum leaf", "knn_min_rows": "configured neighbor count"},
    "concentration": "Kish effective stock-day count and numbers of distinct dates and securities",
}


def _matrix(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("T3 distribution models require complete numeric feature rows")
    return x


def _day_weights(days):
    counts = np.bincount(days)
    return 1.0 / counts[days]


def _groups(values):
    order = np.argsort(values, kind="stable")
    return ((int(key), np.fromiter(indices, dtype=np.intp))
            for key, indices in groupby(order, key=values.__getitem__))


@dataclass(frozen=True)
class _Forest:
    estimator: RandomForestRegressor
    groups: tuple
    n_observations: int

    def weights(self, x):
        matrix = np.zeros((len(x), self.n_observations))
        for known, query in zip(self.groups, self.estimator.apply(x).T, strict=True):
            for leaf, query_rows in _groups(query):
                train_rows, weight = known[leaf]
                matrix[np.ix_(query_rows, train_rows)] += weight
        return matrix / len(self.groups)


@dataclass(frozen=True)
class _Neighbors:
    scaler: StandardScaler
    x: np.ndarray
    days: np.ndarray
    count: int

    def weights(self, x):
        distances = cdist(self.scaler.transform(x), self.x, metric="euclidean")
        result = np.zeros_like(distances)
        for i, distance in enumerate(distances):
            edge = np.partition(distance, self.count - 1)[self.count - 1]
            zero = distance == 0.0
            if zero.any():
                selected = np.flatnonzero(zero)
                raw = np.ones(len(selected))
            else:
                selected = np.flatnonzero(distance <= edge)
                # Keeps the ratios of inverse distances and avoids overflow for very small distances.
                raw = distance[selected].min() / distance[selected]
            days = self.days[selected]
            by_day = np.bincount(days, weights=raw)
            weight = raw / by_day[days]
            result[i, selected] = weight / weight.sum()
        return result


@dataclass(frozen=True)
class _Distribution:
    locator: _Forest | _Neighbors
    values: np.ndarray
    days: np.ndarray
    assets: np.ndarray
    moments: np.ndarray | None
    classes_supported: bool


@dataclass(frozen=True)
class Model:
    name: str
    option: int
    own: _Distribution | None
    relative: _Distribution | None
    feature_count: int
    audit: dict


def _fit_forest(x, values, days, minimum_leaf):
    tree = RandomForestRegressor(min_samples_leaf=minimum_leaf, **PARAMS["qrf"]["estimator"])
    # With the pinned sklearn, sample_weight sets bootstrap probabilities. The resulting count
    # already incorporates the date weight, so the empirical leaf must not apply it again.
    tree.fit(x, values, sample_weight=_day_weights(days))
    observed_leaves = tree.apply(x)
    groups = []
    for leaves, bootstrap in zip(observed_leaves.T, tree.estimators_samples_, strict=True):
        multiplicity = np.bincount(bootstrap, minlength=len(x))
        positive = np.flatnonzero(multiplicity)
        leaf_members = {}
        for leaf, support in _groups(leaves[positive]):
            indices = positive[support]
            weight = multiplicity[indices]
            leaf_members[leaf] = indices, weight / weight.sum()
        groups.append(leaf_members)
    return _Forest(tree, tuple(groups), len(x))


def _fit_target(name, x, values, days, assets, option, moments):
    order = np.argsort(values, kind="stable")
    x, values = x[order], values[order]
    _, day_codes = np.unique(days[order], return_inverse=True)
    _, asset_codes = np.unique(assets[order], return_inverse=True)
    class_counts = moments[:, :3].sum(axis=0).astype(int) if moments is not None else None
    evidence = {"rows": len(x), "dates": len(np.unique(day_codes)), "assets": len(np.unique(asset_codes)),
                "class_counts": class_counts.tolist() if class_counts is not None else None,
                "fitted": False, "probabilities_fitted": False}
    minimum_rows = 2 * option if name == "qrf" else option
    if evidence["dates"] < _MIN_DATES or len(x) < minimum_rows:
        return None, evidence
    classes_supported = class_counts is not None and bool(np.all(class_counts >= _MIN_CLASS))
    if name == "qrf":
        locator = _fit_forest(x, values, day_codes, option)
    else:
        scaler = StandardScaler().fit(x, sample_weight=_day_weights(day_codes))
        locator = _Neighbors(scaler, scaler.transform(x), day_codes, option)
    evidence.update(fitted=True, probabilities_fitted=classes_supported)
    return _Distribution(locator, values, day_codes, asset_codes,
                         moments[order] if moments is not None else None, classes_supported), evidence


def fit(name, x, targets, assets, days, option, *, probe=False):
    """Fit mature own and relative label supports independently for one fixed candidate."""
    if name not in OPTIONS or option not in OPTIONS[name]:
        raise ValueError(f"Unregistered T3 distribution model option: {name}/{option}")
    x = _matrix(x)
    labels = np.asarray(targets, dtype=float)
    assets, days = np.asarray(assets, dtype=str), np.asarray(days, dtype=str)
    if labels.shape != (len(x), 6) or assets.shape != (len(x),) or days.shape != (len(x),):
        raise ValueError("T3 distribution model row identities and labels differ")
    if np.isinf(labels).any() or (assets == "").any() or (days == "").any():
        raise ValueError("Invalid T3 distribution model labels or row identities")
    own = ~np.isnan(labels[:, 0])
    if not np.array_equal(~np.isnan(labels[:, :5]), np.broadcast_to(own[:, None], (len(x), 5))):
        raise ValueError("T3 own class and both magnitude targets require the same admitted own label")
    relative = ~np.isnan(labels[:, 5])
    outcomes = labels[own, :5]
    if ((outcomes[:, :3] < 0).any() or (outcomes[:, :3] > 1).any()
            or not np.array_equal(outcomes[:, :3].sum(axis=1), np.ones(len(outcomes)))
            or not np.equal(np.rint(outcomes[:, :3]), outcomes[:, :3]).all()
            or (outcomes[:, 3:] < 0).any() or (np.min(outcomes[:, 3:], axis=1) > 0).any()):
        raise ValueError("Invalid T3 direction classes or positive/negative magnitude labels")
    with threadpool_limits(limits=1):
        own_model, own_audit = _fit_target(
            name, x[own], outcomes[:, 3] - outcomes[:, 4], days[own], assets[own], option, outcomes)
        relative_model, relative_audit = _fit_target(
            name, x[relative], labels[relative, 5], days[relative], assets[relative], option, None)
    audit = {"name": name, "option": option, "own": own_audit, "relative": relative_audit,
             "representative": bool(probe)}
    return Model(name, option, own_model, relative_model, x.shape[1], audit)


def _distribution(model, x, output, prefix, target):
    if model is None:
        return
    for offset in range(0, len(x), _BATCH_SIZE):
        rows = slice(offset, offset + _BATCH_SIZE)
        weight = model.locator.weights(x[rows])
        if model.moments is not None:
            values = weight @ model.moments
            if model.classes_supported:
                output["probability"][rows] = values[:, :3]
            output["up"][rows] = values[:, 3]
            output["down"][rows] = values[:, 4]
        else:
            output["relative"][rows] = weight @ model.values
        # Values are sorted in ascending order, so the first crossing gives the weighted ECDF inverse.
        crossing = np.argmax(np.cumsum(weight, axis=1) >= _QUANTILE, axis=1)
        output[target][rows] = model.values[crossing]
        output[prefix + "neighbors_n"][rows] = 1.0 / np.sum(np.square(weight), axis=1)
        for name, identity in (("neighbors_assets", model.assets), ("neighbors_days", model.days)):
            output[prefix + name][rows] = [len(np.unique(identity[support > 0])) for support in weight]


def predict(model, x, assets):
    x = _matrix(x)
    if len(assets) != len(x) or x.shape[1] != model.feature_count:
        raise ValueError("T3 distribution prediction features and row identities differ")
    columns = ("up", "down", "relative", "q10", "relative_q10", "neighbors_n", "neighbors_assets",
               "neighbors_days", "relative_neighbors_n", "relative_neighbors_assets", "relative_neighbors_days")
    output = {name: np.full(len(x), np.nan) for name in columns}
    output["probability"] = np.full((len(x), 3), np.nan)
    with threadpool_limits(limits=1):
        _distribution(model.own, x, output, "", "q10")
        _distribution(model.relative, x, output, "relative_", "relative_q10")
    return output
