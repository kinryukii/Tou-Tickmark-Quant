"""Fixed T4 predictors for mature, single-side decision-versus-wait advantages."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import methods
from .t4_intraday import GBDT
from .t4_intraday_data import REALTIME_FEATURES, WIDE_FILL_THRESHOLD

_GATE = "relative_log_volume_5m"
_SLOPE = "side_signed_return_5m"
_GATE_COL = REALTIME_FEATURES.index(_GATE)
_SLOPE_COL = REALTIME_FEATURES.index(_SLOPE)
_CLOCK = REALTIME_FEATURES.index("minutes_since_open")
_FILL = REALTIME_FEATURES.index("expected_fill_fraction")
_HISTORY = REALTIME_FEATURES.index("capacity_history_count")
_INTERACTIONS = [_SLOPE, "price_range_5m"]
_INTERACTION_COLS = [REALTIME_FEATURES.index(name) for name in _INTERACTIONS]

PARAMS = {
    "str": {"ridge": dict(methods.PARAMS["ridge"]), "gate_feature": _GATE,
            "gate_center": 0.0, "gate_steepness": 2.0,
            "interactions": list(_INTERACTIONS),
            "design": "all realtime main effects, centered logistic gate, and gate times listed features; fold StandardScaler"},
    "str_no_interaction": {"ridge": dict(methods.PARAMS["ridge"]),
                           "design": "identical to str with the gate-product columns removed"},
    "extra_trees": {"n_estimators": 32, "max_depth": 5, "min_samples_leaf": 32,
                    "max_features": 1.0, "bootstrap": False, "n_jobs": 1, "random_state": 47},
    "mixed_slope": {"population_alpha": methods.PARAMS["ridge"]["alpha"],
                    "deviation_alpha": 32.0, "random_slope": _SLOPE,
                    "group": "asset; unseen assets receive zero deviations",
                    "estimation": "joint penalized least squares; unpenalized fixed intercept, standardized fixed slopes, independent Gaussian asset intercept and slope with fixed common precision"},
    "quantile_90": {**GBDT, "loss": "quantile", "quantile": 0.90,
                    "max_bins": 63, "min_samples_leaf": 20},
    "historical_quantile_90": {"quantile": 0.90, "minute_bin": 60,
                               "wide_fill_threshold": WIDE_FILL_THRESHOLD,
                               "capacity": "unknown with zero historical sessions, otherwise tight or wide at the decision minute",
                               "quantile_method": "linear", "unseen_cell": "fold-wide quantile"},
}


def _str_design(x, interactions):
    params = PARAMS["str"]
    gate = expit(params["gate_steepness"] * (x[:, _GATE_COL] - params["gate_center"])) - 0.5
    columns = [x, gate]
    if interactions:
        columns.append(x[:, _INTERACTION_COLS] * gate[:, None])
    return np.column_stack(columns)


@dataclass
class _Regression:
    estimator: object
    str_interactions: bool | None = None

    def predict(self, x, assets):
        x = np.asarray(x)
        if self.str_interactions is not None:
            x = _str_design(x, self.str_interactions)
        return self.estimator.predict(x)


def _assets(assets, count):
    values = np.asarray(assets)
    if values.ndim == 0:
        return np.broadcast_to(values, (count,))
    if values.shape != (count,):
        raise ValueError("Supply one asset per T4 feature row")
    return values


@dataclass
class _MixedSlope:
    scaler: StandardScaler
    fixed: np.ndarray
    names: np.ndarray
    deviations: np.ndarray

    @classmethod
    def fit(cls, x, y, assets):
        """Eliminate each 2x2 random-effect block before solving the fixed effects."""
        scaler = StandardScaler().fit(x)
        z = scaler.transform(np.asarray(x, dtype=np.float64))
        design = np.column_stack((np.ones(len(z)), z))
        del z
        fixed_penalty = np.full(design.shape[1], PARAMS["mixed_slope"]["population_alpha"])
        fixed_penalty[0] = 0.0
        gram = design.T @ design + np.diag(fixed_penalty)
        rhs = design.T @ y
        names, groups, counts = np.unique(assets, return_inverse=True, return_counts=True)
        order = np.argsort(groups, kind="stable")
        # Stored blocks scale with asset count and feature width, not the square of asset count.
        block_fixed = np.empty((len(names), 2, design.shape[1]))
        block_target = np.empty((len(names), 2))
        offset = 0
        random_penalty = np.eye(2) * PARAMS["mixed_slope"]["deviation_alpha"]
        for i, count in enumerate(counts):
            rows = order[offset:offset + count]
            part = design[rows]
            random = part[:, [0, 1 + _SLOPE_COL]]
            cross = random.T @ part
            small = random.T @ random + random_penalty
            block_fixed[i] = np.linalg.solve(small, cross)
            block_target[i] = np.linalg.solve(small, random.T @ y[rows])
            gram -= cross.T @ block_fixed[i]
            rhs -= cross.T @ block_target[i]
            offset += count
        fixed = np.linalg.solve(gram, rhs)
        return cls(scaler, fixed, names, block_target - block_fixed @ fixed)

    def predict(self, x, assets):
        z = self.scaler.transform(np.asarray(x, dtype=np.float64))
        result = self.fixed[0] + z @ self.fixed[1:]
        names = _assets(assets, len(z))
        index = np.minimum(np.searchsorted(self.names, names), len(self.names) - 1)
        seen = self.names[index] == names
        delta = self.deviations[index[seen]]
        result[seen] += delta[:, 0] + z[seen, _SLOPE_COL] * delta[:, 1]
        return result


def _cells(x):
    params = PARAMS["historical_quantile_90"]
    hour = np.floor(x[:, _CLOCK] / params["minute_bin"]).astype(np.int64)
    capacity = np.where(x[:, _HISTORY] > 0, 1 + (x[:, _FILL] >= params["wide_fill_threshold"]), 0)
    return 3 * hour + capacity


@dataclass
class _HistoricalQuantile:
    cells: np.ndarray
    values: np.ndarray
    fallback: float

    @classmethod
    def fit(cls, x, y):
        params = PARAMS["historical_quantile_90"]
        cells, counts = np.unique(keys := _cells(x), return_counts=True)
        partitions = np.split(y[np.argsort(keys, kind="stable")], np.cumsum(counts[:-1]))
        values = [np.quantile(part, params["quantile"], method=params["quantile_method"])
                  for part in partitions]
        fallback = np.quantile(y, params["quantile"], method=params["quantile_method"])
        return cls(cells, np.asarray(values), float(fallback))

    def predict(self, x, assets):
        keys = _cells(np.asarray(x))
        index = np.minimum(np.searchsorted(self.cells, keys), len(self.cells) - 1)
        return np.where(self.cells[index] == keys, self.values[index], self.fallback)


def fit_tabular(X, y, assets):
    """Fit on a single fold/side, using every supplied finite, mature training row.

    y is the net advantage of executing now. Both quantile models predict its
    upper conditional quantile in the original units; they do not choose actions.
    """
    x = np.asarray(X)
    y = np.asarray(y, dtype=np.float64)
    if (x.ndim != 2 or x.shape[1] != len(REALTIME_FEATURES) or not len(x)
            or y.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("T4 tabular fit requires aligned, finite rows in REALTIME_FEATURES order")
    assets = _assets(assets, len(x))
    with threadpool_limits(limits=1):
        fitted = {}
        for name, interactions in (("str", True), ("str_no_interaction", False)):
            estimator = methods._model("ridge").fit(_str_design(x, interactions), y)
            fitted[name] = _Regression(estimator, interactions)
        fitted["extra_trees"] = _Regression(ExtraTreesRegressor(**PARAMS["extra_trees"]).fit(x, y))
        fitted["mixed_slope"] = _MixedSlope.fit(x, y, assets)
        fitted["quantile_90"] = _Regression(HistGradientBoostingRegressor(**PARAMS["quantile_90"]).fit(x, y))
        fitted["historical_quantile_90"] = _HistoricalQuantile.fit(x, y)
    return fitted
