"""Fixed shallow quantile boosting for the T6 overnight-gap study."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn import config_context
from sklearn.ensemble import GradientBoostingRegressor

QUANTILES = (.05, .90, .95)
TREE_PARAMETERS = {
    "loss": "quantile",
    "max_depth": 2,
    "n_estimators": 100,
    "learning_rate": .03,
    "min_samples_leaf": 50,
    "subsample": 1.,
    "random_state": 47,
    "n_iter_no_change": None,
}
OPTIMIZATIONS = (
    "baseline: serial estimator conversion and validation",
    "reuse C-contiguous float32 feature matrices",
    "use column-contiguous training and row-contiguous prediction matrices",
    "check finiteness once and skip repeated finite scans",
    "fit two quantiles concurrently",
    "fit three quantiles concurrently",
)
DEFAULT_OPTIMIZATION = 3


def fit_quantiles(x, gaps, anchors, weights, predict_x=None, *, optimization=DEFAULT_OPTIMIZATION):
    """Return fitted models and residual predictions in QUANTILES order."""
    if optimization not in range(len(OPTIMIZATIONS)):
        raise ValueError("Unrecognized T6 tree optimization stage")
    if optimization == 1:
        x = np.ascontiguousarray(x, dtype=np.float32)
    elif optimization >= 2:
        x = np.asfortranarray(x, dtype=np.float32)
    if optimization and predict_x is not None:
        predict_x = np.ascontiguousarray(predict_x, dtype=np.float32)

    gaps = np.asarray(gaps, dtype=np.float64)
    anchors = np.asarray(anchors, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    assume_finite = optimization >= 3
    if assume_finite:
        arrays = (x, gaps, anchors, weights)
        if predict_x is not None:
            arrays += (predict_x,)
        if any(not np.isfinite(values).all() for values in arrays):
            raise ValueError("T6 quantile-tree inputs must be finite")

    def fit(quantile_index):
        model = GradientBoostingRegressor(alpha=QUANTILES[quantile_index], **TREE_PARAMETERS)
        target = gaps - anchors[:, quantile_index]
        if assume_finite and not np.isfinite(target).all():
            raise ValueError("T6 quantile-tree residual targets must be finite")
        # scikit-learn's configuration is local to the fitting thread.
        with config_context(assume_finite=assume_finite):
            model.fit(x, target, sample_weight=weights)
            residuals = model.predict(predict_x) if predict_x is not None else None
        return model, residuals

    workers = optimization - 2 if optimization >= 4 else 1
    indices = range(len(QUANTILES))
    if workers == 1:
        fitted = tuple(map(fit, indices))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fitted = tuple(pool.map(fit, indices))
    models, residuals = zip(*fitted, strict=True)
    return models, np.column_stack(residuals) if predict_x is not None else None
