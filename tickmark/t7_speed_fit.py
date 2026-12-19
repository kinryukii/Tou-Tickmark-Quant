"""Expanding-window Ridge for admitted T7 speed labels in account-NAV basis points."""
from dataclasses import dataclass

import numpy as np

from .t8_fit import BATCH, StreamingRidge


FEATURES = ("signal_advantage", "liquidity_cost", "tax_state")
OPTIMIZATIONS = (
    "reference_fold_scan_and_refit",
    "index_label_maturity",
    "advance_ridge_moments",
    "reuse_fit_batch_buffers",
    "predict_whole_validation_fold",
    "enlarge_bounded_fit_batches",
)
FIT_BATCH_MAX = 4 * BATCH


@dataclass(frozen=True)
class Fold:
    start_at: int
    test_start: int
    test_stop: int


def fit_oof(features, outcome, mature_at, decision_at, folds, *, stage):
    """Yield each fold, train size and prediction for a complete admitted feature array.

    The caller assigns folds in decision order, using integer clocks on one common scale.
    Rows with missing outcomes receive predictions but are excluded from fitting.
    Cutoff, point-in-time feature and execution-evidence admission belong to the caller.
    """
    if stage not in range(len(OPTIMIZATIONS)):
        raise ValueError("unknown T7 speed fit stage")
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(outcome, dtype=np.float64)
    decision = np.asarray(decision_at, dtype=np.int64)
    maturity = np.asarray(mature_at, dtype=np.int64)
    width = len(FEATURES)
    if (x.shape != (len(y), width) or y.ndim != 1 or decision.shape != y.shape
            or maturity.shape != y.shape or not np.isfinite(x).all() or np.isinf(y).any()
            or (decision[1:] < decision[:-1]).any()
            or ((maturity <= decision) & np.isfinite(y)).any()):
        raise ValueError("invalid T7 speed inputs")
    valid = np.isfinite(y)
    sorted_rows = sorted_clock = None
    if stage:
        rows = np.flatnonzero(valid)
        sorted_rows = rows[np.argsort(maturity[rows], kind="stable")]
        sorted_clock = maturity[sorted_rows]

    model = StreamingRidge(width) if stage >= 2 else None
    cursor = last_stop = 0
    fit_batch = FIT_BATCH_MAX if stage >= 5 else BATCH
    work_x = np.empty((fit_batch, width)) if stage >= 3 else None
    work_y = np.empty(fit_batch) if stage >= 3 else None

    for fold in folds:
        lo, hi, clock = fold.test_start, fold.test_stop, fold.start_at
        if (not last_stop <= lo < hi <= len(y) or decision[lo] != clock
                or (lo and decision[lo - 1] >= clock)
                or (hi < len(y) and decision[hi - 1] >= decision[hi])):
            raise ValueError("invalid T7 speed walk-forward fold")
        last_stop = hi
        if stage:
            stop = sorted_clock.searchsorted(clock, side="left")
            new_rows = sorted_rows[cursor:stop]
        else:
            new_rows = np.flatnonzero(valid & (maturity < clock))
        if stage >= 2:
            cursor = stop
        else:
            model = StreamingRidge(width)
        for start in range(0, len(new_rows), fit_batch):
            indices = new_rows[start:start + fit_batch]
            if work_x is None:
                model.update(x[indices], y[indices])
            else:
                size = len(indices)
                np.take(x, indices, axis=0, out=work_x[:size], mode="clip")
                np.take(y, indices, out=work_y[:size], mode="clip")
                model.update(work_x[:size], work_y[:size])
        if model.n < 2:
            raise ValueError("T7 speed fit requires at least two matured rows")
        trained = model.model()
        if stage >= 4:
            prediction = trained.predict(x[lo:hi])
        else:
            prediction = np.empty(hi - lo)
            for start in range(lo, hi, BATCH):
                stop = min(start + BATCH, hi)
                prediction[start - lo:stop - lo] = trained.predict(x[start:stop])
        yield fold, model.n, prediction
