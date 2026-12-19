"""Fixed shallow quantile tree fits on the shared T6 next-open proxy panel."""
import numpy as np
from threadpoolctl import threadpool_limits

from . import t6_overnight_proxy_fit as proxy_fit
from .t6_overnight_tree_engine import fit_quantiles


METHODS = proxy_fit.METHODS[1:]
SAMPLE_FIELDS = (
    "train_rows", "train_dates", "low_tail_dates", "high_tail_dates",
    "latest_training_maturity_day", "eligible_prediction_rows",
)


def fit_panel(rows, days, cutoff, baseline_folds, optimization):
    rows, calendar, sessions, day_ids, maturity, gaps, anchors = proxy_fit._panel_arrays(rows, days, cutoff)
    folds = [
        {"fold": j, "first_day": calendar[start],
         "last_day": calendar[min(start + proxy_fit.FOLD_DAYS, len(calendar)) - 1], "methods": {}}
        for j, start in enumerate(range(0, len(calendar), proxy_fit.FOLD_DAYS))
    ]
    keys = ("fold", "first_day", "last_day")
    if len(folds) != len(baseline_folds) or any(
        any(fold[key] != linear[key] for key in keys) for fold, linear in zip(folds, baseline_folds)
    ):
        raise ValueError("T6 tree and linear time folds differ")

    native = {"E": anchors}
    raw = {"E": anchors}
    reordered = {"E": np.zeros(len(rows), dtype=bool)}
    matched = {}
    final = {}
    final_models = {}
    final_cutoff = np.datetime64(cutoff, "D")
    previous_positions, previous_matrix = None, None
    with threadpool_limits(limits=1):
        for method in METHODS:
            positions, matrix = proxy_fit._features(rows, method)
            stage_days = day_ids[positions]
            stage_maturity = maturity[positions]
            stage_gaps = gaps[positions]
            stage_anchors = anchors[positions]
            forecasts = native[method] = np.full_like(anchors, np.nan)
            raw_forecasts = raw[method] = np.full_like(anchors, np.nan)
            changed_order = reordered[method] = np.zeros(len(rows), dtype=bool)

            control = None
            if previous_positions is not None:
                if len(positions):
                    loc = np.searchsorted(previous_positions, positions)
                    if np.any(loc >= len(previous_positions)) or not np.array_equal(previous_positions[loc], positions):
                        raise ValueError(f"T6 {method} inputs require the preceding layer")
                    control = previous_matrix[loc]
                matched[method] = np.full_like(anchors, np.nan)

            samples = proxy_fit._fold_samples(stage_days, stage_maturity, stage_gaps, stage_anchors, sessions)
            for fold, linear, (train, test, _, record) in zip(folds, baseline_folds, samples, strict=True):
                fold["methods"][method] = record
                linear_record = linear["methods"][method]
                if any(record[key] != linear_record[key] for key in SAMPLE_FIELDS):
                    raise ValueError(f"T6 {method} row eligibility differs from linear fold {fold['fold']}")
                if record["status"] != "ready":
                    if linear_record["status"] == "fit":
                        raise ValueError("T6 linear fit failed the shared fold admission")
                    continue
                target_rows = positions[test]
                train_gaps, train_anchors = stage_gaps[train], stage_anchors[train]
                weights = proxy_fit._weights(stage_days[train])
                _, residual = fit_quantiles(matrix[train], train_gaps, train_anchors, weights, matrix[test],
                                            optimization=optimization)
                raw_predictions = residual + stage_anchors[test]
                if not np.isfinite(raw_predictions).all():
                    raise ValueError(f"T6 {method} tree forecast is not finite")
                sorted_predictions = np.sort(raw_predictions, axis=1)
                raw_forecasts[target_rows] = raw_predictions
                forecasts[target_rows] = sorted_predictions
                changed_order[target_rows] = np.any(raw_predictions != sorted_predictions, axis=1)
                record.update(status="fit", fits=3, reordered_rows=int(changed_order[target_rows].sum()))
                if control is not None:
                    _, control_residual = fit_quantiles(control[train], train_gaps, train_anchors, weights,
                                                        control[test], optimization=optimization)
                    control_predictions = control_residual + stage_anchors[test]
                    if not np.isfinite(control_predictions).all():
                        raise ValueError(f"T6 {method} matched tree forecast is not finite")
                    matched[method][target_rows] = np.sort(control_predictions, axis=1)
                    record["matched_control_fits"] = 3

            use = np.isfinite(stage_gaps) & np.isfinite(stage_anchors).all(axis=1) & (stage_maturity < final_cutoff)
            train_dates = int(np.unique(stage_days[use]).size)
            lower = int(np.unique(stage_days[use & (stage_gaps < stage_anchors[:, 0])]).size)
            upper = int(np.unique(stage_days[use & (stage_gaps > stage_anchors[:, 2])]).size)
            final[method] = {"rows": int(use.sum()), "dates": train_dates,
                             "low_tail_dates": lower, "high_tail_dates": upper,
                             "status": "insufficient_final_dates"}
            if train_dates >= proxy_fit.MIN_TRAIN_DATES and min(lower, upper) >= proxy_fit.MIN_TAIL_DATES:
                final_models[method], _ = fit_quantiles(
                    matrix[use], stage_gaps[use], stage_anchors[use], proxy_fit._weights(stage_days[use]),
                    optimization=optimization,
                )
                final[method].update(status="fit", latest_maturity=str(stage_maturity[use].max()),
                                     feature_count=matrix.shape[1], fits=3)
            previous_positions, previous_matrix = positions, matrix
    return {"native": native, "raw": raw, "reordered": reordered, "matched": matched, "folds": folds,
            "day_ids": day_ids, "final": final, "models": final_models}


def prediction_rows(rows, fitted, baseline_lines, line_impact):
    predictions = proxy_fit._prediction_rows(
        rows, fitted["day_ids"], fitted["native"], fitted["reordered"], fitted["folds"],
    )
    for i, item in enumerate(predictions):
        for method in proxy_fit.METHODS:
            record = item["methods"][method]
            native = fitted["native"][method][i]
            record["native_quantiles"] = native.tolist() if np.isfinite(native).all() else None
            record["native_raw_quantiles"] = fitted["raw"][method][i].tolist() if record["native_quantiles"] else None
            reference = baseline_lines[method][i]
            for j, name in enumerate(("stop", "defer", "resume")):
                counts = line_impact[method][name]
                current = record[name]
                available_before = np.isfinite(reference[j])
                if current is not None and available_before:
                    counts["comparable_rows"] += 1
                    if abs(current - reference[j]) > 1e-10:
                        counts["changed_rows"] += 1
                elif current is not None or available_before:
                    counts["changed_availability_rows"] += 1
        yield item

