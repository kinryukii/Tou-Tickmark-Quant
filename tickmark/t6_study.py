"""Nested forward development study on the expanded T6 vintage delivery."""
from importlib.metadata import version
import sys
from time import perf_counter

import numpy as np

from . import methods, pipeline, registry, storage, study, t6_fit, t6_optimize, t6_vintage
from .layout import safe_child
from .resources import JobMeter
from .t6_study_scores import summarize


ACCEPTANCE_KEYS = {
    "candidate_security_days": "candidates",
    "minute_ready_security_days": "minute_ready",
    "dual_frequency_security_days": "both_features",
    "dual_frequency_both_mature": "both_with_both_mature",
    "securities_dual_frequency_both_mature": "both_mature_security_count",
}


METHODS = ("A", "B", "C", "D", "C_full")
TAILS = (("downside", .10), ("upside", .90))
DAILY_FEATURES = t6_vintage.DAILY_FEATURES


def _protocol():
    minimum, width = (pipeline.CONFIG[name] for name in ("first_train_dates", "fold_dates"))
    return {
        "target": "T6",
        "input_clock": "as_published",
        "design": "expanded-vintage-nested-five-rounds",
        "evidence": "exploratory_development_existing_exposure",
        "tails": dict(TAILS),
        "label_version": t6_vintage.LABEL_VERSION,
        "dual_feature_version": t6_vintage.FEATURE_VERSION,
        "daily_features": DAILY_FEATURES,
        "dual_features": t6_vintage.FEATURES,
        "methods": {
            "A": registry.describe("T6")["rolling_baseline"],
            "B": {"ewma_sessions": t6_vintage.EWMA_DAYS, "decay": t6_vintage.EWMA_DECAY, "uses_A_when_missing": True},
            "C": "daily features, trained and evaluated on the D-eligible fit population",
            "D": "daily and minute features, matched to C",
            "C_full": "daily features, final and fold fits use all admitted daily-ready labels",
        },
        "selection": {tail: t6_optimize.search_plan(alpha, min_train_dates=minimum, fold_dates=width)
                      for tail, alpha in TAILS},
        "first_train_dates": minimum,
        "fold_dates": width,
        "workers": 1,
        "early_daily_policy": "include earlier point-in-time daily rows in chronological training; evaluate the frozen main window",
        "primary_comparison": "downside B with A fallback versus A; date-equal paired pinball",
        "minute_comparison": "D versus C on native paired predictions",
        "bootstrap_blocks": [10, 5, 20],
        "bootstrap_draws": 3000,
        "bootstrap_seed": 47,
        "versions": {name: version(name) for name in ("numpy", "pyarrow", "scikit-learn")},
        "code": pipeline._implementation("t6_study", "t6_study_scores", "t6_optimize", "t6_vintage",
                                         "t6_vintage_delivery", "t6_roster", "t6_samples", "t6_fit",
                                         "methods", "data", "labels"),
    }


def _time(value):
    return np.datetime64(methods._utc(value, cutoff=True).replace(tzinfo=None), "us")


def _array(rows, feature, length, clock):
    matrix = np.full((len(rows), length), np.nan, dtype=float)
    for i, row in enumerate(rows):
        vals = row[feature]
        if vals is not None:
            if row[clock] is None or _time(row[clock]) > _time(row["decision_at"]):
                raise ValueError(f"T6 feature availability exceeds decision: {feature}")
            matrix[i] = vals
    return matrix


def _prepare(rows, cutoff):
    decision = np.asarray([_time(r["decision_at"]) for r in rows])
    if np.any(decision >= _time(cutoff)) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("T6 decision outside development or duplicate sample")
    days = decision.astype("datetime64[D]")
    daily = _array(rows, "daily_features", len(DAILY_FEATURES), "daily_features_available_at")
    dual = _array(rows, "features", len(t6_vintage.FEATURES), "features_available_at")
    daily_ready, dual_ready = (np.isfinite(x).all(axis=1) for x in (daily, dual))
    if np.any(dual_ready & ~daily_ready):
        raise ValueError("T6 dual features require the matching daily features")
    daily_columns = list(range(4)) + [dual.shape[1] - 3, dual.shape[1] - 2]
    if not np.array_equal(daily[dual_ready], dual[dual_ready][:, daily_columns]):
        raise ValueError("T6 daily features differ between paired trees")
    labels = {}
    for tail, alpha in TAILS:
        y = np.asarray([r[tail] for r in rows], dtype=float)
        m = np.asarray([_time(r["label_available_by_output"][tail])
                        if tail in r["label_available_by_output"] else np.datetime64("NaT", "us")
                        for r in rows])
        observed = np.isfinite(y)
        wrong_sign = (y > 0) if alpha < .5 else (y < 0)
        if np.any(observed & (np.isnat(m) | (m <= decision) | (m >= _time(cutoff)) | wrong_sign)):
            raise ValueError("T6 tail has an invalid sign or label maturity")
        labels[tail] = y, m
    return decision, days, daily, dual, daily_ready, dual_ready, labels


def _bounds(row):
    return {k: row[k] for k in ("sample_id", "asset", "decision_at", "stress_at_decision",
                               "minute_age_days", "missing_reason")}


def _select(prepared, anchor, tail, alpha, minimum, width):
    decision, _, daily, dual, _, dual_ready, labels = prepared
    y, maturity = labels[tail]
    shared = dual_ready & np.isfinite(y) & (decision < anchor) & (maturity < anchor)
    search = t6_optimize.select_parameters(
        dates=decision[shared], maturity=maturity[shared], labels=y[shared], daily=daily[shared],
        dual=dual[shared], cutoff=anchor, alpha=alpha, min_train_dates=minimum, fold_dates=width,
    )
    return shared, search


def _plan_fold(prepared, anchor, training, minimum, width):
    path = safe_child(training, "selection.json")
    if path.is_file():
        chosen = storage.read(path)
        if chosen["anchor"] != str(anchor):
            raise ValueError("T6 cached selection anchor differs")
        return chosen["tails"], 0
    chosen = {tail: _select(prepared, anchor, tail, alpha, minimum, width)[1] for tail, alpha in TAILS}
    storage.atomic_write(path, {"anchor": str(anchor), "tails": chosen})
    return chosen, sum(result["fit_count"] for result in chosen.values())


def _cut(prepared, tail, scope, anchor):
    decision, dates, daily, dual, daily_ready, dual_ready, labels = prepared
    y, maturity = labels[tail]
    complete = daily_ready if scope == "C_full" else dual_ready
    train = complete & np.isfinite(y) & (decision < anchor) & (maturity < anchor)
    return (dual if scope == "D" else daily), train, dates, y, maturity


def _model(prepared, where, spec, scope, tail, params, anchor, minimum, final=False):
    import joblib
    from sklearn.ensemble import GradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    matrix, train, dates, y, maturity = _cut(prepared, tail, scope, anchor)
    train_dates = np.unique(dates[train])
    train_rows = int(np.count_nonzero(train))
    if train_rows < 2 or len(train_dates) < minimum:
        return None, None, False
    method = registry.describe("T6")["outputs"][tail]
    identity = {"target": "T6", "method": method, "study": spec, "model": scope, "tail": tail,
                "params": params, "train_before": str(anchor), "final": final}
    directory = safe_child(where, storage.digest(identity))

    def build(temp):
        model = GradientBoostingRegressor(**params)
        with threadpool_limits(limits=1):
            model.fit(matrix[train], y[train])
        weights = temp / "model.joblib"
        joblib.dump(model, weights, compress=3)
        storage.write(temp / "receipt.json", {
            "spec": identity, "train_rows": train_rows, "train_dates": len(train_dates),
            "first_decision": str(train_dates[0]), "last_decision": str(train_dates[-1]),
            "labels_mature_through": str(max(maturity[train])), "model_sha256": storage.file_hash(weights),
        })

    created = storage.publish(directory, build)
    model = t6_fit.load_t6_model(directory)
    receipt = storage.read(safe_child(directory, "receipt.json"))
    if receipt["train_rows"] != train_rows or receipt["train_dates"] != len(train_dates):
        raise ValueError("Cached T6 training counts disagree with eligible data")
    return model, {"model": str(directory), "train_rows": train_rows,
                   "train_dates": len(train_dates), "labels_mature_through": receipt["labels_mature_through"]}, created


def _outer_fold(rows, prepared, validation, training, out, spec, anchor, minimum, width, meter):
    fold_file = safe_child(out, "receipt.json")
    if fold_file.is_file():
        receipt = storage.read(fold_file)
        if (receipt["anchor"] != str(anchor) or receipt["prediction_sha256"]
                != storage.file_hash(safe_child(out, "predictions.jsonl"))):
            raise ValueError("T6 fold receipt does not match cached predictions")
        return receipt, 0, 0

    started, before = perf_counter(), meter.snapshot()
    if validation[0] == 0:
        chosen = {}
        added = 0
    else:
        chosen, added = _plan_fold(prepared, anchor, training, minimum, width)
    day_count = len(np.unique(prepared[1][validation]))
    predictions = [{**_bounds(rows[i]), "tails": {}} for i in validation]
    summaries = {}
    for tail, alpha in TAILS:
        y, maturity = prepared[-1][tail]
        direction = "down" if alpha < .5 else "up"
        forecasts = {name: np.full(len(validation), np.nan) for name in METHODS[2:]}
        tail_summary = {"scored_optimization_rounds": chosen.get(tail, {}).get("scored_rounds", 0)}
        if tail in chosen:
            for name in forecasts:
                model, details, created = _model(prepared, safe_child(training, "models"), spec, name,
                                                 tail, chosen[tail]["params"], anchor, minimum)
                added += int(created)
                tail_summary[name] = details
                if model is not None:
                    matrix, _, _, _, _ = _cut(prepared, tail, name, anchor)
                    valid = np.isfinite(matrix[validation]).all(axis=1)
                    if np.any(valid):
                        forecasts[name][valid] = t6_optimize.predict(model, matrix[validation[valid]], alpha)
        for j, i in enumerate(validation):
            row = rows[i]
            values = {"A": row["baselines"][tail], "B": row["ewma_baseline_" + direction]}
            values.update({name: float(p[j]) if np.isfinite(p[j]) else None for name, p in forecasts.items()})
            predictions[j]["tails"][tail] = {
                "y": float(y[i]) if np.isfinite(y[i]) else None,
                "label_available_at": None if np.isnat(maturity[i]) else str(maturity[i]),
                "native": values,
                "reasons": {
                    "A": "insufficient_mature_history",
                    "B": "insufficient_mature_scaled_history_or_volatility",
                    "C": row["daily_missing_reason"] or "fewer_than_required_mature_matched_training_dates",
                    "D": row["missing_reason"] or "fewer_than_required_mature_matched_training_dates",
                    "C_full": row["daily_missing_reason"] or "fewer_than_required_mature_daily_training_dates",
                },
            }
        summaries[tail] = tail_summary

    def build(temp):
        path = temp / "predictions.jsonl"
        storage.write_lines(path, predictions)
        storage.write(temp / "receipt.json", {
            "anchor": str(anchor), "rows": len(predictions), "dates": day_count,
            "tails": summaries, "prediction_sha256": storage.file_hash(path),
            "seconds": round(perf_counter() - started, 3), "resources_before": before,
            "resources_after": meter.snapshot(),
        })

    published = storage.publish(out, build)
    return storage.read(fold_file), added, storage.tree_bytes(out) if published else 0


def _input_coverage(rows, prepared, first_decision):
    _, dates, _, _, daily_ready, dual_ready, labels = prepared
    eligible = dates >= np.datetime64(first_decision)
    dual_mature = dual_ready & np.isfinite(labels["downside"][0]) & np.isfinite(labels["upside"][0])
    window_dates = np.unique(dates[eligible])
    if not len(window_dates):
        raise ValueError("T6 main decision window is missing")
    return {
        "candidate_security_days": int(np.count_nonzero(eligible)), "decision_days": len(window_dates),
        "first_decision": str(window_dates[0]), "last_decision": str(window_dates[-1]),
        "daily_ready_security_days": int(np.count_nonzero(daily_ready & eligible)),
        "minute_ready_security_days": sum(bool(r["minute_ready"]) for r, ok in zip(rows, eligible) if ok),
        "dual_frequency_security_days": int(np.count_nonzero(dual_ready & eligible)),
        "dual_frequency_both_mature": int(np.count_nonzero(dual_mature & eligible)),
        "securities_dual_frequency_both_mature": len({r["asset"] for r, ok in zip(rows, dual_mature & eligible) if ok}),
        "early_daily_ready_security_days": int(np.count_nonzero(daily_ready & ~eligible)),
        "early_candidate_security_days": int(np.count_nonzero(~eligible)),
        "early_daily_mature_by_tail": {
            tail: int(np.count_nonzero(daily_ready & ~eligible & np.isfinite(values[0])))
            for tail, values in labels.items()
        },
    }


def _study(rows, state, trial, protocol, scope, meter):
    project = pipeline.LAYOUT
    prepared = _prepare(rows, state["cutoff"])
    decision, dates, *_ = prepared
    coverage = _input_coverage(rows, prepared, state["first_decision"])
    if scope == "development":
        expected = state["acceptance_counts"]
        actual = {source: coverage[metric] for metric, source in ACCEPTANCE_KEYS.items()}
        if expected != actual:
            raise ValueError(f"T6 input acceptance mismatch, expected {expected}; actual {actual}")
    unique = np.unique(dates[dates >= np.datetime64(state["first_decision"])])
    minimum, width = (protocol[k] for k in ("first_train_dates", "fold_dates"))
    training = project.path("training", scope, "t6", "optimization", trial.key)
    results = project.path("results", scope, "t6", "optimization", trial.key)
    fits = result_bytes = 0
    folds = []
    representative = None
    for start in [0, *range(minimum, len(unique), width)]:
        end = min(len(unique), start + (width if start else minimum))
        validation = np.flatnonzero((dates >= unique[start]) & (dates <= unique[end - 1]))
        fold = f"fold-{len(folds):03d}"
        destination = safe_child(results, fold)
        receipt, new, written = _outer_fold(rows, prepared, validation, safe_child(training, fold),
                                             destination, trial.key, min(decision[validation]), minimum, width, meter)
        fits += new
        result_bytes += written
        if representative is None and any(t.get("C") for t in receipt["tails"].values()):
            representative = {"fold": fold, "seconds": receipt["seconds"],
                              "before": receipt["resources_before"], "after": receipt["resources_after"],
                              "training_bytes": storage.tree_bytes(safe_child(training, fold)),
                              "result_bytes": storage.tree_bytes(destination)}
        folds.append({**receipt, "predictions": str(safe_child(destination, "predictions.jsonl"))})
        print(f"T6 {fold}: {receipt['rows']} decisions, {new} new fits", file=sys.stderr, flush=True)

    score_dir = safe_child(results, "evaluation")

    def write_scores(temp):
        groups = (storage.read_lines(f["predictions"]) for f in folds)
        scores, coverage = summarize((row for group in groups for row in group), TAILS, METHODS)
        storage.write(temp / "paired-scores.json", scores)
        storage.write(temp / "coverage.json", coverage)

    if storage.publish(score_dir, write_scores):
        result_bytes += storage.tree_bytes(score_dir)
    anchor = _time(state["cutoff"])
    chosen, new = _plan_fold(prepared, anchor, safe_child(training, "final"), minimum, width)
    fits += new
    if any(selection["scored_rounds"] != 5 for selection in chosen.values()):
        raise ValueError("T6 final fit requires all five optimization rounds scored for each tail")
    final = {}
    for tail, alpha in TAILS:
        final[tail] = {}
        for name in METHODS[2:]:
            model, receipt, created = _model(prepared, safe_child(training, "final", "models"), trial.key,
                                             name, tail, chosen[tail]["params"], anchor, minimum, final=True)
            if not receipt:
                raise ValueError(f"No mature final T6 data for {tail} {name}")
            matrix, train, _, _, _ = _cut(prepared, tail, name, anchor)
            if not np.isfinite(t6_optimize.predict(model, matrix[train][:1], alpha)).all():
                raise ValueError("Reloaded T6 final model has a nonfinite prediction")
            final[tail][name] = receipt
            fits += int(created)

    output = {
        "target": "T6", "status": "development_five_round_fit_complete",
        "classification": trial.classification, "scope": scope, "registered_fit": trial.key,
        "cutoff": state["cutoff"], "delivery_id": state["delivery_id"],
        "coverage": coverage, "final_optimization": str(safe_child(training, "final", "selection.json")),
        "final_models": final, "folds": folds, "representative_fold": representative,
        "paired_scores": str(safe_child(score_dir, "paired-scores.json")),
        "coverage_report": str(safe_child(score_dir, "coverage.json")),
        "independent_test_evidence": False,
    }
    completed = safe_child(results, "completed")
    if storage.publish(completed, lambda temp: storage.write(temp / "receipt.json", output)):
        result_bytes += storage.tree_bytes(completed)
    receipt = str(safe_child(completed, "receipt.json"))
    trial.result = {"target": "T6", "status": output["status"], "receipt": receipt,
                    "new_fits": fits, "new_result_bytes": result_bytes, "resources": meter.snapshot()}
    return {**output, "receipt": receipt, "new_fits": fits, "new_result_bytes": result_bytes}


def command(action):
    from . import t6_vintage_delivery

    if action not in ("status", "train"):
        raise ValueError("T6 expanded vintage accepts status and development training")
    project, scope = pipeline.LAYOUT, "development"
    state = t6_vintage_delivery.preflight(project.data, cutoff=pipeline.CUTOFF, expanded=True)
    if action == "status" or not state["ready"]:
        return {**state, "target": "T6", "scope": scope}, 0 if action == "status" else 2
    if state["kind"] != "real" or state["cutoff"] > pipeline.CUTOFF:
        raise ValueError("T6 expanded development input is not an admitted real delivery")
    protocol = _protocol()
    spec = {"protocol": protocol, "delivery_id": state["delivery_id"], "cutoff": state["cutoff"]}
    project.path("training", scope, "research_trials.sqlite3")
    with study.track(project.scope("training", scope), "fit", spec) as trial:
        registration = project.path("training", scope, "t6", "optimization", trial.key, "registration.json")
        if not registration.is_file():
            storage.atomic_write(registration, spec)
        meter = JobMeter()
        rows = t6_vintage_delivery.prepare_t6(
            project.data, cutoff=state["cutoff"], expected_delivery_id=state["delivery_id"],
            expanded=True, study_features=True,
        )
        if not rows or any(r["delivery_id"] != state["delivery_id"] for r in rows):
            raise ValueError("T6 expanded frozen delivery changed after registration")
        return _study(rows, state, trial, protocol, scope, meter), 0
