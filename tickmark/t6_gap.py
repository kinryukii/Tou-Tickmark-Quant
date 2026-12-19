"""Registered development study for the T6 five-session overnight-gap task."""
import argparse
from collections import Counter
from importlib.metadata import version
from itertools import islice
import json
from pathlib import Path
import sys

from . import pipeline, storage, study
from .layout import safe_child
from .resources import JobMeter


METHOD = "t6-five-session-overnight-gap-v1"
PREDICTIONS = ("prob", "hist_prob", "q50", "q90", "hist_q50", "hist_q90")
LINES = ("fixed_5pct", "volatility_2x", "history_q10")
BOOTSTRAP_SEED = 20261205
BOOTSTRAP_DRAWS = 1000


def _protocol(feature_names):
    return {
        "target": "T6",
        "method": METHOD,
        "goal": "five-session maximum overnight gap and event probability",
        "clock": "regular_close_plus_five_minutes",
        "horizon_sessions": 5,
        "event_threshold": 0.05,
        "features": list(feature_names),
        "comparison": "mature date-balanced historical event rate and empirical conditional quantiles",
        "weights": "equal dates and equal rows within each date; renormalize on event rows for severity",
        "training": "expanding; labels strictly mature before the fit or selection anchor",
        "first_train_dates": pipeline.CONFIG["first_train_dates"],
        "fold_dates": pipeline.CONFIG["fold_dates"],
        "preprocessing": "within-fold median, missing indicators, mean and population standard deviation",
        "probability_l2": [.001, .01, .1],
        "conditional_pinball_l2": [0, .001, .01],
        "conditional_quantiles": [.50, .90],
        "probability_selection": "inner forward paired date-weighted Brier",
        "severity_selection": "inner forward conditional pinball summed across projected Q50/Q90",
        "fit_support": {"probability_min_dates": 30, "probability_min_per_class": 10,
                        "severity_min_positive_rows": 20, "severity_min_positive_dates": 10},
        "top_alert": "ceil(0.10 times eligible stocks per day); ties by permanent security ID",
        "bootstrap": {"blocks": [5, 10, 20], "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "line_diagnostics": {"fixed_5pct": .05, "volatility_2x": {"sessions": 20, "decay": .94, "multiplier": 2},
                             "history_q10": {"lookback_positions": 60, "minimum_mature_labels": 20},
                             "scoring": "daily touch only; no execution or net-wealth ranking"},
        "development_end_exclusive": pipeline.CUTOFF,
    }


def _path_schema():
    import pyarrow as pa

    return pa.schema([
        ("asset", pa.string()), ("date", pa.string()), ("decision_at", pa.string()),
        ("end_at", pa.string()), ("gap_depth", pa.float64()), ("label_available_at", pa.string()),
        ("gap_first_confirmed_at", pa.string()), ("gap_first_event_session", pa.string()),
        ("observed_gap_depth_lower_bound", pa.float64()), ("features", pa.list_(pa.float64())),
        ("features_available_at", pa.string()),
        ("missing_reason", pa.string()), ("label_missing_reason", pa.string()),
        ("reference_session", pa.string()), ("reference_at", pa.string()), ("reference_close", pa.float64()),
        *((f"{name}_price", pa.float64()) for name in LINES),
        *((f"{name}_daily_touch", pa.bool_()) for name in LINES),
        *((f"{name}_touch_evidence", pa.struct([("source", pa.string()), ("observed_at", pa.string()),
                                                  ("session", pa.string()), ("prior_path_complete", pa.bool_())]))
          for name in LINES),
    ])


def _flatten(row):
    prices = row.get("line_prices") or {}
    touches = row.get("line_touches") or {}
    evidence = row.get("line_touch_details") or {}
    return {**row, **{f"{name}_price": prices.get(name) for name in LINES},
            **{f"{name}_daily_touch": touches.get(name) for name in LINES},
            **{f"{name}_touch_evidence": evidence.get(name) for name in LINES}}


def _project(rows):
    import pyarrow as pa

    schema = _path_schema()
    rows = iter(rows)
    blocks = []
    while batch := list(islice(rows, 4096)):
        blocks.append(pa.RecordBatch.from_pylist([_flatten(row) for row in batch], schema=schema))
    if not blocks:
        raise ValueError("The admitted T6 delivery produced no 13F candidates")
    return pa.Table.from_batches(blocks, schema=schema).sort_by([("date", "ascending"), ("asset", "ascending")])


def _timestamp_ns(value):
    import numpy as np

    return np.datetime64(value.removesuffix("+00:00"), "ns").astype("int64")


def _date_weights(dates):
    import numpy as np

    unique, groups, counts = np.unique(dates, return_inverse=True, return_counts=True)
    return unique, groups, 1.0 / (len(unique) * counts[groups])


def _calibration(prob, event, weights):
    import numpy as np

    groups = np.minimum((prob * 10).astype(int), 9)
    return [
        {"lower": band / 10, "rows": int(mask.sum()), "weight": float(weights[mask].sum()),
         "mean_probability": float(np.average(prob[mask], weights=weights[mask])),
         "event_rate": float(np.average(event[mask], weights=weights[mask]))}
        for band in range(10) if (mask := groups == band).any()
    ]


def _prediction_scores(table, dates, probability, historical, measurements):
    import numpy as np
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve

    finite = np.isfinite(measurements) & np.isfinite(probability) & np.isfinite(historical)
    if not finite.any():
        raise ValueError("T6 has no paired outer probability forecasts")
    y = measurements[finite] >= .05
    observed_dates = dates[finite]
    unique, groups, weights = _date_weights(observed_dates)
    event_weight = np.dot(weights, y)
    details = {}
    for key, values in (("model", probability), ("historical", historical)):
        p = values[finite]
        alerted = np.zeros(len(p), dtype=bool)
        # The Arrow projection is sorted by date and permanent ID. A stable sort fixes alert ties.
        for lo, hi in zip(np.searchsorted(groups, np.arange(len(unique))),
                          np.searchsorted(groups, np.arange(len(unique)), side="right")):
            count = (hi - lo + 9) // 10
            alerted[lo + np.argsort(-p[lo:hi], kind="stable")[:count]] = True
        precision_recall = {}
        if y.any() and not y.all():
            precision, recall, _ = precision_recall_curve(y, p, sample_weight=weights)
            precision_recall = {"pr_auc": float(auc(recall, precision)),
                                "average_precision": float(average_precision_score(y, p, sample_weight=weights))}
        details[key] = {"brier": float(np.dot(weights, (p - y) ** 2)),
                        "top_10pct_rows": int(alerted.sum()), "top_10pct_events": int((alerted & y).sum()),
                        "top_10pct_recall": float(np.dot(weights, alerted & y) / event_weight) if event_weight else None,
                        "calibration": _calibration(p, y, weights), **precision_recall}

    diff = (historical[finite] - y) ** 2 - (probability[finite] - y) ** 2
    days = np.bincount(groups, weights=diff) / np.bincount(groups)
    nonoverlap = np.searchsorted(np.unique(dates), observed_dates) % 5 == 0
    nonoverlap_improvement = None
    if nonoverlap.any():
        _, _, nonoverlap_weights = _date_weights(observed_dates[nonoverlap])
        nonoverlap_improvement = float(np.dot(diff[nonoverlap], nonoverlap_weights))
    years = unique.astype("datetime64[Y]")
    quarters = unique.astype("datetime64[M]").astype(int) % 12 // 3
    event_days = table["gap_first_event_session"].filter(finite).to_pylist()
    assets = table["asset"].filter(finite).to_pylist()
    clusters = Counter((asset, session) for asset, session, positive in zip(assets, event_days, y) if positive and session)
    return {
        **details, "paired_rows": int(finite.sum()), "paired_dates": len(unique), "events": int(y.sum()),
        "date_weighted_event_rate": float(event_weight), "event_stock_session_clusters": len(clusters),
        "largest_cluster_rows": max(clusters.values(), default=0),
        "brier_improvement": float(days.mean()), "brier_improvement_ci95": _intervals(days),
        "nonoverlap_brier_improvement": nonoverlap_improvement,
        "by_year_brier_improvement": {str(year): float(days[years == year].mean()) for year in np.unique(years)},
        "by_quarter_brier_improvement": {
            f"{year}-Q{int(quarter) + 1}": float(days[(years == year) & (quarters == quarter)].mean())
            for year in np.unique(years) for quarter in np.unique(quarters[years == year])
        },
    }


def _intervals(numerator, denominator=None):
    import numpy as np

    denominator = np.ones(len(numerator)) if denominator is None else denominator
    scores = {}
    for width in (5, 10, 20):
        if len(numerator) < 2 * width:
            scores[str(width)] = None
            continue
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        starts = rng.integers(0, len(numerator) - width + 1,
                              size=(BOOTSTRAP_DRAWS, (len(numerator) + width - 1) // width))
        draws = (starts[:, :, None] + np.arange(width)).reshape(BOOTSTRAP_DRAWS, -1)[:, :len(numerator)]
        weight = denominator[draws].sum(axis=1)
        values = numerator[draws].sum(axis=1)[weight > 0] / weight[weight > 0]
        scores[str(width)] = np.quantile(values, [.025, .975]).tolist() if values.size else None
    return scores


def _conditional_scores(dates, result, measurements, probabilities):
    import numpy as np

    base = np.isfinite(probabilities) & np.isfinite(measurements)
    if not base.any():
        return {}
    _, groups, weights = _date_weights(dates[base])
    realized = measurements[base]
    output = {}
    for key, tau in (("q50", .50), ("q90", .90)):
        fitted, historical = result[key][base], result[f"hist_{key}"][base]
        valid = (realized >= .05) & np.isfinite(fitted) & np.isfinite(historical)
        if not valid.any():
            output[key] = {"events": 0}
            continue
        y, w = realized[valid], weights[valid]
        differences = []
        entry = {"events": int(valid.sum()), "dates": len(np.unique(groups[valid]))}
        for label, predictions in (("model", fitted), ("historical", historical)):
            residual = y - predictions[valid]
            loss = np.maximum(tau * residual, (tau - 1) * residual)
            entry[label] = {"pinball": float(np.average(loss, weights=w)),
                            "coverage": float(np.average(residual <= 0, weights=w))}
            differences.append(loss)
        improvement = differences[1] - differences[0]
        shape = max(groups) + 1
        num = np.bincount(groups[valid], weights=w * improvement, minlength=shape)
        den = np.bincount(groups[valid], weights=w, minlength=shape)
        entry["pinball_improvement"] = float(np.average(improvement, weights=w))
        entry["pinball_improvement_ci95"] = _intervals(num, den)
        output[key] = entry
    return output


def _coverage(table, dates, eligible, depth, forecasts):
    import numpy as np

    assets = np.array(table["asset"].to_pylist(), dtype=object)
    suitable = eligible & np.isfinite(depth)
    incomplete = np.isnan(depth)
    lower_bound = table["observed_gap_depth_lower_bound"].to_numpy()
    known_incomplete = incomplete & (lower_bound >= .05)
    line_masks = {name: table[f"{name}_daily_touch"].is_valid().to_numpy(zero_copy_only=False) for name in LINES}
    common = np.logical_and.reduce(list(line_masks.values()))
    return {
        "candidates": len(dates), "candidate_assets": len(np.unique(assets)), "candidate_dates": len(np.unique(dates)),
        "first_decision": str(dates.min()), "last_decision": str(dates.max()),
        "with_point_in_time_reference": int(eligible.sum()), "complete_gap_labels": int(np.isfinite(depth).sum()),
        "qualified_fit_candidates": int(suitable.sum()), "qualified_assets": len(np.unique(assets[suitable])),
        "qualified_dates": len(np.unique(dates[suitable])),
        "qualified_events": int((suitable & (depth >= .05)).sum()),
        "confirmed_events_in_incomplete_windows": int(known_incomplete.sum()),
        "forecast_rows": int(np.isfinite(forecasts).sum()),
        "feature_missing_reasons": dict(Counter(x for x in table["missing_reason"].to_pylist() if x)),
        "label_missing_reasons": dict(Counter(x.split(":", 1)[0]
                                              for x in table["label_missing_reason"].to_pylist() if x)),
        "daily_line_diagnostics": {
            "common_touch_status_rows": int(common.sum()),
            **{name: {
                "price_rows": len(table) - table[f"{name}_price"].null_count,
                "known_touch_status_rows": int(mask.sum()),
                "known_touches": int(sum(x is True for x in table[f"{name}_daily_touch"].to_pylist())),
                "common_panel_touches": int(sum(x is True for x in table[f"{name}_daily_touch"].filter(common).to_pylist())),
            } for name, mask in line_masks.items()},
        },
    }


def _run(table, state, protocol, meter):
    import numpy as np
    from .t6_gap_fit import run_fit

    date_text = table["date"].to_pylist()
    dates = np.array(date_text, dtype="datetime64[D]")
    available = table["label_available_at"].to_pylist()
    depths = table["gap_depth"].to_numpy()
    cut = int(np.datetime64(state["cutoff"], "ns").astype("int64"))
    decision = np.fromiter(map(_timestamp_ns, table["decision_at"].to_pylist()), dtype=np.int64, count=len(dates))
    maturity = np.fromiter((_timestamp_ns(x) if x is not None else np.iinfo(np.int64).max for x in available),
                           dtype=np.int64, count=len(dates))
    if (not (np.all(decision < cut)
             and np.all(np.isfinite(depths) == (maturity != np.iinfo(np.int64).max))
             and np.all(maturity[np.isfinite(depths)] < cut)
             and np.all(maturity[np.isfinite(depths)] > decision[np.isfinite(depths)]))
            or np.any((depths < 0) | (depths > 1))):
        raise ValueError("T6 decision/label crosses its admitted maturity, cutoff or valid depth range")
    if table.select(["date", "asset"]).group_by(["date", "asset"], use_threads=False).aggregate([]).num_rows != len(table):
        raise ValueError("T6 candidate has a duplicate stock and decision date")
    eligible = table["reference_close"].is_valid().to_numpy(zero_copy_only=False)
    width = len(protocol["features"])
    if not eligible.any():
        raise ValueError("No verified point-in-time reference prices in the admitted T6 panel")
    records = table["features"].filter(eligible).to_pylist()
    x = np.array([values if values is not None else [None] * width for values in records], dtype=np.float64)
    before = meter.snapshot()
    observations = []

    def observe(_fold):
        observations.append(meter.snapshot())
        print(f"T6 gap completed chronological block {len(observations)}", file=sys.stderr, flush=True)

    calendar_days, calendar_indices = np.unique(dates, return_index=True)
    print(f"T6 projected {len(dates)} candidates, {eligible.sum()} with a verified reference", file=sys.stderr, flush=True)
    fitted = run_fit(x, dates[eligible], decision[eligible], depths[eligible], maturity[eligible],
                     feature_names=protocol["features"], cutoff_ns=cut,
                     first_train_dates=protocol["first_train_dates"], fold_dates=protocol["fold_dates"],
                     decision_dates=calendar_days, calendar_decision_ns=decision[calendar_indices], observer=observe)
    expanded = {}
    for name in PREDICTIONS:
        values = np.full(len(dates), np.nan)
        values[eligible] = fitted[name]
        expanded[name] = values
    probabilities = expanded["prob"]
    coverage = _coverage(table, dates, eligible, depths, probabilities)
    scores = {"probability": _prediction_scores(table, dates, probabilities, expanded["hist_prob"], depths),
              "conditional_severity": _conditional_scores(dates, expanded, depths, probabilities)}
    return fitted, expanded, coverage, scores, {"after_projection": before, "fold_resources": observations,
                                               "after_fit_and_scoring": meter.snapshot()}


def _synthetic(feature_names, days=104, stocks=180):
    import numpy as np

    rng = np.random.default_rng(17)
    sessions = np.busday_offset("2025-02-18", np.arange(days + 5))
    market = rng.normal(0, .1, (days, 1, 1))
    x = rng.normal(size=(days, stocks, len(feature_names))) + market
    probability = 1 / (1 + np.exp(2.8 - x[:, :, 0] * .9))
    events = rng.uniform(size=(days, stocks)) < probability
    depth = np.where(events, .05 + .025 * rng.exponential(size=(days, stocks)),
                     .045 * rng.uniform(size=(days, stocks)))
    for i, session in enumerate(sessions[:days]):
        decision = f"{session}T20:05:00+00:00"
        finish = f"{sessions[i + 5]}T20:00:00+00:00"
        mature = f"{sessions[i + 5]}T23:00:00+00:00"
        for j in range(stocks):
            features = x[i, j].tolist()
            if (i + j) % 13 == 0:
                features[-1] = None
            label = None if (i + j) % 29 == 0 else float(depth[i, j])
            yield {"asset": f"synthetic-{j:03}", "date": str(session), "decision_at": decision, "end_at": finish,
                   "gap_depth": label, "label_available_at": mature if label is not None else None,
                   "gap_first_event_session": str(sessions[i + 1]) if label and events[i, j] else None,
                   "features": features, "reference_at": decision, "reference_session": str(session),
                   "reference_close": 100.0 if (i + j) % 31 else None}


def _publish(project, scope, trial, table, state, protocol, meter):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    training = project.path("training", scope, "t6", "overnight-gap", trial.key, "fit")
    result = project.path("results", scope, "t6", "overnight-gap", trial.key)
    before = meter.snapshot()
    fitted, expanded, coverage, scores, stages = _run(table, state, protocol, meter)
    model = {"method": METHOD, "feature_order": protocol["features"], "delivery_id": state["delivery_id"],
             "cutoff": state["cutoff"], "final": fitted["final"], "folds": fitted["folds"]}
    published_model = storage.publish(training, lambda temp: storage.write(temp / "models.json", model))
    model_path = safe_child(training, "models.json")
    if storage.read(model_path) != model:
        raise ValueError("T6 existing fit differs from the registered fit")

    def write(temp):
        cols = table.drop_columns(["features"])
        for name, values in expanded.items():
            cols = cols.append_column(name, pa.array(values, mask=~np.isfinite(values)))
        pq.write_table(cols, temp / "paired-predictions.parquet", compression="zstd", row_group_size=8192)
        storage.write(temp / "scores.json", scores)
        storage.write(temp / "coverage.json", coverage)
        payloads = ("scores.json", "coverage.json", "paired-predictions.parquet")
        receipt = {
            "status": "development_gap_fit_complete" if scope == "development" else "synthetic_acceptance_passed",
            "scope": scope, "target": "T6", "method": METHOD, "run": trial.key, "classification": trial.classification,
            "delivery_id": state["delivery_id"], "cutoff": state["cutoff"], "folds": len(fitted["folds"]),
            "model": str(model_path), "model_sha256": storage.file_hash(model_path),
            "new_model_bytes": storage.tree_bytes(training) if published_model else 0,
            "payload_sha256": {name: storage.file_hash(temp / name) for name in payloads},
            "resources": {"after_projection_and_before_analysis": before, **stages, "after_write": meter.snapshot()},
            "admission": state, "exposure": "2025_exposed_development" if scope == "development" else "synthetic",
            "claims": {"2021_2024": "no_admitted_t6_as_published_delivery",
                       "t1_t2_join": "no_admitted_point_in_time_join",
                       "minute_event_models": "no_admitted_timestamped_full_paths",
                       "execution_and_band_selection": "no_admitted_execution_package"},
        }
        storage.write(temp / "receipt.json", receipt)

    return storage.publish(result, write)


def _receipt(project, scope, key, state):
    result_dir = project.path("results", scope, "t6", "overnight-gap", key)
    receipt_path = safe_child(result_dir, "receipt.json")
    if not result_dir.exists():
        return None
    receipt = storage.read(receipt_path)
    model = project.path("training", scope, "t6", "overnight-gap", key, "fit", "models.json")
    if (receipt["run"] != key or receipt["scope"] != scope or receipt["delivery_id"] != state["delivery_id"]
            or receipt["cutoff"] != state["cutoff"] or str(model) != receipt["model"]
            or storage.file_hash(model) != receipt["model_sha256"]):
        raise ValueError("T6 cached fit does not match the registered identity")
    for name in ("scores.json", "coverage.json", "paired-predictions.parquet"):
        if storage.file_hash(safe_child(result_dir, name)) != receipt["payload_sha256"][name]:
            raise ValueError(f"T6 cached result has changed: {name}")
    return {"receipt": str(receipt_path), "result_dir": str(result_dir), "model": str(model), "status": receipt["status"]}


def _spec(project, state, protocol):
    package = Path(__file__).resolve().parent
    dependencies = ("t6_gap.py", "t6_gap_fit.py", "t6_gap_samples.py", "t6_vintage_delivery.py",
                    "t6_vintage.py", "t6_roster.py", "t6_samples.py", "data.py")
    return {"protocol": protocol, "delivery_id": state["delivery_id"], "cutoff": state["cutoff"],
            "source_sha256": {name: storage.file_hash(package / name) for name in dependencies},
            "project": storage.file_hash(project.source / "config" / "project.json"),
            "software": {module: version(module) for module in ("numpy", "scipy", "scikit-learn", "pyarrow")}}


def _registered_run(project, scope, state, rows, protocol):
    spec = _spec(project, state, protocol)
    project.path("training", scope, "research_trials.sqlite3")
    with study.track(project.scope("training", scope), "fit", spec) as trial:
        registration = project.path("training", scope, "t6", "overnight-gap", trial.key, "registration.json")
        if not registration.is_file():
            storage.atomic_write(registration, spec)
        elif storage.read(registration) != spec:
            raise ValueError("T6 existing registration differs")
        completion = _receipt(project, scope, trial.key, state)
        if completion is not None:
            trial.result = {**completion, "reused": True, "new_result_bytes": 0}
        else:
            meter = JobMeter()
            print(f"T6 frozen registration {trial.key}; beginning {scope} projection", file=sys.stderr, flush=True)
            table = _project(rows())
            published = _publish(project, scope, trial, table, state, protocol, meter)
            completion = _receipt(project, scope, trial.key, state)
            trial.result = {**completion, "reused": not published,
                            "new_result_bytes": storage.tree_bytes(Path(completion["result_dir"])) if published else 0,
                            "resources": meter.snapshot()}
        return trial.result


def command(action):
    from . import t6_gap_samples as daily

    project = pipeline.LAYOUT
    protocol = _protocol(daily.FEATURES)
    if action in ("status", "train"):
        state = daily.preflight(project.data, cutoff=pipeline.CUTOFF)
        if action == "status" or not state["ready"]:
            return state, 0 if action == "status" else 2
        if state["kind"] != "real" or state["cutoff"] > pipeline.CUTOFF:
            raise ValueError("T6 gap study requires an admitted development delivery")
        return _registered_run(project, "development", state,
                               lambda: daily.iter_samples(project.data, state=state, cutoff=pipeline.CUTOFF),
                               protocol), 0

    state = {"ready": True, "kind": "synthetic", "delivery_id": "t6-gap-synthetic-v1-104x180",
             "cutoff": pipeline.CUTOFF}
    samples = lambda: _synthetic(daily.FEATURES)
    first = _registered_run(project, "engineering", state, samples, protocol)
    repeat = _registered_run(project, "engineering", state, samples, protocol)
    if not repeat["reused"] or repeat["new_result_bytes"]:
        raise ValueError("T6 gap acceptance did not reuse the completed fit")
    return {**first, "repeat_reused": True}, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "acceptance", "train"))
    try:
        result, code = command(parser.parse_args().action)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=True), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
