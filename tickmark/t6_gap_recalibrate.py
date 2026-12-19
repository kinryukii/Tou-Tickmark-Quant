"""Forward intercept recalibration and diagnostics on the frozen T6 gap panel."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from . import pipeline, storage, study, t6_gap
from .layout import safe_child
from .resources import JobMeter


METHOD = "t6-overnight-gap-forward-intercept-v1"
HIGH_SCORE = .20
COLUMNS = (
    "asset", "date", "decision_at", "end_at", "label_available_at", "gap_depth", "gap_first_event_session",
    "reference_session", "reference_at", "prob", "hist_prob",
)
CLOCK_FIELDS = (
    "date", "decision_at", "end_at", "label_available_at", "gap_first_event_session", "reference_session", "reference_at",
)


def _source(project, key):
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Provide a complete T6 development run identity")
    output = project.path("results", "development", "t6", "overnight-gap", key)
    model = project.path("training", "development", "t6", "overnight-gap", key, "fit", "models.json")
    receipt = storage.read(safe_child(output, "receipt.json"))
    if (receipt.get("run") != key or receipt.get("scope") != "development"
            or receipt.get("status") != "development_gap_fit_complete" or receipt.get("method") != t6_gap.METHOD
            or receipt.get("exposure") != "2025_exposed_development" or receipt.get("model") != str(model)
            or not "2025-01-01" < receipt.get("cutoff", "") <= pipeline.CUTOFF):
        raise ValueError("T6 calibration must bind an intact exposed development gap run")
    return receipt, model, safe_child(output, "paired-predictions.parquet")


def _protocol():
    return {
        "target": "T6",
        "method": METHOD,
        "event": "at least 5% overnight gap down in the next five sessions",
        "panel": "all parent rows with non-null raw probability, historical rate and full gap label",
        "outer_schedule": "reuse parent expanding 20-decision-session fold boundaries",
        "fit": "minimize date-equal binary log loss of sigmoid(logit(frozen forecast)+intercept)",
        "fit_admission": "older parent OOF forecasts with label maturity strictly before anchor",
        "empty_or_single_class": "zero intercept, retain raw OOF forecast",
        "ranking": "date-wise descending score; permanent ID breaks model ties; history uses exact uniform tie expectation",
        "alert_capacity": "ceil(10% of day's frozen paired stocks)",
        "high_score_false_positive_threshold": HIGH_SCORE,
        "bootstrap": {"blocks": [5, 10, 20], "draws": t6_gap.BOOTSTRAP_DRAWS, "seed": t6_gap.BOOTSTRAP_SEED},
        "severity": "retain previously registered historical Q50/Q90; no new model in this study",
        "estimand": "exposed development diagnostic",
    }


def _panel(path, receipt):
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    cutoff = receipt["cutoff"]
    if not set(COLUMNS) <= set(parquet.schema.names):
        raise ValueError("T6 frozen projection lacks required fields")
    for i in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(i)
        for field in CLOCK_FIELDS:
            stats = group.column(parquet.schema.names.index(field)).statistics
            if (stats is None or (not stats.has_min_max and stats.null_count != group.num_rows)
                    or (stats.has_min_max and str(stats.max)[:10] >= cutoff)
                    or (field == "date" and stats.has_min_max and str(stats.min)[:10] < "2025-01-01")):
                raise ValueError(f"Unproved development row-group bound: {field}")
    if storage.file_hash(path) != receipt["payload_sha256"]["paired-predictions.parquet"]:
        raise ValueError("T6 frozen parent projection checksum differs")
    parquet.close()
    scored = ds.field("prob").is_valid() & ds.field("hist_prob").is_valid() & ds.field("gap_depth").is_valid()
    return ds.dataset(path, format="parquet").to_table(columns=list(COLUMNS), filter=scored, use_threads=False)


def _fit_shift(log_odds, event, dates, maturity):
    if not event.size:
        return {"status": "no_mature_oof_history", "intercept": 0.0, "fit_rows": 0, "fit_dates": 0, "fit_events": 0}
    unique, _, weights = t6_gap._date_weights(dates)
    receipt = {"fit_rows": len(event), "fit_dates": len(unique), "fit_events": int(event.sum()),
               "latest_label_maturity_ns": int(maturity.max())}
    if event.all() or not event.any():
        return {**receipt, "status": "single_class_history", "intercept": 0.0}
    rate = float(weights @ event / weights.sum())
    target_odds = logit(rate)
    lower, upper = target_odds - log_odds.max(), target_odds - log_odds.min()

    def gradient(shift):
        return float(weights @ (expit(log_odds + shift) - event))

    shift = brentq(gradient, lower - 1., upper + 1., xtol=1e-12)
    residual = gradient(shift)
    if abs(residual) > 1e-10:
        raise ValueError("T6 weighted intercept solver did not converge")
    return {**receipt, "status": "fit", "intercept": float(shift), "mature_event_rate": rate,
            "score_gradient": residual}


def _walk_forward(prob, event, dates, decision, maturity, folds, cutoff_ns):
    if (np.any(~np.isfinite(prob) | (prob <= 0.) | (prob >= 1.))
            or np.any(maturity <= decision) or np.any(maturity >= cutoff_ns)
            or np.any(decision[1:] < decision[:-1])):
        raise ValueError("Invalid T6 OOF probability or point-in-time panel")
    rank_score = logit(prob)
    adjusted, offsets = prob.copy(), np.zeros(len(dates))
    assigned = np.zeros(len(dates), dtype=bool)
    entries = []
    for fold in folds:
        anchor = fold.get("anchor_ns")
        if anchor is None:
            continue
        lo, hi = np.datetime64(fold["first_date"]), np.datetime64(fold["last_date"])
        anchor_day = np.datetime64(int(anchor), "ns").astype("datetime64[D]")
        valid = (lo <= dates) & (dates <= hi)
        if (anchor_day != lo or not anchor < cutoff_ns or np.any(assigned & valid)
                or np.any(decision[valid] < anchor)):
            raise ValueError("Parent T6 fold does not establish a causal calibration window")
        eligible = (decision < anchor) & (maturity < anchor)
        fit = _fit_shift(rank_score[eligible], event[eligible], dates[eligible], maturity[eligible])
        shift = fit["intercept"]
        if shift != 0.:
            adjusted[valid] = expit(rank_score[valid] + shift)
        offsets[valid] = shift
        assigned |= valid
        entries.append({**fit, "first_date": str(lo), "last_date": str(hi), "anchor_ns": anchor,
                        "score_rows": int(valid.sum()), "score_dates": int(np.unique(dates[valid]).size)})
    if not assigned.all():
        raise ValueError("Some frozen T6 OOF rows could not be traced to their original folds")
    final = _fit_shift(rank_score, event, dates, maturity)
    return adjusted, offsets, entries, {**final, "anchor_ns": cutoff_ns}


def _ranks(asset, score, adjusted, groups):
    by_day = np.split(np.arange(len(asset)), np.flatnonzero(groups[1:] != groups[:-1]) + 1)
    rank = np.empty(len(asset), dtype=np.int32)
    stock_count = np.empty(len(asset), dtype=np.int32)
    made_alert = np.empty(len(asset), dtype=bool)
    alert_fraction = np.empty(len(asset))
    for row in by_day:
        old_order = np.lexsort((asset[row], -score[row]))
        new_order = np.lexsort((asset[row], -adjusted[row]))
        if not np.array_equal(old_order, new_order):
            raise ValueError("T6 intercept unexpectedly changed within-date alert ordering")
        rank[row[old_order]] = np.arange(1, len(row) + 1)
        capacity = (len(row) + 9) // 10
        made_alert[row] = rank[row] <= capacity
        stock_count[row] = len(row)
        alert_fraction[row] = capacity / len(row)
    return by_day, rank, stock_count, made_alert, alert_fraction


def _evaluate(table, parent, model, cutoff):
    import pyarrow as pa

    original = parent["probability"]
    table = table.sort_by([("date", "ascending"), ("asset", "ascending")])
    if (len(table) != original["paired_rows"] or not len(table)
            or table.select(["date", "asset"]).group_by(["date", "asset"], use_threads=False).aggregate([]).num_rows != len(table)):
        raise ValueError("T6 recalibration comparison must preserve every frozen paired stock-date exactly once")
    asset = np.asarray(table["asset"].to_pylist(), dtype=str)
    date_text = table["date"].to_pylist()
    dates = np.array(date_text, dtype="datetime64[D]")
    days, groups, weights = t6_gap._date_weights(dates)
    reference = np.array(table["reference_session"].to_pylist(), dtype="datetime64[D]")
    age = (dates - reference).astype("int64")
    raw, history, depth = (table[key].to_numpy() for key in ("prob", "hist_prob", "gap_depth"))
    event = depth >= .05
    finish, decision, maturity, available = [
        np.fromiter(map(t6_gap._timestamp_ns, table[key].to_pylist()), dtype=np.int64, count=len(dates))
        for key in ("end_at", "decision_at", "label_available_at", "reference_at")]
    if (not np.isfinite(depth).all() or np.any((depth < 0.) | (depth > 1.)) or np.isnat(reference).any()
            or np.any(age < 0) or np.any(available > decision) or np.any(decision >= finish)
            or np.any(finish > maturity) or np.any(~np.isfinite(history) | (history < 0.) | (history > 1.))
            or len(days) != original["paired_dates"] or int(event.sum()) != original["events"]):
        raise ValueError("Frozen T6 score coverage or its feature/label clock changed")
    cutoff_ns = int(np.datetime64(cutoff, "ns").astype("int64"))
    adjusted, shift, folds, final = _walk_forward(raw, event, dates, decision, maturity, model["folds"], cutoff_ns)
    by_day, rank, stock_count, alert, chance = _ranks(asset, raw, adjusted, groups)
    rate = float(weights @ event)
    slices = np.array([f"{date[:4]}-Q{(int(date[5:7])-1)//3+1}" for date in date_text])
    scores = {}
    for key, p in (("raw", raw), ("calibrated", adjusted), ("historical", history)):
        loss = (p - event) ** 2
        scores[key] = {"brier": float(weights @ loss), "mean_probability": float(weights @ p),
                       "high_scores": int((p >= HIGH_SCORE).sum()),
                       "high_score_events": int(((p >= HIGH_SCORE) & event).sum()),
                       "calibration": t6_gap._calibration(p, event, weights)}
    if not np.isclose(scores["raw"]["brier"], original["model"]["brier"], atol=1e-14, rtol=0.):
        raise ValueError("Reconstructed T6 raw Brier no longer matches the frozen panel")
    if not np.isclose(scores["historical"]["brier"], original["historical"]["brier"], atol=1e-14, rtol=0.):
        raise ValueError("Reconstructed T6 historical Brier no longer matches the frozen panel")
    for name, values in (("raw", raw), ("historical", history)):
        improvement = (values - event) ** 2 - (adjusted - event) ** 2
        day_change = np.bincount(groups, weights=improvement) / np.bincount(groups)
        scores[f"improvement_over_{name}"] = {
            "brier": float(day_change.mean()), "ci95": t6_gap._intervals(day_change),
            "by_quarter": {key: float(np.average(improvement[slices == key], weights=weights[slices == key]))
                           for key in np.unique(slices)},
        }
    scores["alerts"] = {"budget_rows": int(alert.sum()), "hits": int((alert & event).sum()),
                        "event_recall": float(weights @ (alert & event) / rate),
                        "uniform_tie_expected_recall": float(weights @ (chance * event) / rate),
                        "raw_and_calibrated_ranks_equal": True}
    active = shift != 0
    scores["calibration_coverage"] = {"adjusted_rows": int(active.sum()), "adjusted_dates": len(np.unique(dates[active])),
                                      "adjusted_events": int(event[active].sum())}
    scores.update(paired_rows=len(dates), decision_dates=len(days), positive_rows=int(event.sum()),
                  date_weighted_event_rate=rate,
                  reference_age_days={"min": int(age.min()), "median": float(np.median(age)), "max": int(age.max())})
    event_days = table["gap_first_event_session"].to_pylist()
    cases, clusters = [], defaultdict(list)
    for i in np.flatnonzero(event | (raw >= HIGH_SCORE)):
        if event[i] and (not event_days[i] or not date_text[i] < event_days[i] <= str(np.datetime64(int(finish[i]), "ns"))[:10]):
            raise ValueError("A complete T6 gap event lacks a valid first jump day")
        peers = by_day[groups[i]]
        peers = peers[peers != i]
        record = {"asset": str(asset[i]), "date": date_text[i],
                  "kind": "confirmed_gap_window" if event[i] else "high_score_false_positive",
                  "event_session": event_days[i] if event[i] else None, "raw_probability": float(raw[i]),
                  "calibrated_probability": float(adjusted[i]), "day_rank": int(rank[i]), "day_stocks": int(stock_count[i]),
                  "forecast_reference_age_days": int(age[i]), "peer_reference_age_median_days":
                      float(np.median(age[peers])) if peers.size else None,
                  "peer_mean_raw_probability": float(raw[peers].mean()) if peers.size else None,
                  "alerted": bool(alert[i])}
        if event[i]:
            clusters[(str(asset[i]), event_days[i])].append(record)
        cases.append(record)
    scores["gap_clusters"] = {"count": len(clusters),
                              "ever_alerted": sum(any(row["alerted"] for row in rows) for rows in clusters.values()),
                              "largest_window_count": max(map(len, clusters.values()), default=0)}
    if len(clusters) != original["event_stock_session_clusters"]:
        raise ValueError("The frozen T6 gap event clustering changed")
    if len(cases) != int(event.sum()) + scores["raw"]["high_scores"] - scores["raw"]["high_score_events"]:
        raise RuntimeError("T6 case diagnosis omitted required stock-dates")
    predictions = table.select(["asset", "date"]).append_column("calibrated_probability", pa.array(adjusted))
    for name, column in (("intercept", shift), ("daily_rank", rank), ("daily_scoring_stocks", stock_count), ("alerted", alert)):
        predictions = predictions.append_column(name, pa.array(column))
    return scores, cases, predictions, {"folds": folds, "at_cutoff": final}


def _cached(project, run, parent_key):
    folder = project.path("results", "development", "t6", "overnight-gap-recalibration", run)
    if not folder.exists():
        return None
    path = safe_child(folder, "receipt.json")
    receipt = storage.read(path)
    model = project.path("training", "development", "t6", "overnight-gap-recalibration", run, "fit", "calibration.json")
    if (receipt["run"] != run or receipt["base_run"] != parent_key or receipt["fit"] != str(model)
            or receipt["fit_sha256"] != storage.file_hash(model)):
        raise ValueError("T6 cached calibration model does not match its registration")
    for name in ("scores.json", "case-diagnostics.jsonl", "calibrated-oof.parquet"):
        if receipt["payload_sha256"][name] != storage.file_hash(safe_child(folder, name)):
            raise ValueError(f"T6 cached calibration payload changed: {name}")
    return {"status": receipt["status"], "receipt": str(path), "panel": receipt["paired_rows"], "fit": str(model)}


def train(parent_key):
    import pyarrow.parquet as pq

    project = pipeline.LAYOUT
    parent, source_model, source_panel = _source(project, parent_key)
    parent_scores = safe_child(source_panel.parent, "scores.json")
    sources = {"model": parent["model_sha256"], "panel": parent["payload_sha256"][source_panel.name],
               "scores": parent["payload_sha256"][parent_scores.name]}
    local_source = Path(__file__).resolve()
    spec = {"protocol": _protocol(), "base_run": parent_key, "base_payload_sha256": sources,
            "cutoff": parent["cutoff"], "sources": {p.name: storage.file_hash(p)
                for p in (local_source, local_source.with_name("t6_gap.py"))}}
    project.path("training", "development", "research_trials.sqlite3")
    with study.track(project.scope("training", "development"), "fit", spec) as trial:
        root = project.path("training", "development", "t6", "overnight-gap-recalibration", trial.key)
        registration = safe_child(root, "registration.json")
        if not registration.is_file():
            storage.atomic_write(registration, spec)
        if storage.read(registration) != spec:
            raise ValueError("T6 recalibration registration changed")
        cached = _cached(project, trial.key, parent_key)
        if cached is not None:
            trial.result = {**cached, "reused": True, "new_result_bytes": 0}
            return trial.result
        meter = JobMeter()
        if storage.file_hash(source_model) != sources["model"] or storage.file_hash(parent_scores) != sources["scores"]:
            raise ValueError("T6 parent model or scores no longer match the frozen receipt")
        model = storage.read(source_model)
        if model["cutoff"] != parent["cutoff"] or model["delivery_id"] != parent["delivery_id"]:
            raise ValueError("T6 parent model availability boundary differs")
        raw = _panel(source_panel, parent)
        scores, cases, predictions, fit = _evaluate(raw, storage.read(parent_scores), model, parent["cutoff"])
        details = {"base_run": parent_key, "method": METHOD, "cutoff": parent["cutoff"], **fit}
        model_dir = safe_child(root, "fit")
        storage.publish(model_dir, lambda temp: storage.write(temp / "calibration.json", details))
        fit_path = safe_child(model_dir, "calibration.json")
        if storage.read(fit_path) != details:
            raise ValueError("Cached T6 intercepts differ from the registered solution")

        def write(temp):
            storage.write(temp / "scores.json", scores)
            storage.write_lines(temp / "case-diagnostics.jsonl", cases)
            pq.write_table(predictions, temp / "calibrated-oof.parquet", compression="zstd", row_group_size=8192)
            names = ("scores.json", "case-diagnostics.jsonl", "calibrated-oof.parquet")
            receipt = {"status": "development_gap_recalibration_complete", "run": trial.key, "method": METHOD,
                       "base_run": parent_key, "cutoff": parent["cutoff"], "exposure": parent["exposure"],
                       "paired_rows": len(predictions), "fit": str(fit_path), "fit_sha256": storage.file_hash(fit_path),
                       "payload_sha256": {name: storage.file_hash(temp / name) for name in names},
                       "resources": meter.snapshot()}
            storage.write(temp / "receipt.json", receipt)

        result = project.path("results", "development", "t6", "overnight-gap-recalibration", trial.key)
        created = storage.publish(result, write)
        cached = _cached(project, trial.key, parent_key)
        trial.result = {**cached, "reused": not created, "new_result_bytes": storage.tree_bytes(result) if created else 0}
        return trial.result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train",))
    parser.add_argument("--base-run", required=True)
    args = parser.parse_args()
    try:
        result = train(args.base_run)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=True), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
