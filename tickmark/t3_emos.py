"""Calibrate frozen daily T3 A/B forecasts using development data only."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from math import isfinite
from pathlib import Path
import shutil
import sys

import numpy as np

from . import data, methods, pipeline, storage, study, t3_history, t3_rff
from . import t3_emos_model as model
from .layout import safe_child
from .resources import JobMeter
from .t3_dual_label import BASELINE_ID, TRADE_RANK


FOLDER = "emos"
MIN_DATES = 60
METRICS = ("crps", "coverage80", "interval_score80", "mean_width80", "lower_miss", "upper_miss")
ARMS = ("volatility", "volatility_and_disagreement")
VOLATILITY = data.FEATURES.index("volatility_20")
ALIGN = ("sample_id", "asset", "benchmark", "decision_at", "available_at", "end_at",
         "label_available_at", "y", "target", "unit", "feature_version", "label_version")
PROTOCOL = {
    "target": "T3", "method": "daily-fixed-center-gaussian-emos-v1",
    "classification": "previously_exposed_development_historical_completed_bar_proxy",
    "label": t3_rff.LABEL, "unit": "decimal return",
    "center": "existing 50/50 blend of elastic_net and shallow_gbr",
    "selection": f"existing AS-OF 13F ranks 1–{TRADE_RANK}, highest equal score per peer, asset tie-break",
    "features": ("volatility_20 squared", "difference of A and B squared"),
    "warmup_mature_dates": MIN_DATES, "validation_sessions_per_full_fold": 20,
    "train": "expanding, all common labels strictly mature before each frozen origin",
    "weights": "within decision date equal rows, then equal dates",
    "primary": "paired date-equal CRPS improvement, 20-session blocks",
    "bootstrap": {"days": [20, 5, 40], "repeats": 2000, "seed": 173},
    "retention": "CRPS paired 95% upper < 0, smaller absolute 80% coverage gap, "
                 "smaller interval score, mean width no greater",
}


def _log(stage, **details):
    print(json.dumps({"stage": stage, **details}, ensure_ascii=False), file=sys.stderr, flush=True)


def _admit(layout, baseline_id):
    cutoff = min(pipeline.CUTOFF, data.HARD_STOP)
    return t3_rff._sources(layout, baseline_id, cutoff)


def _panel(layout, delivery, cutoff, sample):
    loaded = t3_history.load(layout.data, cutoff, include_unclassified=True)
    counts = Counter()
    original_rank = {}

    def bounded():
        for row in data._iter_loaded(loaded, 32):
            counts["all_pit_candidates"] += 1
            if not row["benchmark"]:
                counts["without_peer"] += 1
                continue
            original_rank[row["sample_id"]] = (row["rank"], row["trade_eligible"])
            yield dict(row, feature_version=t3_history.REPLAY, label_version=t3_rff.LABEL)

    upper = methods._utc(cutoff, cutoff=True)
    indexed, content = methods._rows_and_manifest(bounded(), upper)
    if loaded[0]["version"] != delivery or content != sample["content_hash"] or len(indexed) != sample["rows"]:
        raise ValueError("Rebuilt volatility and labels differ from the frozen baseline dataset")
    return indexed, original_rank, sorted(loaded[2]), counts


def _cohort(indexed, rank, run, results, counts):
    rows = []
    values = []
    maturity = []
    origins = []
    cursor = 0
    for fold in methods.iter_evaluation_folds(run, result_store=results):
        p = fold["predictions"]
        origin = fold["weight"]["start"]
        start = cursor
        for a, b, center in zip(p["A"], p["B"], p["equal"], strict=True):
            _, known, row, x = indexed[cursor]
            cursor += 1
            if any(row[key] != center[key] for key in ALIGN):
                raise ValueError("Frozen forecasts and reconstructed samples differ")
            forecasts = (a["prediction"], b["prediction"], center["prediction"])
            paired = all(item is not None and isfinite(item) for item in forecasts)
            if paired and forecasts[2] != (forecasts[0] + forecasts[1]) * 0.5:
                raise ValueError("Frozen fusion center differs from the existing equal blend")
            if not paired:
                counts["without_paired_ab"] += 1
            volatility = x[VOLATILITY] if x is not None and not row["missing_reason"] else np.nan
            if not np.isfinite(volatility):
                counts["without_volatility"] += 1
            if row["y"] is None:
                counts["without_mature_label"] += 1
            gap = forecasts[0] - forecasts[1] if paired else np.nan
            error = row["y"] - forecasts[2] if paired and row["y"] is not None else np.nan
            values.append((error, volatility, gap))
            maturity.append(known.isoformat() if known is not None else "")
            rows.append({key: row[key] for key in ALIGN if key != "y"}
                        | {"center": center["prediction"], "fold": a["fold"]})
        if start == cursor or rows[start]["decision_at"] != origin:
            raise ValueError("Frozen fold origin mismatch")
        origins.append((origin, start, cursor))
    if cursor != len(indexed):
        raise ValueError("Incomplete frozen pair")
    selected = np.zeros(len(rows), dtype=bool)
    for _, group in groupby(range(len(rows)), key=lambda i: rows[i]["decision_at"]):
        winners = {}
        for i in group:
            row = rows[i]
            original, eligible = rank[row["sample_id"]]
            if not eligible or not 1 <= original <= TRADE_RANK or row["center"] is None:
                continue
            key = (-row["center"], row["asset"])
            old = winners.get(row["benchmark"])
            if old is None or key < old[0]:
                winners[row["benchmark"]] = (key, i)
        for _, i in winners.values():
            selected[i] = True
    return rows, np.asarray(values), np.asarray(maturity), origins, selected


def _estimate(values, dates, maturity, limit):
    admitted = np.isfinite(values).all(axis=1) & (maturity != "") & (maturity < limit)
    days, by_date, counts = np.unique(dates[admitted], return_inverse=True, return_counts=True)
    evidence = {"mature_dates": len(days), "mature_rows": int(admitted.sum()),
                "label_maturity_through": str(max(maturity[admitted])) if admitted.any() else None}
    if len(days) < MIN_DATES:
        return None, evidence
    error, volatility, gap = values[admitted].T
    weights = 1.0 / counts[by_date]
    base = model.fit(error, volatility, None, weights)
    candidate = model.fit(error, volatility, gap, weights, nested=base)
    return [base, candidate], evidence


def _daily(dates, positions, scores):
    result = {}
    for day, group in groupby(positions, key=lambda i: dates[i]):
        idx = list(group)
        result[day] = [len(idx), scores[idx].mean(axis=0).tolist()]
    return result


def _predict(values, dates, rows, selected, coefficients):
    valid = np.isfinite(values[:, 1:]).all(axis=1)
    scoreable = valid & np.isfinite(values[:, 0])
    picked = np.flatnonzero(scoreable & selected)
    common = np.flatnonzero(scoreable)
    error, volatility, gap = values.T
    scales = [model.predict(theta, volatility, gap) for theta in coefficients]
    scores = np.stack([model.scores(error, sig) for sig in scales], axis=1)
    strata = defaultdict(dict)
    for day, group in groupby(common, key=lambda i: dates[i]):
        idx = np.array(list(group))
        for band, subset in enumerate(np.array_split(idx[np.argsort(volatility[idx], kind="stable")], 3), 1):
            if len(subset) < 2:
                continue
            low, high = np.array_split(subset[np.argsort(np.abs(gap[subset]), kind="stable")], 2)
            for name, entries in (("low_gap", low), ("high_gap", high)):
                strata[f"volatility_{band}_{name}"][day] = [len(entries), scores[entries].mean(axis=0).tolist()]

    def forecasts():
        for i, row in enumerate(rows):
            center = row["center"]
            limits = [[center - model.Z80 * float(sigma[i]), center + model.Z80 * float(sigma[i])]
                      for sigma in scales] if valid[i] else None
            yield {**row, "fixed_pick": bool(selected[i]), "interval80": limits,
                   "interval_missing_reason": "" if valid[i] else "missing_frozen_ab_or_volatility"}

    diagnostics = dict(all=_daily(dates, common, scores), fixed_picks=_daily(dates, picked, scores), **strata)
    return forecasts, diagnostics, int(valid.sum())


def _averages(daily):
    if not daily:
        return {"rows": 0, "dates": 0}
    numbers = np.mean([value[1] for value in daily.values()], axis=0)
    return {"rows": sum(value[0] for value in daily.values()), "dates": len(daily),
            **{arm: dict(zip(METRICS, metrics, strict=True)) for arm, metrics in zip(ARMS, numbers.tolist(), strict=True)}}


def _decision(daily, calendar):
    summary = _averages(daily)
    if not daily:
        return {"retain": False, "reason": "no_scoreable_validation_folds", "metrics": summary}
    first, last = min(daily), max(daily)
    series = [daily[day][1][1][0] - daily[day][1][0][0] if day in daily else np.nan
              for day in calendar if first <= day <= last]
    if set(daily) - set(calendar):
        raise ValueError("Decision dates missing from the frozen calendar")
    confidence = {str(days): model.paired_interval(series, block_days=days) for days in (20, 5, 40)}
    base, extra = (summary[arm] for arm in ARMS)
    rules = {
        "crps": extra["crps"] < base["crps"] and confidence["20"] is not None and confidence["20"][1] < 0,
        "coverage": abs(extra["coverage80"] - 0.8) < abs(base["coverage80"] - 0.8),
        "interval_score": extra["interval_score80"] < base["interval_score80"],
        "mean_width": extra["mean_width80"] <= base["mean_width80"],
    }
    return {"retain": all(rules.values()), "gates": rules, "metrics": summary,
            "crps_delta_ci95": confidence, "first_date": first, "last_date": last}


def _verified_fold_output(results, identity):
    evidence = storage.read(safe_child(results, "receipt.json"))
    if any(evidence[key] != value for key, value in identity.items()) or any(
        storage.file_hash(safe_child(results, key)) != evidence["files"][key]
        for key in ("intervals.jsonl", "daily_scores.json")
    ):
        raise ValueError("Fold interval publication failed identity or checksum verification")
    return evidence


def _fold(train_root, result_root, run, number, limit, rows, v, dates, maturity, selected, start, stop):
    name = f"fold-{number:05d}"
    path = safe_child(train_root, name)
    results = safe_child(result_root, name)
    identity = {"run": run, "fold": number, "validation_start": limit, "candidate_rows": stop - start}
    receipt_path = safe_child(path, "receipt.json")
    if not receipt_path.is_file():
        coefficients, evidence = _estimate(v[:start], dates[:start], maturity[:start], limit)
        if coefficients is None:
            return {**identity, **evidence, "coefficients": None}, {}
        storage.publish(path, lambda folder: storage.write(folder / "receipt.json", {
            **identity, **evidence, "coefficients": coefficients}))
    receipt = storage.read(receipt_path)
    if any(receipt[k] != value for k, value in identity.items()):
        raise ValueError("Model fold receipt identity mismatch")
    if not results.is_dir():
        forecasts, diagnostics, prediction_count = _predict(v[start:stop], dates[start:stop],
            rows[start:stop], selected[start:stop], receipt["coefficients"])

        def write(folder):
            predictions = folder / "intervals.jsonl"
            storage.write_lines(predictions, forecasts())
            storage.write(folder / "daily_scores.json", diagnostics)
            storage.write(folder / "receipt.json", {**identity, "predictions": prediction_count,
                "files": {f.name: storage.file_hash(f) for f in (predictions, folder / "daily_scores.json")}})

        storage.publish(results, write)
    evidence = _verified_fold_output(results, identity)
    return receipt | {"interval_forecasts": evidence["predictions"]}, storage.read(safe_child(results, "daily_scores.json"))


def train(layout, baseline_id, benchmark_id, meter):
    from . import t3_emos_benchmark

    delivery, cutoff, baseline, results, plan, sample = _admit(layout, baseline_id)
    benchmark = t3_emos_benchmark.read_receipt(layout, benchmark_id)
    if len(benchmark["rounds"]) != 5:
        raise ValueError("All five synthetic optimization rounds must pass before development fit")
    ram = meter.snapshot()
    available = ram.get("system_available_physical_bytes")
    if available is not None and available < benchmark["rounds"][-1]["process_peak_to_date"]["job_peak_commit_bytes"] + sample["rows"] * 8192 + 512 * 1024 ** 2:
        raise RuntimeError("Insufficient available physical memory for the admitted T3 panel")
    if shutil.disk_usage(layout.results).free < sample["rows"] * 4096:
        raise RuntimeError("Insufficient space for the complete cohort's T3 interval forecasts")
    spec = {"delivery": delivery, "cutoff": cutoff, "baseline": baseline.name, "dataset": plan["dataset"],
            "optimization_receipt": benchmark_id, "protocol": PROTOCOL,
            "implementation": pipeline._implementation("t3_emos", "t3_emos_model", "methods", "data", "t3_history", "t3_rff")}
    run = storage.digest(spec)
    training = layout.path("training", "development", "t3", FOLDER, run)
    output = layout.path("results", "development", "t3", FOLDER, run)
    analysis = layout.path("analysis", "development", "t3", FOLDER, run)
    report_path = safe_child(analysis, "report.json")
    if report_path.is_file():
        report = storage.read(report_path)
        if report["run"] != run or report["final_sha256"] != storage.file_hash(safe_child(training, "final.json")):
            raise ValueError("Completed EMOS output does not match its registered run")
        for fold in report["folds"]:
            if fold["coefficients"] is not None:
                name = f"fold-{fold['fold']:05d}"
                keys = ("run", "fold", "validation_start", "candidate_rows")
                _verified_fold_output(safe_child(output, name), {key: fold[key] for key in keys})
        return {"status": "reused", "run": run, "report": str(report_path)}
    with study.track(layout.scope("training", "development"), "fit", spec) as trial:
        _log("read_frozen_development_only", registered=trial.key, run=run, rows=sample["rows"])
        indexed, rank, calendar, counts = _panel(layout, delivery, cutoff, sample)
        rows, values, maturity, origins, selected = _cohort(indexed, rank, baseline, results, counts)
        del indexed, rank
        dates = np.array([row["decision_at"][:10] for row in rows])
        complete_inputs = np.isfinite(values[:, 1:]).all(axis=1)
        counts["common_predictable"] = int(complete_inputs.sum())
        counts["common_mature_scoreable"] = int(np.isfinite(values).all(axis=1).sum())
        counts["fixed_picks"] = int(selected.sum())
        _log("aligned_frozen_development", run=run, folds=len(origins), **counts)
        daily = defaultdict(dict)
        folds = []
        for number, (limit, start, stop) in enumerate(origins):
            receipt, batch = _fold(training, output, run, number, limit, rows, values,
                                   dates, maturity, selected, start, stop)
            for name, records in batch.items():
                if daily[name].keys() & records.keys():
                    raise ValueError("Overlapping validation decision dates")
                daily[name].update(records)
            folds.append({**receipt, "validation_metrics": _averages(batch.get("all", {}))})
            if (number + 1) % 5 == 0 or number + 1 == len(origins):
                _log("walk_forward", run=run, completed=number + 1, folds=len(origins),
                     fitted=sum(r["coefficients"] is not None for r in folds), scored_dates=len(daily["all"]))
        decision = _decision(daily["all"], calendar)
        coefficients, evidence = _estimate(values, dates, maturity, methods._utc(cutoff, cutoff=True).isoformat())
        if coefficients is None:
            raise ValueError("No final model: fewer than 60 fully mature common decision dates")
        fit = {"run": run, "scope": "development", "cutoff_exclusive": cutoff, **evidence,
               "active_arm": ARMS[int(decision["retain"])], "arm_order": ARMS,
               "coefficients": coefficients, "point_forecasts_and_rank": "frozen"}
        final = safe_child(training, "final.json")
        storage.atomic_write(final, fit)
        report = {"run": run, "status": "complete", "trial": trial.key, "spec": spec,
                  "decision": decision, "admission_counts": dict(counts), "folds": folds,
                  "diagnostics": {name: _averages(records) for name, records in daily.items() if name != "all"},
                  "final": fit, "final_sha256": storage.file_hash(final), "final_path": str(final),
                  "interval_root": str(output), "resources": meter.snapshot(),
                  "base_refits": 0, "formal_test_observations_read": 0}
        storage.publish(analysis, lambda directory: storage.write(directory / "report.json", report))
        trial.result = {"run": run, "report": str(report_path), "retain": decision["retain"]}
    return {"status": "complete", **trial.result, "decision": decision, "coverage": dict(counts), "final": fit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "train"])
    parser.add_argument("--baseline-run", default=BASELINE_ID)
    parser.add_argument("--benchmark")
    args = parser.parse_args()
    if args.action == "status":
        delivery, cutoff, run, _, plan, sample = _admit(pipeline.LAYOUT, args.baseline_run)
        result = {"status": "manifest_ready", "run": run.name, "cutoff_exclusive": cutoff, "delivery": delivery,
                  "dataset": plan["dataset"], "rows": sample["rows"], "folds": plan["fold_count"], "protocol": PROTOCOL}
    else:
        if args.benchmark is None:
            parser.error("train requires the complete five-round synthetic benchmark identity")
        result = train(pipeline.LAYOUT, args.baseline_run, t3_rff._identity(args.benchmark), JobMeter())
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
