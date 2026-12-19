"""Register and run the T3 residual-momentum, disclosure-vote and ranking study."""
from collections import Counter
from itertools import groupby
from pathlib import Path
import hashlib
import json
import sys

from . import data, methods, storage, study, t3_challenger, t3_expanded_input, t3_pairwise
from . import t3_rank_evaluation as evaluate
from . import t3_residual_momentum, t3_vote_change

DESIGN = "historical-t3-within-industry-ranking-v1"
FROZEN_RUN = "6cc4371e69b9dd78df26d4bd8b9d3684167eb072dce2e3df4ed7667d88644936"
FROZEN_INPUT = "8d466e7a89e028c6a3d4a5018380dd2bf6e95abf8d3b39fd9f6bfa84cc404ed8"
BASE = ("A", "B", "C", "D")
COMPARISON = ("A", "D", "frozen_three", "equal_rank_blend", *t3_pairwise.METHODS)


def _progress(stage, **fields):
    print(json.dumps({"stage": stage, **fields}, ensure_ascii=False), file=sys.stderr, flush=True)


def _old_reference(layout, cutoff):
    run = layout.path("training", "development", "t3", "challenger", "models", "runs", FROZEN_RUN)
    results = layout.path("results", "development", "t3", "challenger", "models")
    plan = storage.read(run / "manifest.json")
    if storage.digest(plan) != run.name:
        raise ValueError("Original T3 run identity mismatch")
    dataset = storage.read(results / "datasets" / plan["dataset"] / "manifest.json")
    if (dataset["data_version"] != FROZEN_INPUT or dataset["target"] != "T3"
            or methods._utc(dataset["cutoff"]) > methods._utc(cutoff, cutoff=True)):
        raise ValueError("Original T3 scores do not belong to this historical development cutoff")
    return run, results


def status(layout, cutoff):
    _old_reference(layout, cutoff)
    return {"design": DESIGN, "target": "T3", "cutoff": cutoff, "frozen_oof": FROZEN_RUN,
            "daily": t3_expanded_input.inventory(layout.data, cutoff),
            "market": t3_residual_momentum.inventory(layout.data, cutoff),
            "votes": t3_vote_change.inventory(layout.data, cutoff),
            "account": data.preflight(layout.data, cutoff=cutoff)}


def _old_scores(run, result_store):
    readers = [methods.iter_method_folds(run, n, result_store=result_store)
               for n in (*methods.DEFAULT_PAIR, methods.T3_CHALLENGER)]
    out = {}
    for matched in zip(*readers, strict=True):
        if len({fold["receipt"]["validation_start"] for fold in matched}) != 1:
            raise ValueError("Original T3 fold start mismatch")
        for a, b, mlp in zip(*(fold["predictions"] for fold in matched), strict=True):
            if not a["sample_id"] == b["sample_id"] == mlp["sample_id"]:
                raise ValueError("Original T3 prediction identity mismatch")
            p = [r["prediction"] for r in (a, b, mlp)]
            if None not in p:
                out[a["sample_id"]] = (sum(p) / 3, a["y"], a.get("simple_baseline"))
    return out


def _strength(row, prices):
    if row["baseline"] is not None:
        return row["baseline"]
    if row["benchmark"] is None:
        return None
    day, clock = row["decision_at"][:10], row["decision_at"]
    i = prices.index[day]
    if i < 20:
        return None
    lag = prices.days[i - 20]
    try:
        returns = []
        for asset in (row["asset"], row["benchmark"]):
            first, last = (data._asof(prices, asset, d, clock) for d in (lag, day))
            if first["tri_segment"] != last["tri_segment"]:
                return None
            returns.append(data.total_return(first["tri_close"], last["tri_close"]))
        return returns[0] - returns[1]
    except LookupError:
        return None


def _rows(loaded, market, votes, old):
    prices = loaded[-1]
    iterator = data._iter_loaded(loaded, 32, member_items=t3_challenger._member_items(loaded))
    coverage, residual_reasons = Counter(), Counter()
    rows, digest = [], hashlib.sha256()
    for _, section in groupby(t3_residual_momentum.iter_context(iterator, prices, market, cutoff=loaded[1]),
                              key=lambda pair: pair[0]["decision_at"]):
        daily = []
        for raw, residual in section:
            if not raw["trade_eligible"]:
                continue
            day, asset = raw["decision_at"][:10], raw["asset"]
            quarter, effective, delta = votes.details(day, asset)
            a, b = _strength(raw, prices), (residual["features"] or (None,))[0]
            source = old.get(raw["sample_id"])
            if source is not None and (source[1] != raw["y"] or source[2] != a):
                raise ValueError("Frozen T3 scores have a different historical target or strength")
            vec = None
            if None not in (a, b, delta) and not raw["missing_reason"]:
                vec = (a, b, delta, raw["features"][5], raw["features"][6])
            row = {k: raw[k] for k in ("sample_id", "asset", "decision_at", "available_at", "end_at",
                                       "label_available_at", "y", "own_return", "benchmark_return")}
            row.update(day=day, industry=raw["benchmark"], A=a, B=b, votes=delta,
                       quarter=quarter, effective=effective, features=vec,
                       features_available_at=raw["decision_at"] if vec is not None else None,
                       frozen_three=source[0] if source is not None else None)
            coverage["trade_candidates"] += 1
            coverage["industry_assigned"] += int(row["industry"] is not None)
            coverage["A"] += int(a is not None)
            coverage["B"] += int(b is not None)
            coverage["votes"] += int(delta is not None)
            coverage["model_features"] += int(vec is not None)
            coverage["label_and_model_features"] += int(vec is not None and row["y"] is not None)
            if residual["missing_reason"]:
                residual_reasons[residual["missing_reason"].partition(":")[0]] += 1
            daily.append(row)
        for row in sorted(evaluate.daily_scores(daily), key=lambda r: (r["industry"] or "", r["asset"])):
            digest.update(storage.encode(row) + b"\n")
            rows.append(row)
    return rows, digest.hexdigest(), dict(coverage), dict(residual_reasons)


def _fit_units(rows, dates, cutoff, config, folder):
    import joblib
    import numpy as np

    minimum, width = config["first_train_dates"], config["fold_dates"]
    grouped = {day: list(records) for day, records in groupby((r for r in rows if r["features"] is not None),
                                                             key=lambda r: r["day"])}
    start_rows = {r["day"]: r["decision_at"] for r in rows}
    scheduled = [d for d in dates if d in start_rows]
    eligible = [r for r in rows if r["features"] is not None and r["y"] is not None]
    history, new_units = {}, 0
    windows = [scheduled[i:i + width] for i in range(minimum, len(scheduled), width)]
    jobs = [(f"fold-{n:04}", start_rows[window[0]], window) for n, window in enumerate(windows, 1)]
    jobs.append(("final", cutoff, []))
    for name, start, window in jobs:
        output = folder / name
        validation = [r for day in window for r in grouped.get(day, ())]
        def build(stage):
            fitted, fitting = t3_pairwise.fit_fold(eligible, start, min_train_dates=minimum)
            model_file = stage / "models.joblib"
            values = {}
            if fitted:
                joblib.dump(fitted, model_file, compress=3)
                if validation:
                    x = np.asarray([r["features"] for r in validation], dtype=float)
                    values = {m: model.predict(x).tolist() for m, model in fitted.items()}
            predictions = stage / "predictions.jsonl"
            storage.write_lines(predictions, (
                {"sample_id": row["sample_id"], **{name: scores[i] for name, scores in values.items()}}
                for i, row in enumerate(validation)
            ))
            storage.write(stage / "receipt.json", {
                "validation_start": start, "history": fitting, "rows": len(validation),
                "predictions_sha256": storage.file_hash(predictions),
                "models_sha256": storage.file_hash(model_file) if model_file.exists() else None,
            })
        missing = not output.exists()
        if missing:
            storage.publish(output, build)
        receipt = storage.read(output / "receipt.json")
        if receipt["rows"] != len(validation) or receipt["validation_start"] != start:
            raise ValueError("Saved ranking fold differs from current bound plan")
        claims = receipt["models_sha256"]
        if claims:
            model_file = output / "models.joblib"
            if storage.file_hash(model_file) != claims:
                raise ValueError("Saved ranking model checksum mismatch")
            if name == "final":
                models = joblib.load(model_file)
                if set(models) != set(t3_pairwise.METHODS) or not all(
                        np.isfinite(model.predict(np.zeros((1, len(t3_pairwise.FEATURES))))).all()
                        for model in models.values()):
                    raise ValueError("Reloaded ranking estimators failed inference")
            new_units += int(missing)
        history[name] = receipt["history"]
        path = output / "predictions.jsonl"
        if storage.file_hash(path) != receipt["predictions_sha256"]:
            raise ValueError("Saved ranking prediction checksum mismatch")
        for row, forecasts in zip(validation, storage.read_lines(path), strict=True):
            if forecasts.pop("sample_id") != row["sample_id"]:
                raise ValueError("Saved ranking scores use different validation observations")
            row.update(forecasts)
    return history, new_units


def _report(path, result):
    if not path.exists():
        storage.atomic_write(path, result)
    if storage.encode(storage.read(path)) != storage.encode(result):
        raise ValueError("Existing ranking report disagrees with registered deterministic evidence")


def train(layout, config, meter):
    cutoff = config["development_end_exclusive"]
    planned = status(layout, cutoff)
    spec = {
        "protocol": {
            "target": "T3", "design": DESIGN, "feature_columns": t3_pairwise.FEATURES,
            "methods": t3_pairwise.PARAMS, "minimum_and_fold_days": [config["first_train_dates"], config["fold_dates"]],
            "scores": BASE, "price_and_vote_weights": [0.5, 0.5],
            "ties": "midrank_percentiles_then_permanent_id",
            "bootstrap": {"lengths": [5, 20, 40], "replicates": 999, "family_coverage": 0.95},
            "source_code": {m.__name__: storage.file_hash(m.__file__) for m in
                            (t3_pairwise, t3_expanded_input, t3_vote_change, t3_residual_momentum, data, evaluate)},
            "runner": storage.file_hash(__file__),
        },
        "data": planned,
    }
    with study.track(layout.scope("training", "development"), "fit", spec) as trial:
        _progress("loading_frozen_development_inputs", decision=trial.key[:12])
        loaded, daily = t3_expanded_input.load(layout.data, cutoff, expected_inventory=planned["daily"],
                                              include_unclassified=True)
        market, market_receipt = t3_residual_momentum.load_market(layout.data, cutoff, expected_inventory=planned["market"])
        votes, votes_receipt = t3_vote_change.load(layout.data, cutoff, expected_inventory=planned["votes"])
        original = _old_scores(*_old_reference(layout, cutoff))
        m, _, sessions, _, _ = loaded
        dates = [d for d in sorted(sessions) if m["first_decision"] <= d <= m["last_decision"]]
        rows, dataset, coverage, missing = _rows(loaded, market, votes, original)
        del loaded, market, votes, original
        identity = storage.digest([trial.key, dataset])
        folder = layout.path("training", "development", "t3", "ranking", identity)
        analysis = layout.path("analysis", "development", "t3", "ranking", identity)
        source = {"daily": daily["delivery_id"], "market": market_receipt, "votes": votes_receipt,
                  "frozen_oof": FROZEN_RUN, "input_checksum": dataset}
        statistics = {
            "A_full": evaluate.score(rows, ("A",), dates),
            "B_full": evaluate.score(rows, ("B",), dates),
            "A_B_paired": evaluate.score(rows, ("A", "B"), dates),
            "A_C_paired": evaluate.score(rows, ("A", "C"), dates, by_quarter=True),
            "B_D_paired": evaluate.score(rows, ("B", "D"), dates, by_quarter=True),
            "A_B_C_D": evaluate.score(rows, BASE, dates, by_quarter=True),
            "votes_only": evaluate.score(rows, ("votes",), dates),
            "frozen_rank_fusion": evaluate.score(rows, ("A", "frozen_three", "equal_rank_blend"), dates),
        }
        _report(analysis / "signals.json", {"source": source, "coverage": coverage,
                                           "residual_missing": missing, "scoring": statistics})
        _progress("signal_comparisons_complete", coverage=coverage)
        folder.mkdir(exist_ok=True, parents=True)
        fits, new_units = _fit_units(rows, dates, cutoff, config, folder)
        ranking = evaluate.score(rows, COMPARISON, dates, by_quarter=True)
        final = fits["final"]
        complete = final["status"] == "fitted"
        out = {
            "status": "complete" if complete else "insufficient_mature_training",
            "classification": "exploratory_development_exposed", "design": DESIGN,
            "cutoff": cutoff, "coverage": coverage, "source": source, "fits": fits,
            "ranking": ranking, "signal_report": str(analysis / "signals.json"),
            "shadow_gross_five_day_marks": {name: evaluate.shadow_holdings(rows, dates, name)
                                           for name in ("B", "C", "D", "pairwise_logistic", "same_feature_ridge",
                                                        "frozen_three", "equal_rank_blend")
                                           if any(row.get(name) is not None for row in rows)},
            "account": planned["account"], "calibration": "not_promoted_to_expected_return",
        }
        report = analysis / "report.json"
        _report(report, out)
        trial.result = {"report": str(report), "source": dataset, "status": out["status"],
                        "new_units": new_units, "resources": meter.snapshot()}
    return {"status": out["status"], "report": str(report), "signals": str(analysis / "signals.json"),
            "model_store": str(folder), "coverage": coverage, "new_fit_units": new_units,
            "final": final, "resources": meter.snapshot()}
