"""Compare 52-week-high peer ranks on the frozen T3 development replay."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import joblib
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from . import data, methods, storage, study, t3_expanded_input, t3_rff
from .layout import Layout, safe_child
from .resources import JobMeter
from .t3_dual_label_evaluation import Candidate
from .t3_rff_evaluation import ROUND_TRIP_BPS
from .t3_high_fit import PairedFit, profile
from .t3_high_evaluation import evaluate_day, summarize

FOLDER = "peer-52-week-high"
FEATURES = (*data.FEATURES, "return_252", "peer_high_close_252_rank")
ALIGN = ("asset", "benchmark", "decision_at", "available_at", "end_at", "label_available_at")
CLOCKS = ALIGN[2:5]


def _long_features(bars, lookback):
    """Trailing total return and close/high, each expressed in its own economic units."""
    length = len(bars)
    values = np.full((length, 2), np.nan)
    if length <= lookback:
        return values
    close, split, basis, tri, segment = bars[:, [1, 4, 5, 7, 8]].T
    # The panel splits on unresolved actions and basis changes. Multiplying only
    # by splits effective by each close preserves as-traded price comparability.
    actual_splits = np.where((basis == 2) & np.isfinite(split), split, 1.0)
    split_neutral_log_price = np.log(close) + np.cumsum(np.log(actual_splits))
    high = np.lib.stride_tricks.sliding_window_view(split_neutral_log_price, lookback)[1:].max(axis=1)
    continuous = np.isfinite(segment[lookback:]) & (segment[lookback:] == segment[:-lookback])
    indices = np.flatnonzero(continuous) + lookback
    values[indices, 0] = tri[indices] / tri[indices - lookback] - 1
    values[indices, 1] = np.exp(split_neutral_log_price[indices] - high[indices - lookback])
    return values


def _ranks(values):
    if len(values) == 1:
        return np.array([0.5])
    return (rankdata(values, method="average") - 1) / (len(values) - 1)


def _without_long_reason(panel, asset, day, lookback):
    i = panel.index[day]
    if i < lookback:
        return "calendar_warmup"
    bars = panel.assets.get(asset)
    if bars is None or not np.isfinite(bars[i - lookback : i + 1, 1]).all():
        return "missing_close_in_window"
    return "unreconciled_price_or_return_segment"


def _samples(loaded, spec):
    manifest, _, _, members, prices = loaded
    if manifest["version"] != spec["expanded_delivery"]:
        raise ValueError("Historical input differs from the registered expanded freeze")
    top, lookback = spec["top_rank"], spec["lookback_intervals"]
    old_pool = {asset: periods for asset, periods in members.items()
                if any(1 <= member["rank"] <= top for member in periods)}
    price_panels = (prices.extension, prices.legacy)
    signals = tuple({asset: _long_features(panel.assets[asset], lookback)
                     for asset in old_pool if asset in panel.assets} for panel in price_panels)
    candidate = Counter()
    short_assets, long_assets, exclusions = set(), set(), set()
    reason, coverage_by_day, coverage_by_year = Counter(), defaultdict(Counter), defaultdict(Counter)
    peer_inputs, rows, mature = defaultdict(list), {}, []
    cutoff = methods._utc(spec["cutoff_exclusive"], cutoff=True)
    for row in data._iter_loaded(loaded, 32, member_items=lambda _: old_pool.items()):
        if not 1 <= row["rank"] <= top:
            continue
        day, asset, sector = row["decision_at"][:10], row["asset"], row["benchmark"]
        candidate["candidate_rows"] += 1
        daily = coverage_by_day[day]
        yearly = coverage_by_year[day[:4]]
        daily["candidate"] += 1
        yearly["candidate"] += 1
        period = int(day >= t3_expanded_input.OLDER_THAN)
        panel = price_panels[period]
        long_values = signals[period].get(asset)
        long = long_values[panel.index[day]] if long_values is not None else (np.nan, np.nan)
        have_long = bool(np.isfinite(long).all())
        if not row["missing_reason"]:
            daily["legacy_feature_rows"] += 1
            yearly["legacy_feature_rows"] += 1
            short_assets.add(asset)
            if not have_long:
                exclusions.add(asset)
                reason[_without_long_reason(panel, asset, day, lookback)] += 1
        if sector is None:
            continue
        key = row["sample_id"]
        meta = {field: row[field] for field in (*ALIGN, "rank", "own_return", "y", "missing_reason", "label_missing_reason")}
        for clock in CLOCKS:
            meta[clock] = methods._utc(meta[clock]).isoformat()
        meta["label_available_at"] = methods._utc(row["label_available_at"]).isoformat() if row["y"] is not None else None
        if key in rows:
            raise ValueError("Repeated stock and decision key")
        missing = row["missing_reason"] or (None if have_long else _without_long_reason(panel, asset, day, lookback))
        rows[key] = (meta, None, missing)
        if have_long:
            peer_inputs[day, sector].append((key, float(long[0]), float(long[1]), row["features"],
                                             row["features_available_at"]))
    for (day, _), peers in peer_inputs.items():
        if len(peers) == 1:
            candidate["singleton_peer_groups"] += 1
        for (key, momentum, _, raw, available), high_rank in zip(
                peers, _ranks([item[2] for item in peers]), strict=True):
            row, _, missing = rows[key]
            if missing:
                continue
            if methods._utc(available) > methods._utc(row["decision_at"]):
                raise ValueError("Short-window feature became visible after decision")
            features = (*raw, momentum, float(high_rank))
            rows[key] = row, features, None
            long_assets.add(row["asset"])
            coverage_by_day[day]["long_feature_rows"] += 1
            coverage_by_year[day[:4]]["long_feature_rows"] += 1
            if row["y"] is None:
                candidate["long_scoreable_without_mature_label"] += 1
                continue
            maturity = methods._utc(row["label_available_at"])
            if not methods._utc(row["end_at"]) <= maturity < cutoff:
                raise ValueError("Five-session training label crosses development boundary")
            mature.append((maturity, key, day, features, row["y"]))
    mature.sort()
    if not mature:
        raise ValueError("No eligible mature common long-window samples")
    before = sum(c["legacy_feature_rows"] for c in coverage_by_day.values())
    after = sum(c["long_feature_rows"] for c in coverage_by_day.values())
    common = [c["long_feature_rows"] for c in coverage_by_day.values()]
    coverage = {
        **candidate, "candidate_dates": len(coverage_by_day),
        "first_candidate_date": min(coverage_by_day), "last_candidate_date": max(coverage_by_day),
        "legacy_feature_rows": before, "long_feature_rows": after, "long_excluded_rows": before - after,
        "long_excluded_fraction_of_legacy": (before - after) / before,
        "legacy_feature_unique_stocks": len(short_assets), "long_feature_unique_stocks": len(long_assets),
        "unique_stocks_excluded_at_least_once": len(exclusions),
        "unique_stocks_excluded_entirely": len(short_assets - long_assets),
        "long_exclusions_by_reason": dict(reason),
        "retained_names_per_candidate_day_mean": mean(common),
        "retained_names_per_candidate_day_p10_p50_p90": np.quantile(common, [.1, .5, .9]).tolist(),
        "eligible_train_rows": len(mature), "eligible_train_dates": len({item[2] for item in mature}),
        "first_eligible_day": min(item[2] for item in mature), "last_eligible_day": max(item[2] for item in mature),
        "by_year": dict(coverage_by_year),
        "earlier_extension_train_rows": sum(item[2] < t3_expanded_input.OLDER_THAN for item in mature),
        "mature_rows_by_year": dict(Counter(item[2][:4] for item in mature)),
    }
    return rows, mature, coverage, coverage_by_day


def _fitted_rows(baseline, results, rows):
    for fold in methods.iter_evaluation_folds(baseline, result_store=results):
        entries = []
        for old, b in zip(fold["predictions"]["equal"], fold["predictions"]["B"], strict=True):
            key = old["sample_id"]
            if key not in rows:
                continue
            row, feature, missing = rows[key]
            if b["sample_id"] != key or any(row[k] != old[k] for k in ALIGN) or row["y"] != old["y"]:
                raise ValueError("Reconstructed sample time or label differs from original fold")
            entries.append((key, row, feature, missing, old["prediction"], b["prediction"]))
        yield fold["weight"], entries


def _save_fit(model, path):
    joblib.dump(model, path)
    return storage.file_hash(path)


def _run(layout, spec, paths, stage, meter):
    tr, res, analysis = paths
    cutoff = spec["cutoff_exclusive"]
    delivery, actual_cutoff, baseline, original_results, plan, _ = t3_rff._sources(layout, spec["baseline"], cutoff)
    if (delivery, actual_cutoff, plan["dataset"], spec["baseline_weight"], spec["replay"]["round_trip_bps"]) != (
            spec["delivery"], cutoff, spec["baseline_dataset"], [.5, .5], ROUND_TRIP_BPS):
        raise ValueError("Frozen comparison identity, cutoff, weight or execution cost differs")
    inventory = t3_expanded_input.inventory(layout.data, cutoff)
    loaded, source_receipt = t3_expanded_input.load(
        layout.data, cutoff, expected_inventory=inventory, include_unclassified=True)
    if source_receipt["base_delivery_id"] != delivery:
        raise ValueError("Expanded delivery does not bind the original source")
    rows, mature, coverage, days = _samples(loaded, spec)
    storage.atomic_write(safe_child(tr, "input_receipt.json"), source_receipt)
    development_calendar = [d for d in loaded[2] if loaded[0]["first_decision"] <= d <= loaded[0]["last_decision"]]
    del loaded
    rows = {key: value for key, value in rows.items()
            if value[0]["decision_at"][:10] >= t3_expanded_input.OLDER_THAN}
    storage.atomic_write(safe_child(res, "coverage.json"), coverage)
    storage.write_lines(safe_child(res, "daily_coverage.jsonl"),
                        ({"date": day, **counts} for day, counts in sorted(days.items())))
    print(storage.encode({"stage": "coverage_before_fitting", **coverage}).decode(), flush=True)

    matrix = np.array([item[3] for item in mature])
    labels = np.array([item[4] for item in mature])
    maturities = [item[0] for item in mature]
    first_by_date = {}
    for position, (_, _, day, _, _) in enumerate(mature):
        first_by_date.setdefault(day, position)
    first_date_indices = sorted(first_by_date.values())
    engine = PairedFit(spec["training"]["shared_elastic_net"], stage)
    evaluated, prediction_daily, receipts, matched = {}, {}, [], set()
    for fold, entries in _fitted_rows(baseline, original_results, rows):
        number, origin = fold["fold"], methods._utc(fold["start"])
        stop = bisect_left(maturities, origin)
        train_dates = bisect_left(first_date_indices, stop)
        valid = [item for item in entries if item[2] is not None]
        scores, model = {}, None
        if train_dates >= spec["min_train_dates"] and valid:
            prediction, model = engine.fit_predict(matrix, labels, stop, np.array([item[2] for item in valid]))
            scores.update((entry[0], tuple(map(float, values))) for entry, values in zip(valid, prediction, strict=True))
        groups, errors = defaultdict(lambda: defaultdict(list)), defaultdict(list)
        output, decisions = [], set()
        for key, row, _, missing, old, b in entries:
            if key in matched:
                raise ValueError("Frozen OOF prediction repeated a stock and decision key")
            matched.add(key)
            d = row["decision_at"][:10]
            decisions.add(d)
            a0, a1 = scores.get(key, (None, None))
            blends = (.5 * (a0 + b), .5 * (a1 + b)) if a0 is not None and b is not None else (None, None)
            if old is not None:
                groups[d][row["benchmark"]].append(
                    Candidate(row["asset"], row["rank"], row["benchmark"], old, *blends, row["own_return"], row["y"]))
            if a0 is not None and row["y"] is not None:
                errors[d].append((abs(a0 - row["y"]), abs(a1 - row["y"])))
            output.append({
                "sample_id": key, **{field: row[field] for field in ALIGN}, "fold": number, "rank": row["rank"],
                "unit": "return", "a_long_return": a0, "a_high_rank": a1, "b_frozen": b, "original_fusion": old,
                "long_return_fusion": blends[0], "high_rank_fusion": blends[1],
                "missing_reason": None if a0 is not None else missing or "fold_warmup",
                "label_missing_reason": row["label_missing_reason"],
            })
        for d in decisions:
            if d in evaluated:
                raise ValueError("Decision date appeared in two outer folds")
            evaluated[d] = evaluate_day(groups[d])
            if d in errors:
                prediction_daily[d] = (len(errors[d]), np.mean(errors[d], axis=0))
        stem = f"fold-{number:05d}"
        prediction_path = safe_child(res, stem + ".jsonl")
        storage.write_lines(prediction_path, output)
        model_hash = _save_fit(model, safe_child(tr, stem + ".joblib")) if model is not None else None
        receipts.append({"fold": number, "origin": origin.isoformat(), "fit_rows": stop, "fit_dates": train_dates,
                         "prediction_rows": len(scores), "prediction_sha256": storage.file_hash(prediction_path),
                         "model_sha256": model_hash})
    if matched != set(rows):
        raise ValueError("Reconstructed Top150 industry rows and frozen OOF identities differ")
    if not prediction_daily:
        raise ValueError("No paired out-of-fold prediction labels")

    terminal_scores, terminal_model = engine.fit_predict(matrix, labels, len(labels), matrix[-64:])
    model_file = safe_child(tr, "final.joblib")
    final_sha = _save_fit(terminal_model, model_file)
    loaded = joblib.load(model_file)
    if not np.allclose(terminal_scores, loaded.predict(matrix[-64:]), rtol=0.0, atol=1e-9):
        raise ValueError("Reloaded final model changed prediction scores")
    fit_receipt = {"features": FEATURES, "final_train_rows": len(labels), "final_train_dates": len(first_by_date),
                   "final_last_label_maturity": maturities[-1].isoformat(), "final_sha256": final_sha, "folds": receipts}
    storage.atomic_write(safe_child(tr, "fit_receipt.json"), fit_receipt)
    storage.write_lines(safe_child(res, "daily_proxy.jsonl"),
                        ({"date": day, **outcome} for day, outcome in sorted(evaluated.items())))
    prediction_days = sorted(prediction_daily)
    error_by_date = [errors for _, errors in prediction_daily.values()]
    score = {
        "coverage": coverage, "fitted_folds": sum(r["model_sha256"] is not None for r in receipts),
        "paired_oof_rows": sum(count for count, _ in prediction_daily.values()),
        "paired_oof_days": len(prediction_days), "paired_oof_span": [prediction_days[0], prediction_days[-1]],
        "paired_a_date_equal_mae_bps": (np.mean(error_by_date, axis=0) * 1e4).tolist(),
        "historical_proxy": summarize(evaluated, bootstrap_reps=spec["replay"]["bootstrap_replicates"],
                                      minimum_useful_bps=spec["replay"]["proxy_delta_bps"],
                                      decision_calendar=[d for d in sorted(development_calendar) if min(evaluated) <= d <= max(evaluated)]),
        "adoption": "insufficient_continuous_account_evidence",
        "resources": meter.snapshot(),
    }
    storage.atomic_write(safe_child(analysis, "summary.json"), score)
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design_id", type=t3_rff._identity)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    layout = Layout.from_config(source, storage.read(source / "config" / "project.json"))
    roots = tuple(layout.path(role, "development", "t3", FOLDER, args.design_id)
                  for role in ("training", "results", "analysis"))
    tr, _, _ = roots
    spec = storage.read(safe_child(tr, "design.json"))
    if storage.digest(spec) != args.design_id or spec["study"] != FOLDER + "-v1":
        raise ValueError("Unknown T3 52-week design")
    implementation = {
        name: storage.file_hash(Path(__file__).with_name(name))
        for name in ("t3_high.py", "t3_high_fit.py", "t3_high_evaluation.py", "t3_history.py",
                     "t3_expanded_input.py", "data.py", "methods.py", "t3_rff.py",
                     "t3_rff_evaluation.py", "t3_dual_label_evaluation.py")
    }
    profile_path = safe_child(tr, "performance.json")
    timing = storage.read(profile_path) if profile_path.exists() else {}
    meter = JobMeter()
    with threadpool_limits(limits=1):
        if args.profile_only:
            if timing.get("implementation") != implementation:
                timing = {"implementation": implementation, **profile(spec, meter)}
                storage.atomic_write(profile_path, timing)
            print(storage.encode(timing).decode())
            return
        if timing.get("implementation") != implementation:
            raise ValueError("Run the five-round performance preflight for this implementation first")
        stage = timing["selected_stage"]
        run_id = storage.digest({"design": args.design_id, "implementation": implementation, "stage": stage})
        paths = tuple(safe_child(root, run_id) for root in roots)
        summary_path = safe_child(paths[-1], "summary.json")
        if not summary_path.is_file():
            for path in paths:
                path.mkdir(parents=True, exist_ok=True)
            attempt = {"protocol": spec, "design_id": args.design_id, "run_id": run_id,
                       "implementation": implementation, "optimization_stage": stage}
            with study.track(layout.scope("training", "development"), "fit", attempt) as trial:
                _run(layout, spec, paths, stage, meter)
                trial.result = {"run_id": run_id, "analysis": str(summary_path), "design_id": args.design_id}
        print(storage.encode({"run_id": run_id, "summary": str(summary_path)}).decode())


if __name__ == "__main__":
    main()
