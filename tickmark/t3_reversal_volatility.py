"""Development-only nested Elastic Net comparison for the T3 reversal interaction."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from copy import deepcopy
from math import isfinite
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import joblib
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import data, methods, storage, study, t3_history, t3_rff
from .layout import Layout, safe_child
from .resources import JobMeter
from .t3_dual_label_evaluation import Candidate, _gross, _select, _comparison
from .t3_rff_evaluation import _block_confidence, REPLICATES, ROUND_TRIP_BPS

FOLDER = "reversal-volatility-interaction"
ARMS = ("interaction_minus_additive", "interaction_minus_original", "additive_minus_original")
R = data.FEATURES.index("relative_5")
FEATURES = (*data.FEATURES[:R], "reversal_5", *data.FEATURES[R + 1:], "lagged_volatility_20")
ALIGN = ("asset", "benchmark", "decision_at", "available_at", "end_at", "label_available_at")


def _product(matrix, center):
    return (matrix[:, R] - center[R]) * (matrix[:, -1] - center[-1])


class PairedFit:
    def __init__(self, params, stage):
        self.params, self.stage = params, stage
        self.prefix = 0
        self.scaler = StandardScaler()

    def fit_predict(self, matrix, labels, stop, prediction):
        train = matrix[:stop]
        if self.stage == 0:
            train = np.asarray([tuple(row) for row in train])
        y = labels[:stop]
        if self.stage < 5 or stop < self.prefix:
            self.scaler.fit(train)
        elif stop > self.prefix:
            self.scaler.partial_fit(train[self.prefix:stop])
        self.prefix = stop
        scale = self.scaler
        term = _product(train, scale.mean_).reshape(-1, 1)
        score_term = _product(prediction, scale.mean_).reshape(-1, 1)
        design = scale.transform(train)
        if self.stage < 2:
            joined = np.column_stack((train, term))
            other_scale = StandardScaler().fit(joined)
            interaction = other_scale.transform(joined)
        else:
            other_scale = StandardScaler().fit(term)
            interaction = np.column_stack((design, other_scale.transform(term)))
        if self.stage >= 3:
            design, interaction = map(np.asfortranarray, (design, interaction))
        a0 = ElasticNet(**self.params).fit(design, y)
        a1 = ElasticNet(**self.params).fit(interaction, y)
        if max(a0.n_iter_, a1.n_iter_) >= self.params["max_iter"]:
            raise ValueError("Elastic Net reached its iteration limit")
        shared = scale.transform(prediction)
        if self.stage < 2:
            extra = other_scale.transform(np.column_stack((prediction, score_term)))
        else:
            score_extra = other_scale.transform(score_term)
            if self.stage >= 4:
                weights = np.column_stack((a0.coef_, a1.coef_[:-1]))
                scores = shared @ weights + [a0.intercept_, a1.intercept_]
                scores[:, 1] += score_extra[:, 0] * a1.coef_[-1]
                return scores, (deepcopy(scale), other_scale, a0, a1)
            extra = np.column_stack((shared, score_extra))
        scores = np.column_stack((a0.predict(shared), a1.predict(extra)))
        return scores, (deepcopy(scale), other_scale, a0, a1)


def _profile(spec, meter):
    rng = np.random.default_rng(15539)
    rows = 25_000
    matrix = rng.normal(size=(rows, len(FEATURES)))
    labels = .008 * matrix[:, R] + .004 * _product(matrix, np.zeros(len(FEATURES)))
    labels += .025 * rng.normal(size=rows)
    expected = None
    results = []
    stages = ["independent preprocessing", *spec["performance_rounds"]]
    for stage, name in enumerate(stages):
        timings = []
        for _ in range(3):
            start = perf_counter()
            engine = PairedFit(spec["training"]["shared_elastic_net"], stage)
            result = np.concatenate([engine.fit_predict(matrix, labels, stop, matrix[stop:stop + 750])[0]
                                     for stop in (6_000, 12_000, 18_000, 24_000)])
            timings.append(perf_counter() - start)
        if expected is None:
            expected = result
        max_error = float(np.max(np.abs(result - expected)))
        if max_error > 1e-9:
            raise ValueError(f"Performance round {stage} changed predictions: {max_error}")
        resources = meter.snapshot()
        results.append({"stage": stage, "change": name, "median_s": median(timings),
                        "max_prediction_error": max_error,
                        "cumulative_process_peak_bytes": resources.get("process_peak_working_set_bytes")})
    fastest = min(results, key=lambda stage: stage["median_s"])["stage"]
    return {"input": "synthetic 25,000 rows, 4 expanding folds, 3 timings per stage",
            "selected_stage": fastest, "rounds": results}


def _lagged_volatility(panel, asset, day):
    i = panel.index[day]
    if i < 25 or asset not in panel.assets:
        return None
    path = panel.assets[asset][i - 25:i - 4, 7:9]
    values, segments = path.T
    if not np.isfinite(values).all() or not np.all(segments == segments[0]):
        return None
    return float(np.std(values[1:] / values[:-1] - 1.0))


def _early_path(panel, row, day):
    i = panel.index[day]
    try:
        paths = []
        for asset in (row["asset"], row["benchmark"]):
            first, second = [data._initial(panel, asset, panel.days[i + offset]) for offset in (1, 2)]
            if first["tri_segment"] != second["tri_segment"]:
                return None
            paths.append([data.total_return(first["tri_open"], p["tri_close"]) for p in (first, second)])
        return paths[0][0] - paths[1][0], paths[0][1] - paths[1][1], row["y"]
    except LookupError:
        return None


def _samples(layout, cutoff, delivery):
    loaded = t3_history.load(layout.data, cutoff, include_unclassified=True)
    if loaded[0]["version"] != delivery:
        raise ValueError("Historical delivery changed")
    panel = loaded[-1]
    rows, mature = {}, []
    dates = set()
    coverage = Counter()
    members = {a: records for a, records in loaded[3].items()
               if any(1 <= record["rank"] <= 150 for record in records)}
    for row in data._iter_loaded(loaded, 32, member_items=lambda _: members.items()):
        if not 1 <= row["rank"] <= 150:
            continue
        day = row["decision_at"][:10]
        dates.add(day)
        coverage["candidate_rows"] += 1
        key = row["sample_id"]
        vol = _lagged_volatility(panel, row["asset"], day) if not row["missing_reason"] else None
        raw = row["features"]
        feature = None
        if vol is not None:
            feature = (*raw[:R], -raw[R], *raw[R + 1:], vol)
        else:
            coverage[row["missing_reason"] or "lagged_volatility_unavailable"] += 1
        early = None
        if feature is not None and row["y"] is not None:
            maturity = methods._utc(row["label_available_at"])
            if not methods._utc(row["end_at"]) <= maturity < methods._utc(cutoff, cutoff=True):
                raise ValueError("Target maturity crosses development boundary")
            if methods._utc(row["features_available_at"]) > methods._utc(row["decision_at"]):
                raise ValueError("Feature availability after decision")
            mature.append((maturity, key, day, feature, row["y"]))
            early = _early_path(panel, row, day)
        elif feature is not None:
            coverage["scoreable_without_mature_label"] += 1
        if key in rows:
            raise ValueError("Duplicate T3 sample key")
        metadata = {field: row[field] for field in (*ALIGN, "rank", "own_return", "y", "missing_reason")}
        for clock in ("decision_at", "available_at", "end_at"):
            metadata[clock] = methods._utc(metadata[clock]).isoformat()
        metadata["label_available_at"] = (methods._utc(row["label_available_at"]).isoformat()
                                          if row["y"] is not None else None)
        rows[key] = (metadata, feature, early)
    mature.sort()
    if not mature:
        raise ValueError("No eligible mature Top150 samples")
    return rows, mature, {
        **coverage, "eligible_train_rows": len(mature),
        "eligible_train_dates": len({item[2] for item in mature}),
        "first_eligible_day": min(item[2] for item in mature),
        "last_eligible_day": max(item[2] for item in mature),
        "candidate_dates": len(dates), "first_candidate_day": min(dates), "last_candidate_day": max(dates),
    }


def _support(candidate):
    return candidate is not None and isfinite(candidate)


def _proxy(groups):
    replaced, gross = [0, 0], [0.0, 0.0]
    joint = 0
    complete = True
    for group in groups.values():
        incumbent = _select(group, [row.baseline for row in group])
        supported = all(_support(row.ordinary) and _support(row.risk) for row in group)
        joint += int(supported)
        for idx, field in enumerate(("ordinary", "risk")):
            pick = _select(group, [getattr(row, field) for row in group]) if supported else incumbent
            difference = _gross(pick, incumbent)
            replaced[idx] += pick.asset != incumbent.asset
            complete &= difference is not None
            gross[idx] += difference if difference is not None else 0
    slots = len(groups)
    paired = bool(slots and joint and complete)
    pair_gross = [(gross[1] - gross[0]), gross[1], gross[0]]
    pair_cost = [(replaced[1] - replaced[0]), replaced[1], replaced[0]]
    return {"slots": slots, "joint_slots": joint, "paired": paired, "replacements": replaced,
            "contrasts": {key: _comparison(g / slots if paired else None, cost, abs(cost), slots)
                          ["net_bps"] for key, g, cost in zip(ARMS, pair_gross, pair_cost, strict=True)}}


def _timing(groups):
    pairs = []
    for group in groups.values():
        losers = sorted((f[R], key, f[-1], p) for key, f, p in group if f[R] > 0)
        for left, right in zip(losers[::2], losers[1::2]):
            if left[2] == right[2]:
                continue
            low, high = sorted((left, right), key=lambda item: item[2])
            pairs.append((low[3], high[3]))
    return (len(pairs), np.asarray(pairs).mean(axis=0).tolist()) if pairs else (0, None)


def _run(layout, spec, roots, stage, meter):
    tr, res, analysis = roots
    cutoff = spec["cutoff_exclusive"]
    delivery, _, baseline, base_results, plan, _ = t3_rff._sources(layout, spec["baseline"], cutoff)
    if (delivery, plan["dataset"], spec["baseline_weight"]) != (spec["delivery"], spec["baseline_dataset"], [.5, .5]):
        raise ValueError("Baseline identity or fusion weights differ")
    rows, mature, coverage = _samples(layout, cutoff, delivery)
    matrix = np.asarray([item[3] for item in mature])
    labels = np.asarray([item[4] for item in mature])
    maturities = [item[0] for item in mature]
    first_by_date = {}
    for index, item in enumerate(mature):
        first_by_date.setdefault(item[2], index)
    first_date_indices = sorted(first_by_date.values())
    engine = PairedFit(spec["training"]["shared_elastic_net"], stage)
    evaluations, timing, fold_receipts, daily_mae = {}, {}, [], {}
    scored_keys = set()
    scored_rows = 0

    for fold in methods.iter_evaluation_folds(baseline, result_store=base_results):
        idx = fold["weight"]["fold"]
        stop = bisect_left(maturities, methods._utc(fold["weight"]["start"]))
        trained_dates = bisect_left(first_date_indices, stop)
        entries = []
        for frozen, b in zip(fold["predictions"]["equal"], fold["predictions"]["B"], strict=True):
            key = frozen["sample_id"]
            if key not in rows:
                continue
            row, feature, early = rows[key]
            if b["sample_id"] != key or any(row[k] != frozen[k] for k in ALIGN) or row["y"] != frozen["y"]:
                raise ValueError("Reconstructed T3 rows diverge from frozen OOF")
            entries.append((key, row, feature, early, frozen["prediction"], b["prediction"]))
            scored_keys.add(key)
        eligible = [item for item in entries if item[2] is not None]
        models = None
        prediction = {}
        if trained_dates >= plan["min_train_dates"] and eligible:
            values, models = engine.fit_predict(matrix, labels, stop, np.asarray([item[2] for item in eligible]))
            prediction = {item[0]: tuple(map(float, v)) for item, v in zip(eligible, values, strict=True)}
        groups, early_groups, losses = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list)), defaultdict(list)
        output = []
        for key, row, feature, early, incumbent, b in entries:
            a0, a1 = prediction.get(key, (None, None))
            day = row["decision_at"][:10]
            new0 = .5 * (a0 + b) if a0 is not None and b is not None else None
            new1 = .5 * (a1 + b) if a1 is not None and b is not None else None
            if _support(incumbent):
                groups[day][row["benchmark"]].append(Candidate(row["asset"], row["rank"], row["benchmark"],
                                                              incumbent, new0, new1, row["own_return"], row["y"]))
            if a0 is not None and row["y"] is not None:
                losses[day].append((abs(a0 - row["y"]), abs(a1 - row["y"])))
                scored_rows += 1
                if early is not None:
                    early_groups[day][row["benchmark"]].append((key, feature, early))
            output.append({"sample_id": key, **{k: row[k] for k in ALIGN}, "rank": row["rank"],
                           "fold": idx, "a_additive": a0, "a_interaction": a1,
                           "original_fusion": incumbent, "new_additive_fusion": new0, "new_interaction_fusion": new1,
                           "missing_reason": (None if a0 is not None else row["missing_reason"] or
                                              ("lagged_volatility_unavailable" if feature is None else "fold_warmup"))})
        for day in {item[1]["decision_at"][:10] for item in entries}:
            if day in evaluations:
                raise ValueError("Decision date appeared in multiple outer folds")
            evaluations[day] = _proxy(groups[day])
            if day in losses:
                daily_mae[day] = np.asarray(losses[day]).mean(axis=0)
            if day in early_groups:
                timing[day] = _timing(early_groups[day])
        filename = f"fold-{idx:05d}"
        model_path = safe_child(tr, filename + ".joblib")
        prediction_path = safe_child(res, filename + ".jsonl")
        if models is not None:
            joblib.dump(models, model_path)
        storage.write_lines(prediction_path, output)
        fold_receipts.append({"fold": idx, "fit_origin": fold["weight"]["start"], "train_rows": stop,
                              "train_dates": trained_dates, "scored_rows": len(prediction),
                              "prediction_sha256": storage.file_hash(prediction_path),
                              "model_sha256": storage.file_hash(model_path) if models is not None else None,
                              "interaction_coefficient": float(models[-1].coef_[-1]) if models is not None else None})
    if scored_keys != {key for key, (row, _, _) in rows.items() if row["benchmark"] is not None}:
        raise ValueError("Top150 scoreable-industry identities differ from original fold membership")
    if not daily_mae:
        raise ValueError("No paired out-of-fold errors")
    final_scores, final_models = engine.fit_predict(matrix, labels, len(mature), matrix[-64:])
    final_path = safe_child(tr, "final.joblib")
    joblib.dump(final_models, final_path)
    reload = joblib.load(final_path)
    if not np.array_equal(reload[-1].coef_, final_models[-1].coef_) or not np.isfinite(final_scores).all():
        raise ValueError("Final model reload failed")
    storage.write(safe_child(tr, "fit_receipt.json"), {"features": FEATURES, "coverage": coverage,
                 "folds": fold_receipts, "final_train_rows": len(mature), "final_train_dates": coverage["eligible_train_dates"],
                 "final_train_last_maturity": maturities[-1].isoformat(), "final_sha256": storage.file_hash(final_path)})
    days = sorted(evaluations)
    primary = ARMS[:2]
    path = [[evaluations[d]["contrasts"][a]["high"] for a in primary] for d in days]
    bands = _block_confidence(path, primary, REPLICATES)
    lower = {a: bands.get("20", {}).get(a, {}).get("lower_95pct_one_sided_familywise_bps") for a in primary}
    estimates = {scenario: {a: mean(v) if (v := [evaluations[d]["contrasts"][a][scenario]
                                                for d in days if evaluations[d]["paired"]]) else None
                            for a in ARMS} for scenario in ROUND_TRIP_BPS}
    speed = [value for _, value in timing.values() if value is not None]
    mae = np.asarray(list(daily_mae.values())).mean(axis=0)
    paired_days = [day for day in days if evaluations[day]["paired"]]
    summary = {"coverage": coverage, "folds": len(fold_receipts),
               "fitted_folds": sum(f["model_sha256"] is not None for f in fold_receipts),
               "paired_oof_rows": scored_rows, "paired_oof_dates": len(daily_mae),
               "paired_oof_span": [min(daily_mae), max(daily_mae)],
               "a_date_equal_mae_bps": (mae * 1e4).tolist(),
               "proxy_paired_days": len(paired_days),
               "proxy_paired_span": [paired_days[0], paired_days[-1]] if paired_days else None,
               "proxy_net_bps_per_five_day_decision": estimates,
               "proxy_high_one_sided_95_familywise_lower_bps": lower, "high_cost_block_sensitivity": bands,
               "historical_proxy_pass": all(v is not None and v > spec["replay"]["historical_screen_delta_bps"]
                                            for v in lower.values()),
               "adoption": "insufficient_continuous_account_evidence",
               "speed": {"pairs": sum(n for n, _ in timing.values()), "dates": len(speed),
                         "low_high_path_bps": (np.asarray(speed).mean(axis=0) * 1e4).tolist() if speed else None},
               "resources": meter.snapshot()}
    storage.write_lines(safe_child(res, "daily_proxy.jsonl"), ({"day": day, **evaluations[day]} for day in days))
    storage.atomic_write(safe_child(analysis, "summary.json"), summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design_id", type=t3_rff._identity)
    parser.add_argument("--profile-only", action="store_true")
    cli = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    layout = Layout.from_config(source, storage.read(source / "config" / "project.json"))
    roots = tuple(layout.path(role, "development", "t3", FOLDER, cli.design_id)
                  for role in ("training", "results", "analysis"))
    tr, res, analysis = roots
    spec = storage.read(safe_child(tr, "design.json"))
    if storage.digest(spec) != cli.design_id or spec.get("study") != FOLDER + "-v1":
        raise ValueError("Unregistered study")
    implementation = storage.file_hash(__file__)
    profile = safe_child(tr, "performance.json")
    meter = JobMeter()
    with threadpool_limits(limits=1):
        if profile.exists() and storage.read(profile).get("implementation") == implementation:
            timing = storage.read(profile)
        elif cli.profile_only:
            timing = {"implementation": implementation, **_profile(spec, meter)}
            storage.atomic_write(profile, timing)
        else:
            raise ValueError("Run and check the performance preflight for this implementation first")
        if cli.profile_only:
            print(storage.encode(timing).decode())
            return
        run_id = storage.digest({"design": cli.design_id, "implementation": implementation,
                                 "selected_stage": timing["selected_stage"]})
        paths = tuple(safe_child(root, run_id) for root in roots)
        cached = safe_child(paths[-1], "summary.json")
        if cached.is_file():
            print(storage.encode(storage.read(cached)).decode())
            return
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)
        attempt = {"protocol": spec, "design_id": cli.design_id, "run_id": run_id,
                   "implementation": implementation, "stage": timing["selected_stage"]}
        with study.track(layout.scope("training", "development"), "fit", attempt) as trial:
            result = _run(layout, spec, paths, timing["selected_stage"], meter)
            trial.result = {"run_id": run_id, "analysis": str(cached), "design_id": cli.design_id}
        print(storage.encode({"result": str(cached), **result}).decode())


if __name__ == "__main__":
    main()