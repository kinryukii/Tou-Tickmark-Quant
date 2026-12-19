"""Calibrate frozen T3 own-return predictions using mature development OOF residuals."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import product
from math import isfinite

import numpy as np
from threadpoolctl import threadpool_limits

from . import data, methods, pipeline, storage, study, t3_expanded_input, t3_own_two_stage as base
from .resources import JobMeter


DESIGN = "t3-own-return-calibration-v1"
REVIEW_START = "2025-01-01"
MIN_HISTORY = 20
MIN_SECTOR_DAYS = 20
MIN_IMPROVEMENT_BP = 1.0
WINDOWS = (126, 252, 504)
SHRINKAGE = (40, 120, 240)
GAINS = (0.25, 0.5, 0.75)
NAMES = ("two_stage", "median", "mean", "direct_ridge", "industry_only", "optimized_median")
COMPARISONS = (
    ("two_stage", "median"), ("two_stage", "optimized_median"), ("two_stage", "mean"),
    ("industry_only", "two_stage"), ("industry_only", "optimized_median"),
    ("direct_ridge", "two_stage"), ("direct_ridge", "optimized_median"),
    ("median", "optimized_median"),
)
PROTOCOL = {
    "target": "T3", "design": DESIGN, "target_label": "own return, next open through fifth close",
    "frozen_forecast": "original expanding_mean two-stage, A/B 50/50",
    "comparisons": COMPARISONS, "methods": NAMES, "selection_review_boundary": REVIEW_START,
    "minimum_history_decisions": MIN_HISTORY, "minimum_sector_decisions": MIN_SECTOR_DAYS,
    "minimum_inner_improvement_bps": MIN_IMPROVEMENT_BP,
    "rounds": [
        ["expanding weighted median", "equal-date or equal-stock"],
        ["50/50 mix of expanding and trailing weights", WINDOWS],
        ["expanding exponential half-life in observed decision days", WINDOWS],
        ["industry median shrinkage toward global, effective decision days", SHRINKAGE],
        ["shrink the offset toward zero", GAINS],
    ],
    "clock": "stock labels mature strictly before fit; previously paired rows also retain relative-label gating",
    "extra_training": "frozen A/B and expanding industry forecast plus matching mature own label; no direct prediction needed",
    "evaluation_intersection": "original common rows with a frozen direct-ridge prediction",
    "selection": "each outer fold replays search using earlier mature inner folds; lock before 2025 review",
    "cold_start": "zero offset before 20 mature decisions; equal-day median before 20 inner scored dates",
    "terminal_fit": "all admitted residuals; positive weights even under recency variants",
    "metric": "cross-sectional MAE then equal decision dates; bias is forecast minus truth; RMSE is equal decision dates",
    "bootstrap": base.PROTOCOL["bootstrap"],
    "exposure": "exploratory conditional replay on previously exposed development history",
}


@dataclass(frozen=True)
class Recipe:
    weight: str = "date"
    history: str = "all"
    window: int = 0
    sector_days: int = 0
    gain: float = 1.0


DEFAULT = Recipe()
HISTORIES = (("all", 0), *product(("recent", "decay"), WINDOWS))
RECIPES = tuple(Recipe(weight, history, window, shrink, gain)
                for weight, (history, window), shrink, gain in
                product(("date", "stock"), HISTORIES, (0, *SHRINKAGE), (1.0, *GAINS)))
RECIPE_INDEX = {recipe: i for i, recipe in enumerate(RECIPES)}


def _admit(layout, cutoff, source_run):
    if len(source_run) != 64 or any(c not in "0123456789abcdef" for c in source_run):
        raise ValueError("Specify the 64-character frozen two-stage run identity")
    source_report = layout.path("analysis", "development", "t3", base.DESIGN, source_run, "report.json")
    source_path = layout.path("results", "development", "t3", base.DESIGN, source_run, "oof", "predictions.jsonl")
    report = storage.read(source_report)
    if (report["run"], report["base_run"], report["base_final"], tuple(report["columns"])) != (
            source_run, base.BASE_RUN, base.BASE_FINAL, base.COLUMNS):
        raise ValueError("Source report does not identify the frozen two-stage forecasts")
    limit = methods._utc(report["cutoff_exclusive"], cutoff=True)
    if limit > min(methods._utc(cutoff, cutoff=True), methods._utc(methods.HARD_CUTOFF, cutoff=True)):
        raise ValueError("Frozen report exceeds the allowed development cutoff")
    upstream = base._old_reference(layout, limit.isoformat())
    return source_report, source_path, report, limit, upstream


def _load(source_path, report, cutoff, upstream):
    if storage.file_hash(source_path) != report["artifact_sha256"][str(source_path)]:
        raise ValueError("Frozen own-return predictions failed checksum verification")
    pending = {}
    for row in methods._read_rows(source_path):
        sample = row["sample"]
        decision, entry, end = map(methods._utc, sample[2:5])
        own_mature, relative_mature = map(methods._utc, (row["own_maturity"], row["maturity"]))
        if not decision < entry <= end <= min(own_mature, relative_mature) <= max(
                own_mature, relative_mature) < cutoff or row["day"] != decision.date().isoformat():
            raise ValueError("Frozen own-return row violates development or label clocks")
        if sample[0] in pending or not all(map(isfinite, (row["own"], *row["predictions"]))):
            raise ValueError("Duplicate or non-finite frozen own-return row")
        pending[sample[0]] = row
    if len(pending) != report["common_oof"]["paired_rows"]:
        raise ValueError("Frozen own-return coverage differs from the receipt")

    folds = {item["fold"]: item for item in report["folds"]}
    output, extra, missing_own, first_peer, n_matched = [], Counter(), [], {}, Counter()
    index = {name: base.COLUMNS.index(name) for name in
             ("expanding_mean", "direct_ridge", "selected_A", "selected_B")}
    for fold in base._frozen_folds(upstream):
        origin = base._clock(fold["weight"]["start"])
        fold_number = fold["weight"]["fold"]
        for a, b in zip(fold["predictions"]["A"], fold["predictions"]["B"], strict=True):
            row = pending.pop(a["sample_id"], None)
            if row is None:
                if a["prediction"] is not None and b["prediction"] is not None:
                    extra["paired_ab_without_frozen_own_return"] += 1
                    if a["y"] is not None:
                        extra["paired_ab_with_relative_label_without_frozen_own_return"] += 1
                    reason = a.get("label_missing_reason") or "relative_label_available"
                    extra[f"upstream_label_state: {reason}"] += 1
                    missing_own.append((base._id(a), origin, fold_number, (a["prediction"] + b["prediction"]) / 2))
                continue
            p, q = a["prediction"], b["prediction"]
            if (p is None or q is None or a["y"] is None or list(base._id(a)) != row["sample"]
                    or a["unit"] != "return" or a["target"] != "T3"
                    or base._clock(a["label_available_at"]) != base._clock(row["maturity"])
                    or base._clock(folds[fold_number]["origin"]) != origin
                    or origin > row["sample"][2]):
                raise ValueError("Frozen A/B fold, target or row identity differs")
            forecasts = row["predictions"]
            two_stage = forecasts[index["expanding_mean"]]
            direct = forecasts[index["direct_ridge"]]
            industry = two_stage - (p + q) / 2
            # The same industry forecast must apply to the entire industry and decision.
            peer_key = (row["sample"][5], row["sample"][2])
            peer = first_peer.setdefault(peer_key, industry)
            if abs(industry - peer) > 1e-12:
                raise ValueError("Cannot recover a common frozen industry forecast")
            if row["selected"] == "expanding_mean" and (
                abs(forecasts[index["selected_A"]] - p - peer) > 1e-12
                or abs(forecasts[index["selected_B"]] - q - peer) > 1e-12
            ):
                raise ValueError("The recovered industry forecast disagrees with the individual A/B forecasts")
            output.append({"sample": row["sample"], "day": row["day"], "own": row["own"],
                           "maturity": max(base._clock(row["maturity"]), base._clock(row["own_maturity"])),
                           "origin": origin, "fold": fold_number, "forecasts": (two_stage, direct, peer)})
            n_matched[fold_number] += 1
    if pending or n_matched != Counter({f: item["paired"] for f, item in folds.items() if item["paired"]}):
        raise ValueError("Frozen own-return rows do not match the saved validation coverage")
    return output, missing_own, first_peer, extra


def _supplement(layout, reference, inventory, missing_own, first_peer, counts, cutoff, *, loaded_delivery=None):
    """Admit own outcomes for frozen scores that could not join the old relative-labeled panel."""
    if loaded_delivery is None:
        loaded_delivery = t3_expanded_input.load(
            layout.data, reference["cutoff_exclusive"], expected_inventory=inventory, include_unclassified=True)
    loaded, delivery = loaded_delivery
    if delivery["delivery_id"] != reference["delivery"]["delivery_id"]:
        raise ValueError("Historical stock labels changed from the frozen source run")
    _, limit, sessions, members, prices = loaded
    _, manifest = base.t3_history._manifest(layout.data, reference["cutoff_exclusive"])
    needed = sorted({key[1] for key in first_peer} | {sample[2] for sample, *_ in missing_own})
    context, _ = base._group_features(base._peer_panel(loaded, sorted(manifest["etf"])), needed)
    for key, expected in first_peer.items():
        if key not in context or abs(context[key][1][0] - expected) > 1e-12:
            raise ValueError("Reconstructed expanding industry forecasts differ from the frozen run")
    days = sorted(sessions)
    dates = {day: i for i, day in enumerate(days)}
    additional = []
    for sample, origin, fold, relative_prediction in missing_own:
        _, asset, decision, entry, end, benchmark = sample
        day = decision[:10]
        i = dates.get(day)
        if i is None or i + 5 >= len(days) or methods._utc(end) >= cutoff:
            counts["rejected_outside_label_calendar"] += 1
            continue
        first, last = days[i + 1], days[i + 5]
        clocks = (base._clock(sessions[day][2]), base._clock(sessions[first][0]), base._clock(sessions[last][1]))
        if (decision, entry, end) != clocks or origin > decision:
            raise ValueError("Supplemental row's execution interval differs from frozen A/B")
        membership = data._membership(members.get(asset, ()), day, sessions[day][2])
        if membership is None or membership["benchmark"] != benchmark:
            counts["rejected_membership_or_industry_mismatch"] += 1
            continue
        if (benchmark, decision) not in context:
            counts["rejected_no_frozen_industry_prediction"] += 1
            continue
        outcome = {}
        data._own_stock_outcome(prices, asset, day, sessions[day][2], first, last, limit, outcome)
        if "own_return" not in outcome:
            counts["rejected_own_label: " + outcome["own_label_missing_reason"]] += 1
            continue
        mature_at = methods._utc(outcome["own_label_available_at"])
        if not methods._utc(end) <= mature_at < cutoff or not isfinite(outcome["own_return"]):
            raise ValueError("Supplemental own label violates cutoff or availability")
        peer = context[benchmark, decision][1][0]
        additional.append({"sample": sample, "day": day, "own": outcome["own_return"],
                           "maturity": mature_at.isoformat(), "origin": origin, "fold": fold,
                           "forecasts": (relative_prediction + peer, np.nan, peer)})
    counts["supplemental_mature_own_residuals"] = len(additional)
    return additional


def _weighted_median(ordered_values, ordered_weights):
    cumulative = np.cumsum(ordered_weights)
    half = cumulative[-1] / 2
    i = int(np.searchsorted(cumulative, half, side="left"))
    if i + 1 < len(cumulative) and np.isclose(cumulative[i], half, atol=0, rtol=1e-12):
        return float((ordered_values[i] + ordered_values[i + 1]) / 2)
    return float(ordered_values[i])


def _centers(residual, day, sector):
    """Compute shared global/industry locations once per weighting, prior and decision."""
    _, days, counts = np.unique(day, return_inverse=True, return_counts=True)
    if len(counts) < MIN_HISTORY:
        return 0.0, {recipe: (0.0, {}) for recipe in RECIPES}
    order = np.argsort(residual, kind="stable")
    by_sector = {}
    for name in np.unique(sector):
        positions = order[sector[order] == name]
        group_days, inverse, group_counts = np.unique(days[positions], return_inverse=True, return_counts=True)
        if len(group_days) >= MIN_SECTOR_DAYS:
            by_sector[str(name)] = (positions, group_days, inverse, group_counts)
    age = (len(counts) - 1) - np.arange(len(counts))
    mean = float(np.sum(residual / counts[days]) / len(counts))
    centers = {}
    for history, window in HISTORIES:
        # The recent candidate allocates half of its equal-date mass to all dates, half to the trailing window.
        day_weight = np.ones(len(counts))
        if history == "recent":
            day_weight += (age < window) * (len(age) / min(window, len(age)))
        elif history == "decay":
            day_weight = np.exp2(-age / window)
        for weight in ("date", "stock"):
            global_weight = day_weight[days] / counts[days] if weight == "date" else day_weight[days]
            overall = _weighted_median(residual[order], global_weight[order])
            groups = {}
            for name, (positions, group_days, inverse, group_counts) in by_sector.items():
                mass = day_weight[group_days]
                if weight == "stock":
                    mass = mass * group_counts
                weights = mass[inverse] / group_counts[inverse]
                effective = mass.sum() ** 2 / np.dot(mass, mass)
                groups[name] = (_weighted_median(residual[positions], weights), effective)
            for shrink in (0, *SHRINKAGE):
                adjustments = {name: (effective * loc + shrink * overall) / (effective + shrink)
                               for name, (loc, effective) in groups.items()} if shrink else {}
                for gain in (1.0, *GAINS):
                    centers[Recipe(weight, history, window, shrink, gain)] = (
                        overall * gain, {name: loc * gain for name, loc in adjustments.items()})
    return mean, centers


def _select(losses, day, history):
    _, days, counts = np.unique(day[history], return_inverse=True, return_counts=True)
    if len(counts) < MIN_HISTORY:
        return DEFAULT, []
    score = ((1 / counts[days]) @ losses[history]) * (10000 / len(counts))
    best = DEFAULT
    rounds = []
    for options in (
        lambda r: (replace(r, weight="stock"),),
        lambda r: (replace(r, history="recent", window=w) for w in WINDOWS),
        lambda r: (replace(r, history="decay", window=w) for w in WINDOWS),
        lambda r: (replace(r, sector_days=k) for k in SHRINKAGE),
        lambda r: (replace(r, gain=g) for g in GAINS),
    ):
        candidates = [best, *options(best)]
        challenger = min(candidates, key=lambda r: score[RECIPE_INDEX[r]])
        before = float(score[RECIPE_INDEX[best]])
        if before - score[RECIPE_INDEX[challenger]] >= MIN_IMPROVEMENT_BP:
            best = challenger
        rounds.append({"winner": asdict(best), "mae_bps": float(score[RECIPE_INDEX[best]]),
                       "candidates": [{"recipe": asdict(r), "mae_bps": float(score[RECIPE_INDEX[r]])}
                                      for r in candidates]})
    return best, rounds


def _fit(rows, cutoff):
    day = np.array([r["day"] for r in rows])
    maturity = np.array([r["maturity"] for r in rows])
    origin = np.array([r["origin"] for r in rows])
    sector = np.array([r["sample"][5] for r in rows])
    actual = np.array([r["own"] for r in rows])
    uncorrected, direct, peer = np.asarray([r["forecasts"] for r in rows]).T
    residual = actual - uncorrected
    common = np.isfinite(direct)
    losses = np.full((len(rows), len(RECIPES)), np.nan)
    output = np.column_stack((uncorrected, uncorrected.copy(), uncorrected.copy(), direct, peer,
                              uncorrected.copy()))
    review_clock = methods._utc(REVIEW_START, cutoff=True).isoformat()
    first_review = min(origin[day >= REVIEW_START], default=review_clock)
    lock_at = min(review_clock, first_review)
    locked = None
    rounds = []
    fold_receipts = []
    for start in np.unique(origin):
        validation = origin == start
        history = (origin < start) & (maturity < start)
        if locked is None and start >= lock_at:
            eligible = common & (origin < lock_at) & (maturity < lock_at) & (day < REVIEW_START)
            locked, rounds = _select(losses, day, eligible)
        median_recipe, inner_rounds = _select(losses, day, common & history & (day < REVIEW_START)) if (
            start < lock_at) else (locked, [])
        mean, centers = _centers(residual[history], day[history], sector[history])
        group_names, group_index = np.unique(sector[validation], return_inverse=True)
        offsets = np.empty((len(group_names), len(RECIPES)))
        for recipe, (location, groups) in centers.items():
            offsets[:, RECIPE_INDEX[recipe]] = [groups.get(name, location) for name in group_names]
        shifts = offsets[group_index]
        losses[validation] = np.abs(shifts - residual[validation, None])
        output[validation, 1] += shifts[:, RECIPE_INDEX[DEFAULT]]
        output[validation, 2] += mean
        output[validation, 5] += shifts[:, RECIPE_INDEX[median_recipe]]
        fold_receipts.append({"origin": str(start), "fold": int(rows[np.flatnonzero(validation)[0]]["fold"]),
                              "history_rows": int(history.sum()), "history_days": int(len(np.unique(day[history]))),
                              "last_mature": str(max(maturity[history], default="")) or None,
                              "selected": asdict(median_recipe), "inner_rounds": inner_rounds,
                              "scored_rows": int((validation & common).sum()),
                              "supplemental_rows": int((validation & ~common).sum())})
    eligible = common & (maturity < lock_at) & (origin < lock_at) & (day < REVIEW_START)
    if locked is None:
        locked, rounds = _select(losses, day, eligible)
    if len(rounds) != 5:
        raise ValueError("The frozen training history cannot support five rounds")
    terminal_history = maturity < cutoff
    mean, centers = _centers(residual[terminal_history], day[terminal_history], sector[terminal_history])
    constant, groups = centers[locked]
    model = {"fit_origin": cutoff, "training_rows": int(terminal_history.sum()),
             "training_dates": int(len(np.unique(day[terminal_history]))),
             "supplemental_training_rows": int((terminal_history & ~common).sum()),
             "last_mature": str(max(maturity[terminal_history])),
             "locked_at": lock_at, "selection_rows": int(eligible.sum()),
             "selection_days": int(len(np.unique(day[eligible]))), "recipe": asdict(locked),
             "median_offset": centers[DEFAULT][0], "mean_offset": mean, "optimized_offset": constant,
             "industry_offsets": groups}
    return output, model, rounds, fold_receipts, day


def calibrated_prediction(frozen_expanding_mean_prediction, benchmark, model):
    """Apply the terminal calibration to the already formed frozen two-stage return."""
    return frozen_expanding_mean_prediction + model["industry_offsets"].get(benchmark, model["optimized_offset"])


def _evaluate(actual, forecasts, day):
    if not len(day):
        return None
    unique, starts, counts = np.unique(day, return_index=True, return_counts=True)
    if np.any(day[1:] < day[:-1]):
        raise ValueError("Decision dates must be ordered for moving-block evaluation")
    error = forecasts - actual[:, None]
    daily_mae = np.add.reduceat(np.abs(error), starts, axis=0) / counts[:, None]
    daily_bias = np.add.reduceat(error, starts, axis=0) / counts[:, None]
    daily_mse = np.add.reduceat(error ** 2, starts, axis=0) / counts[:, None]
    settings = PROTOCOL["bootstrap"]
    block, reps = settings["block"], settings["replicates"]
    indices = None
    if len(unique) >= 2 * block:
        rng = np.random.default_rng(settings["seed"])
        draw = rng.integers(0, len(unique) - block + 1, (reps, (len(unique) + block - 1) // block))
        indices = (draw[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :len(unique)]
    paired = {}
    for reference, challenger in COMPARISONS:
        i, j = NAMES.index(reference), NAMES.index(challenger)
        diff = (daily_mae[:, i] - daily_mae[:, j]) * 10000
        ci = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975]).tolist() if indices is not None else None
        paired[f"{challenger}_vs_{reference}"] = {"improvement_bps": float(diff.mean()), "ci95_bps": ci}
    return {
        "rows": len(day), "dates": len(unique), "first_last": [str(unique[0]), str(unique[-1])],
        "metrics_bps": {name: {"mae": float(daily_mae[:, i].mean() * 10000),
                               "bias": float(daily_bias[:, i].mean() * 10000),
                               "rmse": float(np.sqrt(daily_mse[:, i].mean()) * 10000)}
                        for i, name in enumerate(NAMES)},
        "paired_mae": paired,
    }


def _forecast_rows(rows, forecasts, version):
    for row, values in zip(rows, forecasts, strict=True):
        yield {
            **dict(zip(base.KEY, row["sample"], strict=True)), "fold": row["fold"],
            "target": "T3_OWN_RETURN", "unit": "return", "method_version": version, "missing_reason": "",
            "common_evaluation_eligible": bool(np.isfinite(values[3])),
            "industry_only": float(values[4]), "median": float(values[1]), "mean": float(values[2]),
            "optimized_median": float(values[5]),
        }


def _run(layout, cutoff, source_run):
    source_report, source_path, reference, limit, upstream = _admit(layout, cutoff, source_run)
    inventory = t3_expanded_input.inventory(layout.data, reference["cutoff_exclusive"])
    if inventory != reference["delivery"]["input_inventory"]:
        raise ValueError("Additional own-label source metadata differs from the frozen delivery")
    spec = {"protocol": PROTOCOL, "cutoff": limit.isoformat(), "source_run": source_run,
            "reference_sha256": storage.file_hash(source_report), "frozen_ab": base.BASE_RUN,
            "frozen_final": base.BASE_FINAL, "implementation_sha256": storage.file_hash(__file__)}
    with study.track(layout.scope("training", "development"), "fit", spec) as trial, threadpool_limits(1):
        report_path = layout.path("analysis", "development", "t3", DESIGN, trial.key, "report.json")
        if report_path.is_file():
            report = storage.read(report_path)
            for item, expected in report["artifact_sha256"].items():
                if storage.file_hash(item) != expected:
                    raise ValueError("Existing calibration artifact failed checksum verification")
            trial.result = {"run": trial.key, "report": str(report_path), "reused": True}
            return report
        meter = JobMeter()
        print("registered", trial.key, flush=True)
        rows, missing_own, first_peer, source_counts = _load(source_path, reference, limit, upstream)
        print("verified_frozen_rows", len(rows), "extra_candidates", len(missing_own), flush=True)
        if missing_own:
            rows.extend(_supplement(layout, reference, inventory, missing_own, first_peer, source_counts, limit))
            rows.sort(key=lambda r: (r["sample"][2], r["sample"][0]))
        print("eligible_residuals", len(rows), "resources", meter.snapshot(), flush=True)
        forecasts, model, rounds, fold_receipts, day = _fit(rows, limit.isoformat())
        model.update({"run": trial.key, "source_run": source_run, "frozen_ab": base.BASE_RUN,
                      "frozen_ab_refit": base.BASE_FINAL, "frozen_own_model": reference["terminal"]["directory"],
                      "base_industry_method": "expanding_mean"})
        actual = np.array([r["own"] for r in rows])
        windows = {str(year): np.char.startswith(day, str(year)) for year in np.unique(day.astype("U4"))}
        windows["all"] = np.ones(len(day), dtype=bool)
        common = np.isfinite(forecasts[:, NAMES.index("direct_ridge")])
        evaluation = {}
        for name, mask in windows.items():
            paired = common & mask
            evaluation[name] = _evaluate(actual[paired], forecasts[paired], day[paired])
        for name, window in (("all", reference["common_oof"]), (REVIEW_START[:4], reference["annual"][REVIEW_START[:4]])):
            for method, original in (("two_stage", "expanding_mean"), ("direct_ridge", "direct_ridge")):
                for metric in ("mae", "bias"):
                    np.testing.assert_allclose(evaluation[name]["metrics_bps"][method][metric],
                                               window["metrics_bps"][original][metric], rtol=0, atol=1e-9)
        training = layout.path("training", "development", "t3", DESIGN, trial.key, "final")
        results = layout.path("results", "development", "t3", DESIGN, trial.key, "oof")
        model_path = training / "model.json"
        prediction_path = results / "predictions.jsonl"
        storage.publish(training, lambda pending: storage.write(pending / "model.json", model))
        persisted_model = storage.read(model_path)
        if persisted_model != model:
            raise ValueError("Published calibration parameters differ from the terminal fit")
        np.testing.assert_allclose(calibrated_prediction(0.02, "unseen_industry", persisted_model),
                                   0.02 + model["optimized_offset"], rtol=0, atol=1e-15)
        storage.publish(results, lambda pending: storage.write_lines(
            pending / "predictions.jsonl", _forecast_rows(rows, forecasts, trial.key)))
        for saved, expected in zip(methods._read_rows(prediction_path),
                                   _forecast_rows(rows, forecasts, trial.key), strict=True):
            if saved != expected:
                raise ValueError("Saved calibration predictions differ from the fit")
        report = {"run": trial.key, "protocol": PROTOCOL, "classification": PROTOCOL["exposure"],
                  "source_report": str(source_report), "source_coverage": reference["coverage"],
                  "additional_source_counts": source_counts, "model": model,
                  "five_rounds": rounds, "folds": fold_receipts, "evaluation": evaluation,
                  "resources": meter.snapshot(), "report_path": str(report_path),
                  "artifact_sha256": {str(p): storage.file_hash(p) for p in (model_path, prediction_path)}}
        storage.atomic_write(report_path, report)
        trial.result = {"run": trial.key, "report": str(report_path)}
        return report


def _acceptance():
    day = np.array([f"{i:03d}" for i in range(21)] + ["020", "020"])
    residual = np.array([0.01] * 20 + [0.70] * 3)
    sector = np.array(["SG"] * len(day))
    mean, centers = _centers(residual, day, sector)
    np.testing.assert_allclose(mean, (20 * .01 + .70) / 21)
    np.testing.assert_allclose(centers[DEFAULT][0], .01)
    assert _centers(residual[:19], day[:19], sector[:19])[1][DEFAULT] == (0.0, {})
    clocks = methods._utc("2024-12-01T00:00:00+00:00")
    assert not np.array([clocks.isoformat()])[0] < clocks.isoformat()
    terminal = {"industry_offsets": {"SG": -0.005}, "optimized_offset": -0.003}
    np.testing.assert_allclose(calibrated_prediction(0.011, "SG", terminal), 0.006)
    np.testing.assert_allclose(calibrated_prediction(0.011, "unseen", terminal), 0.008)
    print("equal-date medians, equal-date means, cold start, strict maturity and prediction reload passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("acceptance", "train"))
    parser.add_argument("--source-run")
    args = parser.parse_args()
    if args.command == "acceptance":
        _acceptance()
    else:
        if not args.source_run:
            parser.error("train requires --source-run")
        report = _run(pipeline.LAYOUT, pipeline.CUTOFF, args.source_run)
        print(storage.encode({"run": report["run"], "report": report["report_path"],
                              "evaluation": {k: report["evaluation"][k] for k in ("all", "2025")},
                              "training_rows": report["model"]["training_rows"],
                              "source_counts": report["additional_source_counts"],
                              "rounds": [{"winner": r["winner"], "mae_bps": r["mae_bps"]}
                                         for r in report["five_rounds"]]}).decode())


if __name__ == "__main__":
    main()

