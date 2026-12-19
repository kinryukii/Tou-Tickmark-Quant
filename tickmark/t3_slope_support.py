"""Diagnose T02 slopes and conditionally evaluate the preregistered support limit."""
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import methods, pipeline, storage, study, t3_direction_features, t3_expanded_input
from . import t3_latest_challenges as archive
from . import t3_next_tech as tech
from . import t3_rank_evaluation as rank
from . import t3_rank_fusion as frozen
from . import t3_sector_five as five
from . import t3_slope_evaluation
from . import t3_tech_refit as technology
from .evaluation import rank_ic
from .resources import JobMeter
from .t3_direction import TRAIN_RANK
from .t3_rank_study import _report

FOLDER = "t02-slope-support"
BASE = ("strength20", "mixed", "T02", "T02_off")
BASE_PAIRS = (("T02", "T02_off"), ("T02", "mixed"), ("T02", "strength20"))
CLIP_PAIRS = tuple(("T02_clip", comparator) for comparator in ("T02", "mixed", "strength20"))
HISTORY_SPLIT = 30
TOLERANCE = 1e-11
PROTOCOL = {
    "target": "T3", "sector": "XLK", "design": "t3-t02-slope-training-support-v1",
    "design_thread": "01a2441b-9abf-7bd0-8fbb-25e3a3681c96",
    "design_turn": "01a245ac-0ca4-75c1-b427-95b0f89d22f2",
    "classification": "exploratory_development_exposed",
    "fold_count": 76, "training_rank": TRAIN_RANK, "trade_rank": frozen.TRADE_RANK,
    "arms": (*BASE, "T02_clip"), "diagnostic_pairs": BASE_PAIRS, "primary": CLIP_PAIRS[0],
    "secondary": CLIP_PAIRS[1:], "slope_penalty_from_frozen_T02": tech.SLOPE_PENALTY,
    "target_clock": "next open to fifth trading session close; realized stock return minus XLK",
    "fit_clock": "training and label maturity strictly before fold origin; all observations before cutoff",
    "score_reproduction_absolute_tolerance": TOLERANCE,
    "support": "per-stock min and max of finite standardized strength10, with zero included; mature relative targets only",
    "unknown_support": "preserve original slope input and missing handling",
    "residual": "OLS T02 percentile on mixed percentile, equal total weight per prior fold date",
    "selection": "lock score-based choices and break ties by permanent asset ID; never replace missing labels",
    "history_split": HISTORY_SPLIT,
    "gate": "at least one original short-T02/long-mixed losing own-return disagreement where ablation displaces the T02 winner and its slope input exceeds its support",
    "bootstrap_session_blocks": [20, 5, 40], "nonoverlap_phases": 5,
    "economic_threshold": None, "evaluation_costs": "gross signal evaluation; no executions",
}


def _progress(status, **details):
    print(storage.encode(dict(status=status, **details)).decode(), flush=True)


def _projection(layout, parent, binding, cohort):
    direction = binding["baseline"]["parent"]["direction"]
    cutoff = parent["cutoff"]
    loaded, receipt = t3_expanded_input.load(
        layout.data, cutoff, expected_inventory=direction["daily_inventory"], include_unclassified=True,
    )
    if receipt["delivery_id"] != parent["data_id"]:
        raise ValueError("Development delivery no longer matches the frozen T02 forecasts")
    context = technology.project(loaded, layout, cutoff)
    clock = methods._utc(cutoff, cutoff=True)
    panel = []
    for raw in t3_direction_features.iter_rows(loaded):
        if raw["benchmark"] != "XLK" or not 1 <= raw["rank"] <= TRAIN_RANK:
            continue
        row = {key: raw[key] for key in (
            "sample_id", "asset", "rank", "decision_at", "available_at", "end_at", "features_available_at",
            "own_return", "y",
        )}
        decision, execution, end = (methods._utc(row[k]) for k in ("decision_at", "available_at", "end_at"))
        features_at = row["features_available_at"]
        if not decision < execution < end < clock or (features_at and methods._utc(features_at) > decision):
            raise ValueError("Technology decision, features or horizon exceed the frozen development scope")
        for label, field, stamp in (
            ("own_return", "_own_maturity", "own_label_available_at"),
            ("y", "_relative_maturity", "label_available_at"),
        ):
            maturity = methods._utc(raw[stamp]) if row[label] is not None else None
            if maturity is not None and (not end <= maturity < clock or not np.isfinite(row[label])):
                raise ValueError("Technology label exceeds the frozen development scope")
            row[field] = maturity
        row["rank_predictions"] = dict(relative_10=raw["strength10"], relative_20=raw["strength20"])
        row.update(technology.features(raw, context))
        panel.append(row)
    origin_root = layout.path("training", "development", "t3", "direction", archive.PARENT)
    windows = archive._windows(direction["folds"], panel, origin_root, cutoff)
    for row in panel:
        row["_tech"] = five._tech(row)
    if set(cohort) != {row["sample_id"] for rows in windows.values() for row in rows}:
        raise ValueError("Rebuilt technology decision cohort differs from the frozen forecasts")
    return panel, windows, sorted(loaded[2]), context.audit


def _model_path(layout, parent, fold):
    run = parent["run"]
    base = layout.path("training", "development", "t3", "next-32")
    reuse = parent["training"]["reused_folds"].get(fold)
    if reuse is not None:
        previous = Path(reuse["training"]).relative_to(base)
        if len(previous.parts) != 2 or previous.name != fold or len(previous.parts[0]) != 64:
            raise ValueError("Reused weights must identify the same published T02 fold")
        run = previous.parts[0]
    return layout.path("training", "development", "t3", "next-32", run, fold, "models.joblib")


def _support(panel, origin, minimum, model):
    rows, labels, assets, _ = tech._training(panel, origin, minimum)
    ok = np.isfinite(labels[:, 5])
    counts = Counter(assets[ok])
    slope = tech._slope(rows)
    spread = tech._standardized_slope(slope, *model.slope_scale)
    bounds = {}
    visible = ok & np.isfinite(slope)
    for asset, value in zip(assets[visible], spread[visible], strict=True):
        low, high = bounds.get(asset, (0.0, 0.0))
        bounds[asset] = (min(low, float(value)), max(high, float(value)))
    return bounds, counts


def _decompose(model, rows, bounds):
    names = np.asarray([row["asset"] for row in rows])
    x = np.asarray([tech._features(row, "T02", model.knots) for row in rows])
    z = np.column_stack((np.ones(len(x)), (x - model.center) / model.scale))
    spread = tech._standardized_slope(tech._slope(rows), *model.slope_scale)
    ((heads, relative),) = [(heads, fit) for heads, fit in model.heads.items() if "relative" in heads]
    column = heads.index("relative")
    if not isinstance(relative, tech._Slope):
        raise ValueError("Frozen T02 relative head has no identifiable random slope")
    original = relative.score(z, names, spread)[:, column]
    common = (z @ relative.population)[:, column]
    offsets = {asset: (float(relative.intercept[i, column]), float(relative.slope[i, column]))
               for i, asset in enumerate(relative.assets)}
    for i, row in enumerate(rows):
        asset = row["asset"]
        intercept, slope = offsets.get(asset, (0.0, 0.0))
        strength = float(spread[i])
        low, high = bounds.get(asset, (None, None))
        limited = min(max(strength, low), high) if low is not None else strength
        slope_value = strength * slope
        if not np.isclose(original[i], common[i] + intercept + slope_value, atol=TOLERANCE, rtol=0):
            raise ValueError("T02 relative score does not equal the sum of its three terms")
        yield (float(original[i]), dict(
            population=float(common[i]), intercept=intercept, slope=slope_value,
            strength=strength, supported_low=low, supported_high=high, outside_support=limited != strength,
            limit_delta=(limited - strength) * slope,
        ))


def _fold(layout, parent, fold, rows, panel, cohort, minimum):
    receipt = parent["training"]["folds"][fold]
    weights = _model_path(layout, parent, fold)
    if storage.file_hash(weights) != receipt["weights_sha256"]:
        raise ValueError(f"Frozen T02 weights checksum mismatch for {fold}")
    model = joblib.load(weights)["tech"].get("T02")
    bounds, counts = ({}, {}) if model is None else _support(panel, methods._utc(receipt["start"]), minimum, model)
    present = [row for row in rows if row["_tech"] is not None]
    scored = [row for row in rows if cohort[row["sample_id"]]["T02"] is not None]
    has_relative = model is not None and any("relative" in heads for heads in model.heads)
    if (present if has_relative else []) != scored:
        raise ValueError(f"Rebuilt T02 scope differs from frozen score availability for {fold}")
    for row in rows:
        locked = cohort[row["sample_id"]]
        if any(row[name] != locked[name] for name in ("asset", "rank", "decision_at", "available_at", "end_at")):
            raise ValueError("Rebuilt row disagrees with the locked technology decision")
        locked.update(sample_id=row["sample_id"], strength20=row["rank_predictions"]["relative_20"],
                      T02_off=None, T02_clip=None,
                      own=row["own_return"], relative=row["y"])
    error = 0.0
    for row, (prediction, parts) in zip(scored, _decompose(model, scored, bounds) if scored else (), strict=True):
        locked = cohort[row["sample_id"]]
        delta = abs(prediction - locked["T02"])
        if delta > TOLERANCE or int(counts[row["asset"]]) != locked["history"]:
            raise ValueError(f"T02 score or mature relative history failed reproduction for {fold}")
        error = max(error, delta)
        locked.update(parts, T02_reproduced=prediction, T02_off=locked["T02"] - parts["slope"])
    return {"start": receipt["start"], "weights_sha256": receipt["weights_sha256"],
            "scored_rows": len(scored), "bounds_assets": len(bounds), "max_abs_score_error": error}


def _groups(cohort):
    ordered = sorted(cohort.values(), key=lambda row: (row["decision_at"], row["asset"]))
    groups = [(day, list(rows)) for day, rows in groupby(ordered, key=lambda row: row["decision_at"][:10])]
    for _, rows in groups:
        if len({r["asset"] for r in rows}) != len(rows) or len({r["fold"] for r in rows}) != 1:
            raise ValueError("Technology candidate cross-section has duplicate assets or multiple folds")
        scored = [r for r in rows if r["T02"] is not None]
        if rank.ordering(scored, "T02") != rank.ordering(scored, "T02_reproduced"):
            raise ValueError("Frozen T02 daily ranks or winner could not be reproduced")
    return groups


def _rank_residuals(folds, groups):
    by_fold = defaultdict(list)
    for day, rows in groups:
        common = [row for row in rows if row["T02"] is not None and row["mixed"] is not None]
        if len(common) >= 2:
            by_fold[rows[0]["fold"]].append((day, common))
    moments = np.zeros(4)
    days = 0
    receipts, daily = {}, []
    for fold in folds:
        sx, sy, sxx, sxy = moments
        denom = sxx - sx * sx / days if days else 0.0
        coef = float((sxy - sx * sy / days) / denom) if denom > 0.0 else None
        intercept = float((sy - coef * sx) / days) if coef is not None else None
        receipts[fold] = {"prior_dates": days, "intercept": intercept, "coefficient": coef}
        pending = np.zeros(4)
        for day, common in by_fold[fold]:
            old, new = (rank.percentiles(common, arm) for arm in ("mixed", "T02"))
            x, y = (np.array([values[row["asset"]] for row in common]) for values in (old, new))
            pending += (x.mean(), y.mean(), np.mean(x * x), np.mean(x * y))
            if coef is None:
                continue
            residual = y - (intercept + coef * x)
            for row, value in zip(common, residual, strict=True):
                row["rank_residual"] = float(value)
            t02, mixed = (rank.ordering(common, arm)[0] for arm in ("T02", "mixed"))
            changed = t02["asset"] != mixed["asset"]
            paired = t02["relative"] is not None and mixed["relative"] is not None
            relative = t02["relative"] - mixed["relative"] if paired and changed else None
            daily.append({"day": day, "fold": fold, "ic": rank_ic([
                (row["rank_residual"], row["relative"]) for row in common if row["relative"] is not None
            ]), "t02_rank_residual": t02["rank_residual"], "mixed_rank_residual": mixed["rank_residual"],
                "top_changes": changed, "changed_top_relative_delta": relative})
        moments += pending
        days += len(by_fold[fold])
    ics = [item["ic"] for item in daily if item["ic"] is not None]
    differences = [item["changed_top_relative_delta"] for item in daily
                   if item["changed_top_relative_delta"] is not None
                   and item["t02_rank_residual"] > item["mixed_rank_residual"]]
    return receipts, daily, {"ic_days": len(ics), "mean_rank_ic": mean(ics) if ics else None,
                             "top_residual_gain_days": len(differences),
                             "top_residual_gain_mean_relative_bp": 1e4 * mean(differences) if differences else None}


def _diagnose(groups):
    counts = Counter()
    decisions = []
    for day, rows in groups:
        common = [r for r in rows if r["T02"] is not None and r["mixed"] is not None]
        if not common:
            continue
        first, mixed, off = (rank.ordering(common, arm)[0] for arm in ("T02", "mixed", "T02_off"))
        if first["asset"] == mixed["asset"] or first["own"] is None or mixed["own"] is None:
            continue
        short = first["history"] < HISTORY_SPLIT
        mixed_short = mixed["history"] < HISTORY_SPLIT
        own_delta = first["own"] - mixed["own"]
        off_changed = first["asset"] != off["asset"]
        outside = first["outside_support"]
        if short and not mixed_short:
            counts["short_t02_long_mixed_disagreements"] += 1
            if own_delta < 0:
                counts["short_losing_disagreements"] += 1
                counts["short_losing_ablated_winner_changed"] += off_changed
                counts["short_losing_outside_support"] += outside
                counts["gate_days"] += off_changed and outside
        if not short and not mixed_short:
            counts["both_long_disagreements"] += 1
        off_delta = (off["relative"] - first["relative"]
                     if off["relative"] is not None and first["relative"] is not None else None)
        decisions.append(dict(day=day, T02=first["asset"], mixed=mixed["asset"], off=off["asset"],
                              t02_history=first["history"], mixed_history=mixed["history"],
                              own_delta=own_delta, off_relative_delta=off_delta, outside_support=outside,
                              T02_slope=first["slope"], limit_delta=first["limit_delta"]))
    if (counts["short_t02_long_mixed_disagreements"], counts["both_long_disagreements"]) != (12, 151):
        raise ValueError("Frozen old-vs-T02 decision groups failed the published 12 / 151 check")
    return dict(counts), decisions


def _intervene(groups):
    counts = Counter()
    for _, rows in groups:
        scored = [row for row in rows if row["T02"] is not None]
        for row in scored:
            row["T02_clip"] = row["T02"] + row["limit_delta"]
        counts["scored_stock_days"] += len(scored)
        counts["outside_support_stock_days"] += sum(row["outside_support"] for row in scored)
        counts["score_changed_stock_days"] += sum(row["T02_clip"] != row["T02"] for row in scored)
        old, new = (rank.ordering(scored, arm) for arm in ("T02", "T02_clip"))
        changed = sum(a["asset"] != b["asset"] for a, b in zip(old, new, strict=True))
        counts["rank_changed_stock_days"] += changed
        counts["rank_changed_days"] += bool(changed)
        counts["top_changed_days"] += bool(old and old[0]["asset"] != new[0]["asset"])
    return dict(counts)


def run(layout, cutoff, minimum, meter):
    parent, binding, origin = frozen._admission(layout, cutoff)
    identity = {**origin, "technology_features": technology.sources(layout, cutoff),
                "implementation": pipeline._implementation(
        "t3_slope_support", "t3_slope_evaluation", "t3_direction_features", "t3_tech_refit", "t3_next_tech",
        "t3_sector_five", "t3_latest_challenges", "t3_joint_models",
    )}
    specification = {"input": identity, "protocol": {**PROTOCOL, "cutoff": cutoff, "minimum_fit_dates": minimum}}
    scope = layout.scope("training", "development")
    with study.track(scope, "fit", specification) as trial, threadpool_limits(limits=1):
        begin = perf_counter()
        paths = {role: layout.path(role, "development", "t3", FOLDER, trial.key)
                 for role in ("training", "results", "analysis")}
        fit = paths["training"] / "fit.json"
        report = paths["analysis"] / "report.json"
        if report.is_file():
            old = storage.read(report)
            if old["run"] != trial.key or old["training_sha256"] != storage.file_hash(fit):
                raise ValueError("Previously published T02 slope analysis has invalid provenance")
            for kind, expected in old["evidence_sha256"].items():
                if storage.file_hash(paths["results"] / kind / (kind + ".jsonl")) != expected:
                    raise ValueError("Previously published T02 slope evidence has invalid provenance")
            trial.result = {"run": trial.key, "report": str(report), "reused": True}
            return trial.result
        _progress("registered", run=trial.key, attempt=trial.attempt, cutoff=cutoff, folds=PROTOCOL["fold_count"],
                  resources=meter.snapshot())
        cohort = frozen._cohort(layout, parent, binding)
        _progress("frozen_scores_verified", technology_candidates=len(cohort))
        panel, windows, calendar, source_audit = _projection(layout, parent, binding, cohort)
        _progress("development_panel_ready", technology_training_rows=len(panel), resources=meter.snapshot())
        receipts = {}
        representative_seen = False
        for count, (fold, rows) in enumerate(windows.items(), 1):
            receipts[fold] = _fold(layout, parent, fold, rows, panel, cohort, minimum)
            representative = bool(receipts[fold]["scored_rows"]) and not representative_seen
            if representative or count % 20 == 0 or count == len(windows):
                _progress("frozen_walk_forward_scoring", fold=fold, completed_folds=count,
                          scored_rows=receipts[fold]["scored_rows"], resources=meter.snapshot())
            representative_seen |= representative
        groups = _groups(cohort)
        fits, residuals, residual_summary = _rank_residuals(windows, groups)
        diagnostic, mechanism = _diagnose(groups)
        opened = bool(diagnostic.get("gate_days"))
        _progress("slope_attribution_complete", gate_opened=opened, diagnostic=diagnostic)
        clipping = _intervene(groups) if opened else None
        arms = (*BASE, "T02_clip") if opened else BASE
        summary, decisions = t3_slope_evaluation.evaluate(
            groups, arms, (*BASE_PAIRS, *CLIP_PAIRS) if opened else BASE_PAIRS, calendar,
        )
        fields = ("sample_id", "asset", "fold", "decision_at", "available_at", "end_at", "strength20",
                  "T02_off", "T02_clip", "rank_residual", "population", "intercept", "slope", "strength",
                  "supported_low", "supported_high", "outside_support", "limit_delta")
        forecasts = [{**{k: row.get(k) for k in fields},
                      "missing_reason": "frozen_T02_relative_unavailable" if row["T02"] is None else None}
                     for _, rows in groups for row in rows]
        evidence = {"forecasts": forecasts, "decisions": decisions, "mechanism": mechanism,
                    "rank_residuals": residuals}
        hashes = {kind: five._write_verified(paths["results"] / kind, kind + ".jsonl", value)
                  for kind, value in evidence.items()}
        _report(fit, {"run": trial.key, "specification": specification, "T02_fold_receipts": receipts,
                      "residual_regressions": fits, "new_base_model_fits": 0})
        _report(report, {"status": "complete", "run": trial.key, "trial": trial.key, "cutoff": cutoff,
                         "classification": PROTOCOL["classification"], "source": identity,
                         "source_audit": source_audit, "decision_interval": [groups[0][0], groups[-1][0]],
                         "fold_count": len(receipts), "gate_opened": opened, "diagnostic": diagnostic,
                         "rank_residuals": residual_summary, "clipping": clipping, "evaluation": summary,
                         "evidence_root": str(paths["results"]), "evidence_sha256": hashes,
                         "training": str(fit), "training_sha256": storage.file_hash(fit)})
        trial.result = {"run": trial.key, "report": str(report), "gate_opened": opened, "reused": False,
                        "elapsed_s": round(perf_counter() - begin, 2), "resources": meter.snapshot()}
    return trial.result


if __name__ == "__main__":
    _progress("complete", **run(pipeline.LAYOUT, pipeline.CUTOFF, pipeline.CONFIG["first_train_dates"], JobMeter()))
