"""Fit and evaluate one T02 percentile fusion on frozen T3 development folds."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
import json
from math import isfinite
import sqlite3
from time import perf_counter

import numpy as np

from . import data, methods, pipeline, storage, study, t3_challenger, t3_expanded_input
from . import t3_rank_evaluation as rank
from . import t3_sector_five_evaluation as paired
from .resources import JobMeter
from .t3_direction import TRADE_RANK
from .t3_next import ACTIVE
from .t3_next_evaluation import _pair_summary
from .t3_rank_study import _report
from .t3_sector_five import _write_verified

DESIGN = "t3-frozen-mixed-t02-fusion-v1"
FOLDER = "rank-fusion-t02"
PARENT = "2d156816a731d23fb8643ef2d1e76b175701d0e5461f4ea12ca82da412784a95"
ARMS = ("mixed", "T02", "fusion")
COMPARISONS = (("T02", "mixed"), ("fusion", "mixed"), ("fusion", "T02"))
HISTORY_MIN = 20
WEIGHT_TICKS = 100
PROTOCOL = {
    "target": "T3", "design": DESIGN, "sector": "XLK", "trade_rank": TRADE_RANK,
    "design_thread": "01a2441b-9abf-7bd0-8fbb-25e3a3681c96",
    "design_turn": "01a24536-81c8-7823-bcb4-58d472abc238",
    "arms": ARMS, "primary": COMPARISONS, "fold_count": 76,
    "candidate_support": "decision-time intersection of finite frozen mixed and T02 scores",
    "secondary": ["full eligible and single-arm coverage", "mixed versus T02 disagreements",
                  "T02 selection history below 30", "T02 signal phase", "5/40-session blocks",
                  "five nonoverlap phases", "contribution concentration"],
    "label": "own gross return from next open through fifth close",
    "training": "daily equal weight of stock-pair ordering error; strict maturity before each fold, then cutoff",
    "pair_ties": "equal returns are uninformative; tied predictions cost half",
    "rank_ties": "average percentile; top choice ties resolved by permanent identifier",
    "weight_ties": "smallest T02 weight, including the previous round winner",
    "weight_search": ["0, .25, .50, .75, 1", "within .25 of round one in .05 steps",
                      "within .05 of round two in .01 steps"],
    "minimum_informative_days": HISTORY_MIN, "fallback_t02_weight": 0.0,
    "interval": "20-session primary; synchronous blocks; two-sided familywise 95% Bonferroni",
    "decision_rule": "gross estimates and stability only; retain mixed baseline without an economic threshold",
    "evaluation_label_policy": "lock all three top choices first; use only dates with all three own labels",
    "classification": "exploratory_development_exposed",
}


def _verified(path, expected):
    if storage.file_hash(path) != expected:
        raise ValueError(f"Frozen development input failed checksum: {path}")
    return storage.read_lines(path)


def _admission(layout, cutoff):
    if cutoff != data.HARD_STOP:
        raise ValueError("T3 rank fusion requires the registered development cutoff")
    past = layout.path("analysis", "development", "t3", "next-32", PARENT, "report.json")
    source = storage.read(past)
    if (source["status"], source["run"], source["cutoff"], source["classification"]) != (
            "complete", PARENT, cutoff, "exploratory_development_exposed"):
        raise ValueError("Frozen T3 comparison identity or development scope disagrees")
    db = layout.path("training", "development", "research_trials.sqlite3")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        row = conn.execute(
            "SELECT d.spec, a.result FROM designs d JOIN attempts a ON d.id=a.design_id "
            "WHERE d.id=? AND d.stage='fit' AND a.status='completed' ORDER BY a.id LIMIT 1",
            (source["trial"],),
        ).fetchone()
    if row is None or json.loads(row[1])["run"] != PARENT:
        raise ValueError("Published T3 parent has no matching completed trial")
    binding = json.loads(row[0])["input"]
    direction = binding["baseline"]["parent"]["direction"]
    folds = source["training"]["folds"]
    anchors = binding["anchor_folds"]
    cutoff_at = methods._utc(cutoff, cutoff=True)
    if (len(folds) != PROTOCOL["fold_count"] or list(folds) != list(direction["folds"])
            or list(folds) != list(anchors) or direction["cutoff"] != cutoff
            or direction["evaluation_rank"] != TRADE_RANK
            or binding["anchor_data"] != source["data_id"]):
        raise ValueError("Frozen T3 parent lacks the original development folds or data identity")
    anchor = layout.path("analysis", "development", "t3", "sector-five", binding["anchor"], "report.json")
    if storage.file_hash(anchor) != binding["anchor_sha256"] or source["frozen_baseline"] != binding["anchor"]:
        raise ValueError("Frozen anchor identity or report hash disagrees")
    earliest, latest = (date.fromisoformat(d) for d in source["decision_interval"])
    if not earliest <= latest < cutoff_at.date():
        raise ValueError("Frozen parent interval exceeds development scope")
    starts = [methods._utc(f["start"]) for f in folds.values()]
    if starts != sorted(set(starts)) or not all(earliest <= s.date() <= latest for s in starts):
        raise ValueError("Frozen fold origins are not chronological and within development")
    if any(f["start"] != direction["folds"][name]["start"] for name, f in folds.items()):
        raise ValueError("T02 fold clocks differ from the frozen decision cohort")
    return source, binding, {"parent_run": PARENT, "parent_report_sha256": storage.file_hash(past),
                            "anchor_run": binding["anchor"], "anchor_report_sha256": binding["anchor_sha256"],
                            "data_id": source["data_id"], "cutoff": cutoff,
                            "source_hashes": pipeline._implementation(
                                "t3_rank_fusion", "t3_expanded_input", "t3_challenger", "t3_history", "data",
                                "t3_rank_evaluation", "t3_sector_five_evaluation", "t3_next_evaluation")}


def _cohort(layout, source, binding):
    cohorts = {}
    folds = source["training"]["folds"]
    origins = [methods._utc(receipt["start"]) for receipt in folds.values()]
    origins.append(methods._utc(source["cutoff"], cutoff=True))
    results = layout.path("results", "development", "t3", "next-32")
    reuse = source["training"]["reused_folds"]
    if set(reuse) - set(folds):
        raise ValueError("Unknown reused fold in T3 parent")
    for index, (fold, receipt) in enumerate(folds.items()):
        anchor_path = layout.path("results", "development", "t3", "sector-five", binding["anchor"],
                                  "round-2", fold, "calibrated", "forecasts.jsonl")
        anchor = binding["anchor_folds"][fold]
        frozen = _verified(anchor_path, anchor["raw"])
        if len(frozen) != anchor["rows"]:
            raise ValueError(f"Frozen anchor row count mismatch in {fold}")
        ref = {}
        for item in frozen:
            meta = item["cohort"]
            if meta["industry"] in ACTIVE:
                ref[item["sample_id"]] = item
        if fold in reuse:
            from pathlib import Path
            prior = Path(reuse[fold]["results"]).relative_to(results)
            if len(prior.parts) != 2 or prior.name != fold or len(prior.parts[0]) != 64:
                raise ValueError("Fold reuse does not identify the same result unit")
            run = prior.parts[0]
        else:
            run = PARENT
        raw_path = layout.path("results", "development", "t3", "next-32", run, fold, "raw.jsonl")
        raw = _verified(raw_path, receipt["raw_sha256"])
        if len(raw) != receipt["rows"] or len(raw) != len(ref):
            raise ValueError(f"T02 rows differ from frozen active-sector cohort in {fold}")
        for item in raw:
            key = item["sample_id"]
            previous = ref.pop(key)
            meta = previous["cohort"]
            if meta["industry"] != "XLK":
                continue
            decision = methods._utc(meta["decision_at"])
            execution, end = (methods._utc(meta[k]) for k in ("available_at", "end_at"))
            features = meta["features_available_at"]
            if (key in cohorts or not origins[index] <= decision < origins[index + 1]
                    or not decision < execution < end < origins[-1]
                    or not 1 <= meta["rank"] <= TRADE_RANK
                    or (features and methods._utc(features) > decision)):
                raise ValueError(f"Invalid frozen technology cohort in {fold}")
            mixed = previous["methods"].get("mixed", {}).get("relative")
            t02 = item["methods"].get("T02", {})
            second = t02.get("relative")
            if any(v is not None and not isfinite(v) for v in (mixed, second)):
                raise ValueError(f"Nonfinite technology score in {fold}")
            cohorts[key] = {**meta, "fold": fold, "mixed": mixed, "T02": second,
                            "history": t02.get("relative_asset_history_rows")}
        if ref:
            raise ValueError(f"Unmatched active-sector cohort in {fold}")
    return cohorts


def _outcomes(layout, source, binding, cohorts):
    loaded, delivery = t3_expanded_input.load(
        layout.data, source["cutoff"], expected_inventory=binding["baseline"]["parent"]["direction"]["daily_inventory"],
        include_unclassified=True,
    )
    if delivery["delivery_id"] != source["data_id"]:
        raise ValueError("Rebuilt development label delivery differs from frozen predictions")
    upper = methods._utc(source["cutoff"], cutoff=True)
    missing = set(cohorts)
    candidates = data._iter_loaded(loaded, 32, member_items=t3_challenger._member_items(loaded), independent_own=True)
    for sample in candidates:
        key = sample["sample_id"]
        if key not in cohorts:
            continue
        row = cohorts[key]
        if key not in missing or any(sample[k] != row[k] for k in (
                "asset", "decision_at", "available_at", "end_at", "rank")):
            raise ValueError("Rebuilt label identity differs from the locked candidate")
        own = sample["own_return"]
        maturity = methods._utc(sample["own_label_available_at"]) if own is not None else None
        if own is not None and (not isfinite(own) or not methods._utc(row["end_at"]) <= maturity < upper):
            raise ValueError("Rebuilt technology label exceeds the declared development clock")
        row.update(own=own, maturity=maturity)
        missing.remove(key)
    if missing:
        raise ValueError(f"Missing {len(missing)} locked technology candidates in the frozen label delivery")
    return sorted(loaded[2])


def _pools(cohorts):
    dates = defaultdict(list)
    for row in cohorts.values():
        dates[row["decision_at"][:10]].append(row)
    for day in sorted(dates):
        rows = dates[day]
        if len({r["asset"] for r in rows}) != len(rows) or len({r["fold"] for r in rows}) != 1:
            raise ValueError("Locked technology decision cross-section contains duplicated assets or mixed folds")
        common = [r for r in rows if r["mixed"] is not None and r["T02"] is not None]
        for arm in ARMS[:2]:
            percentiles = rank.percentiles(common, arm)
            for row in common:
                row[arm + "_rank"] = percentiles[row["asset"]]
        yield day, rows, common


def _pair_loss(rows):
    own = np.array([r["own"] for r in rows])
    first, second = np.triu_indices(len(rows), 1)
    informative = own[first] != own[second]
    first, second = first[informative], second[informative]
    count = len(first)
    if not count:
        return None, 0
    sign = np.sign(own[first] - own[second])
    points = np.array([[r["mixed_rank"], r["T02_rank"]] for r in rows])
    deltas = (points[first] - points[second]) * sign[:, None]
    weights = np.arange(WEIGHT_TICKS + 1)[:, None] / WEIGHT_TICKS
    margin = deltas[:, 0] + weights * (deltas[:, 1] - deltas[:, 0])
    tied = np.isclose(margin, 0, rtol=0, atol=1e-12)
    return np.mean((margin < 0) & ~tied, axis=1) + .5 * np.mean(tied, axis=1), count


def _learn(history, origin, cache):
    paths, pairs, stock_days, distinguishing = [], 0, 0, 0
    for day, pool in history.items():
        mature = [r for r in pool if r["maturity"] is not None and r["maturity"] < origin]
        count = len(mature)
        if day not in cache or cache[day][0] != count:
            cache[day] = (count, *_pair_loss(mature))
        _, loss, pair_count = cache[day]
        if loss is not None:
            paths.append(loss)
            distinguishing += int(np.ptp(loss) > 1e-12)
            pairs += pair_count
            stock_days += count
    audit = {"training_days": len(paths), "informative_days": distinguishing, "training_pairs": pairs,
             "training_stock_days": stock_days}
    if distinguishing < HISTORY_MIN:
        return {**audit, "weight": 0., "rounds": [], "fallback": "insufficient_informative_days"}
    losses = np.mean(paths, axis=0)
    best, rounds = 0, []
    for radius, step in ((100, 25), (25, 5), (5, 1)):
        grid = range(max(0, best - radius), min(WEIGHT_TICKS, best + radius) + 1, step)
        values = list(grid)
        best = min(values, key=lambda tick: (round(float(losses[tick]), 12), tick))
        rounds.append({"step": step / WEIGHT_TICKS, "tested": len(values), "weight": best / WEIGHT_TICKS,
                       "mean_daily_pair_loss": float(losses[best])})
    return {**audit, "weight": best / WEIGHT_TICKS, "rounds": rounds}


def _compare(selection, day, common, paths, splits):
    top = selection["selected"]
    scoreable = all(row["own"] is not None for row in top.values())
    selection["scoreable"] = scoreable
    history = top["T02"]["history"]
    phase = top["T02"]["signal_age_sessions"]
    signal = top["T02"]["signal_direction"]
    realization = top["T02"]["signal_realized_relative_change"]
    categories = ["history_unknown" if history is None else ("history_under_30" if history < 30 else "history_30_plus")]
    if phase is None or signal is None or realization is None:
        categories.append("signal_unavailable")
    elif phase == 0:
        categories.append("signal_onset")
    else:
        categories.append("signal_already_realized" if signal * realization > 0 else "signal_not_realized")
    if top["mixed"]["asset"] != top["T02"]["asset"]:
        categories.append("mixed_t02_disagreement")
    for new, base in COMPARISONS:
        a, b = top[base], top[new]
        key = f"{new}_vs_{base}"
        legs = paired._legs(a, b) if scoreable else None
        point = {"pair": [a["asset"], b["asset"]], "changed": a["asset"] != b["asset"],
                 "gross": paired._gross(legs) if legs is not None else None, "legs": legs}
        paths[key][day] = point
        for category in categories:
            splits[key][category][day] = point
    selection.update(slices=categories, common_pool=len(common))
    selection["selected"] = {arm: {k: row[k] for k in ("asset", "own", "mixed", "T02", "history")}
                             for arm, row in top.items()}


def _evaluate(folds, pools, cutoff, calendar, meter):
    history, cache, trace, receipts = {}, {}, [], {}
    coverage, paths = Counter(), defaultdict(dict)
    totals = {arm: [] for arm in ARMS}
    splits = defaultdict(lambda: defaultdict(dict))
    grouped = defaultdict(list)
    for item in pools:
        grouped[item[1][0]["fold"]].append(item)
    for name, fold in folds.items():
        start = methods._utc(fold["start"])
        training = _learn(history, start, cache)
        received = grouped[name]
        joint = 0
        for day, universe, common in received:
            coverage.update({"eligible_days": 1, "eligible_stock_days": len(universe),
                             "mixed_stock_days": sum(row["mixed"] is not None for row in universe),
                             "T02_stock_days": sum(row["T02"] is not None for row in universe),
                             "common_stock_days": len(common), "common_days": int(bool(common)),
                             "common_pair_days": int(len(common) >= 2),
                             "eligible_own_label_rows": sum(row["own"] is not None for row in universe)})
            item = {"day": day, "fold": name, "eligible_pool": len(universe), "common_pool": len(common)}
            if common:
                for row in common:
                    weight = training["weight"]
                    row["fusion"] = (1 - weight) * row["mixed_rank"] + weight * row["T02_rank"]
                top = {arm: rank.ordering(common, arm)[0] for arm in ARMS}
                item["selected"] = top
                _compare(item, day, common, paths, splits)
                joint += item["scoreable"]
                if item["scoreable"]:
                    for arm, row in top.items():
                        totals[arm].append(row["own"])
                history[day] = common
            trace.append(item)
        coverage["scoreable_days"] += joint
        receipts[name] = {**training, "start": fold["start"], "eligible_days": len(received),
                          "common_days": sum(bool(c) for _, _, c in received), "all_choices_scoreable_days": joint}
        if len(receipts) == 1:
            print(storage.encode({"status": "representative_fold_complete", "fold": name,
                                  "resources": meter.snapshot()}).decode(), flush=True)
    terminal = _learn(history, methods._utc(cutoff, cutoff=True), cache)
    reports = {}
    for key, points in paths.items():
        reports[key] = _pair_summary(points)
        reports[key]["sensitivity"] = paired._sensitivity(points, calendar)
        reports[key]["slices"] = {name: _pair_summary(series) for name, series in splits[key].items()}
    intervals = paired._bands(paths, list(paths), calendar, "gross")
    coverage["common_days_missing_locked_top_label"] = coverage["common_days"] - coverage["scoreable_days"]
    gross = {arm: {"days": len(rows), "mean_gross_bp": float(np.mean(rows) * 10000) if rows else None}
             for arm, rows in totals.items()}
    return receipts, terminal, dict(coverage), gross, reports, intervals, trace


def main():
    meter = JobMeter()
    layout, cutoff = pipeline.LAYOUT, pipeline.CUTOFF
    source, binding, identity = _admission(layout, cutoff)
    specification = {"input": identity, "protocol": {**PROTOCOL, "cutoff": cutoff}}
    with study.track(layout.scope("training", "development"), "fit", specification) as trial:
        run = trial.key
        training = layout.path("training", "development", "t3", FOLDER, run, "fit.json")
        results = layout.path("results", "development", "t3", FOLDER, run, "decisions")
        report = layout.path("analysis", "development", "t3", FOLDER, run, "report.json")
        print(storage.encode({"status": "registered", "run": run, "folds": len(source["training"]["folds"])}).decode(),
              flush=True)
        if report.is_file():
            old = storage.read(report)
            if (old["run"], old["training_sha256"], old["decisions_sha256"]) != (
                    run, storage.file_hash(training), storage.file_hash(results / "decisions.jsonl")):
                raise ValueError("Published T3 fusion report failed provenance verification")
            trial.result = {"status": "complete", "run": run, "report": str(report), "reused": True, "new_units": 0}
        else:
            then = perf_counter()
            cohort = _cohort(layout, source, binding)
            print(storage.encode({"status": "frozen_scores_verified", "technology_candidates": len(cohort),
                                  "elapsed_s": round(perf_counter() - then, 2)}).decode(), flush=True)
            calendar = _outcomes(layout, source, binding, cohort)
            receipts, terminal, coverage, gross, metrics, intervals, trace = _evaluate(
                source["training"]["folds"], list(_pools(cohort)), cutoff, calendar, meter)
            if not coverage.get("scoreable_days") or not terminal["rounds"]:
                raise ValueError("T3 fusion could not score frozen predictions and fit all three optimization rounds")
            fit = {"run": run, "specification": specification, "folds": receipts, "terminal": terminal,
                   "new_base_model_fits": 0}
            _report(training, fit)
            decision_hash = _write_verified(results, "decisions.jsonl", trace)
            _report(report, {"status": "complete", "run": run, "cutoff": cutoff,
                             "classification": PROTOCOL["classification"], "parent": identity,
                             "coverage": coverage, "fold_count": len(receipts), "decision_interval": [
                                 trace[0]["day"], trace[-1]["day"]], "terminal": terminal,
                             "gross_by_method": gross, "metrics": metrics, "intervals": intervals,
                             "training_sha256": storage.file_hash(training), "training": str(training),
                             "decisions_sha256": decision_hash, "decisions": str(results / "decisions.jsonl")})
            trial.result = {"status": "complete", "run": run, "report": str(report), "reused": False,
                            "elapsed_s": round(perf_counter() - then, 2), "resources": meter.snapshot()}
    print(storage.encode(trial.result).decode(), flush=True)


if __name__ == "__main__":
    main()
