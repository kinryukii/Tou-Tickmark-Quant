"""Evaluate initial T7 market timing against fixed budgets on an admitted development release."""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from random import Random
import re
from statistics import fmean, median

from tickmark import layout, storage


@dataclass(frozen=True)
class Pair:
    clock: str
    fold: int
    joint: bool
    baseline: dict
    unit: dict
    dynamic_return: float | None
    unit_return: float | None

    @property
    def scored(self):
        return self.dynamic_return is not None and self.unit_return is not None

    @property
    def dynamic_equity(self):
        return self.baseline["equity_weight"]

    @property
    def unit_equity(self):
        return self.unit["equity_weight"]


def require(value, message):
    if not value:
        raise ValueError(message)


def read_rows(folder, receipt, parent, cutoff):
    targets = {}
    status = {}
    for name, digest in receipt["files"].items():
        require(storage.file_hash(layout.safe_child(folder, name)) == digest, "Parent file hash mismatch")
    with (folder / "targets.jsonl").open("rb") as stream:
        for line in stream:
            target = json.loads(line)
            method = target["variant"]
            if method not in {"baseline", "fixed_t1", "optimized"}:
                continue
            require(target["scope"] == "development" and target["run_id"] == parent
                    and target["as_of"] == target["available_at"]
                    and target["as_of"][:10] < cutoff, "Unexpected target identity or date")
            status.setdefault(method, Counter())[target["allocation_status"]] += 1
            if method == "optimized":
                continue
            key = target["as_of"], method
            require(key not in targets, "Duplicate target")
            require(isclose(fsum(target["cash_reasons"].values()), target["cash_weight"], abs_tol=1e-10)
                    and isclose(target["cash_weight"] + target["equity_weight"], 1, abs_tol=1e-10),
                    "Unreconciled target")
            targets[key] = target

    rows = []
    limit = datetime.fromisoformat(cutoff).replace(tzinfo=timezone.utc)
    for score in storage.read_lines(folder / "paired_returns.jsonl"):
        clock = score["decision_at"]
        times = [datetime.fromisoformat(score[key]) for key in
                 ("decision_at", "entry_at", "valuation_at", "label_available_at")]
        require(times[0] < times[1] < times[2] <= times[3] < limit, "Outcome crossed cutoff")
        require(not rows or rows[-1].clock < clock, "Unordered parent scores")
        a, u = (targets.pop((clock, variant)) for variant in ("baseline", "fixed_t1"))
        require(a["fold"] == u["fold"] == score["fold"], "Target/score fold mismatch")
        joint = score["allocation_status"] == "joint_signal"
        dynamic, unit = (score["gross_returns"][v] for v in ("baseline", "fixed_t1"))
        row = Pair(clock, score["fold"], joint, a, u, dynamic, unit)
        if joint:
            # With identical T2/T3, upstream scaling must reproduce every stock including unused sleeves.
            scale = a["requested_equity_budget"]
            require(a["allocation_status"] == u["allocation_status"] == "allocated"
                    and set(a["asset_weights"]) == set(u["asset_weights"])
                    and all(isclose(weight, scale * u["asset_weights"][asset], abs_tol=1e-11)
                            for asset, weight in a["asset_weights"].items()),
                    "T2/T3 baskets differ on a joint date")
        if row.scored:
            require(joint and all(isfinite(x) for x in (dynamic, unit))
                    and isclose(dynamic, scale * unit, abs_tol=1e-11),
                    "Gross returns inconsistent with frozen zero-cash scaling")
        rows.append(row)
    require(not targets and len(rows) == receipt["oos_days"], "Missing parent decisions")
    return rows, status


def diagnose(rows):
    budgets = [r.baseline["requested_equity_budget"] for r in rows
               if r.baseline["requested_equity_budget"] is not None]
    reasons = {key: fmean(r.baseline["cash_reasons"].get(key, 0) for r in rows)
               for key in ("market", "no_scores", "no_positive_scores", "held_cash")}
    equity = fmean(r.dynamic_equity for r in rows)
    require(isclose(equity + fsum(reasons.values()), 1, abs_tol=1e-10), "Cash causes do not reconcile")
    return dict(days=len(rows), equity=equity, cash=reasons, all_cash=sum(r.dynamic_equity == 0 for r in rows),
                requested_mean=fmean(budgets), requested_median=median(budgets),
                requested_zero=budgets.count(0), requested_full=budgets.count(1),
                requested_partial=sum(0 < x < 1 for x in budgets))


def metrics(sample, how, *, prior, frozen=None):
    if how == "flat":
        sample = [r for r in sample if r.unit_equity > 0]
    if not sample or fsum(r.unit_equity for r in sample) == 0:
        return {}
    equity = fmean(r.dynamic_equity for r in sample)
    if frozen is not None:
        budget = frozen
    elif how == "matched":
        budget = equity / fmean(r.unit_equity for r in sample)
    elif how == "forward":
        budget = prior
    else:
        budget = equity
    require(0 <= budget <= 1 + 1e-10, "Benchmark outside long-only range")
    if how == "flat":
        control_equity = budget
        reference = [budget * (r.unit_return / r.unit_equity) for r in sample]
    else:
        control_equity = budget * fmean(r.unit_equity for r in sample)
        reference = [budget * r.unit_return for r in sample]
    diffs = [r.dynamic_return - b for r, b in zip(sample, reference)]
    return dict(days=len(sample), fixed_weight=budget, initial_equity=equity, reference_equity=control_equity,
                initial_return=fmean(r.dynamic_return for r in sample), reference_return=fmean(reference),
                mean_difference=fmean(diffs), median_difference=median(diffs),
                wins=sum(x > 1e-12 for x in diffs), ties=sum(abs(x) <= 1e-12 for x in diffs),
                losses=sum(x < -1e-12 for x in diffs))


def intervals(rows, prior):
    rng = Random(20261205)
    n = len(rows)
    draws = {name: [] for name in ("matched", "forward", "flat")}
    for _ in range(1500):
        indices = []
        for _ in range((n + 4) // 5):
            start = rng.randrange(n)
            indices.extend((start + i) % n for i in range(5))
        sample = [rows[i] for i in indices[:n] if rows[i].scored]
        for name, values in draws.items():
            result = metrics(sample, name, prior=prior)
            if result:
                values.append(result["mean_difference"])
    return {name: [sorted(values)[int(p * (len(values) - 1))] for p in (0.025, 0.975)]
            for name, values in draws.items()}


def run(project, parent, study):
    require(all(re.fullmatch("[0-9a-f]{64}", key) for key in (parent, study)), "Invalid release id")
    branch = ("development", "t7_position", "hierarchy", parent)
    path = (*branch, "timing", study)
    training = project.path("training", *path)
    recipe = storage.read(training / "registration.json")
    original = storage.read(project.path("training", *branch, "registration.json"))
    source = project.path("results", *branch)
    receipt = storage.read(source / "receipt.json")
    require(recipe["mode"] == "t7-initial-market-timing-attribution-v1" and recipe["scope"] == "development"
            and storage.digest(recipe) == study and storage.digest(original) == parent
            and recipe["parent"] == receipt["run_id"] == parent
            and receipt["scope"] == "development" and recipe["parent_files"] == receipt["files"]
            and recipe["cutoff"] == original["cutoff"] == receipt["cutoff"] <= "2026-01-01"
            and original["source_binding"]["cash_basis"] == "USD_zero_interest_proxy",
            "Development registration or zero-cash reference mismatch")
    prior_path = training / "prior-calibration" / "calibration.json"
    warm = storage.read(prior_path)
    first = receipt["first_outer_decision"]
    first_fold = storage.read_lines(source / "folds.jsonl")[0]
    require(warm["parent"] == parent and warm["registration"] == study
            and warm["n"] == first_fold["prior_sessions"] and warm["first"] == receipt["first_decision"]
            and warm["first"] <= warm["last"] < warm["first_outer_decision"] == first
            and 0 < warm["baseline_equity_sum"] <= warm["unit_equity_sum"],
            "Invalid pre-validation stock exposure calibration")
    prior = warm["baseline_equity_sum"] / warm["unit_equity_sum"]
    rows, statuses = read_rows(source, receipt, parent, recipe["cutoff"])
    joint = [r for r in rows if r.joint]
    scored = [r for r in rows if r.scored]
    names = ("matched", "forward", "flat")
    results = {name: metrics(scored, name, prior=prior) for name in names}
    bounds = intervals(rows, prior)
    for name in names:
        results[name]["difference_ci95"] = bounds[name]
    for name in ("matched", "flat"):
        require(isclose(results[name]["initial_equity"], results[name]["reference_equity"], abs_tol=1e-11),
                "Descriptive exposures failed to match")
    folds = {}
    for fold in sorted({r.fold for r in rows}):
        subset = [r for r in scored if r.fold == fold]
        folds[str(fold)] = {name: metrics(subset, name, prior=prior, frozen=results[name]["fixed_weight"])
                            for name in names}

    factors = {name: results[name]["fixed_weight"] for name in names}
    series = []
    for r in rows:
        record = dict(decision_at=r.clock, fold=r.fold, joint_signal=r.joint, scored=r.scored)
        for name in ("matched", "forward"):
            record[name + "_equity"] = factors[name] * r.unit_equity
            record[name + "_gross"] = None if not r.scored else factors[name] * r.unit_return
        record["flat_gross"] = (factors["flat"] * (r.unit_return / r.unit_equity)
                                if r.scored and r.unit_equity > 0 else None)
        series.append(record)

    result_dir = project.path("results", *path)
    analysis_dir = project.path("analysis", *path)
    storage.publish(result_dir, lambda folder: storage.write_lines(folder / "fixed_controls.jsonl", series))
    daily_file = result_dir / "fixed_controls.jsonl"
    require(storage.read_lines(daily_file) == series, "Published daily controls differ")
    artifact = dict(registration=study, parent=parent, calibration=str(prior_path),
                    calibration_sha256=storage.file_hash(prior_path), implementation=storage.file_hash(__file__),
                    controls=str(daily_file), controls_sha256=storage.file_hash(daily_file),
                    coverage=dict(oof=len(rows), joint=len(joint), scored=len(scored),
                                  missing_either_return=sum(not r.scored for r in joint),
                                  baseline_only=sum(r.dynamic_return is not None and r.unit_return is None for r in rows),
                                  folds=len(folds), first=rows[0].clock, last=rows[-1].clock),
                    exposures={k: diagnose(s) for k, s in (("oof", rows), ("joint", joint), ("paired", scored))},
                    corrected_allocation_status=statuses, prior_calibration=warm, comparisons=results,
                    fold_comparisons=folds,
                    interpretation="Gross five-session research targets, previously exposed development window. "
                    "Only the pre-validation fixed budget is known throughout OOF. Exact matching uses sample "
                    "exposures; the flat sensitivity rescales the funded sleeve on investable dates.")
    storage.publish(analysis_dir, lambda folder: storage.write(folder / "report.json", artifact))
    require(storage.read(analysis_dir / "report.json") == artifact, "Published analysis differs")
    return analysis_dir / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent")
    parser.add_argument("registration")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    project = layout.Layout.from_config(root, storage.read(root / "config" / "project.json"))
    print(run(project, args.parent, args.registration))
