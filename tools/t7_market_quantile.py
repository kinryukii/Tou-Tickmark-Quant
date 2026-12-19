"""Freeze a causal T1 percentile-budget path, then score it using the original T7 stock sleeve."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, time
import json
from math import fsum, isclose, isfinite
from pathlib import Path
import re
from statistics import fmean
from zoneinfo import ZoneInfo

from tickmark import layout, storage
from tools.t7_market_timing import Pair, require

MODE = "t7-market-forecast-expanding-percentile-v1"
NY = ZoneInfo("America/New_York")


def inputs(project, parent, study):
    require(all(re.fullmatch("[0-9a-f]{64}", v) for v in (parent, study)), "Invalid release identity")
    branch = ("development", "t7_position", "hierarchy", parent)
    path = (*branch, "timing", study)
    recipe = storage.read(project.path("training", *path, "registration.json"))
    original = storage.read(project.path("training", *branch, "registration.json"))
    source = project.path("results", *branch)
    receipt = storage.read(source / "receipt.json")
    require(storage.digest(recipe) == study and recipe["mode"] == MODE
            and receipt["run_id"] == recipe["parent"] == storage.digest(original) == parent
            and receipt["scope"] == original["scope"] == recipe["scope"] == "development"
            and recipe["parent_files"] == receipt["files"]
            and recipe["cutoff"] == original["cutoff"] == receipt["cutoff"] <= "2026-01-01"
            and original["source_binding"]["cash_basis"] == "USD_zero_interest_proxy",
            "Development registration or parent release mismatch")
    return path, recipe, original, source, receipt


def get_targets(source, receipt, parent):
    target_file = source / "targets.jsonl"
    require(storage.file_hash(target_file) == receipt["files"][target_file.name], "Corrupt original targets")
    dates = defaultdict(dict)
    with target_file.open("rb") as stream:
        for line in stream:
            target = json.loads(line)
            variant = target["variant"]
            if variant not in {"baseline", "fixed_t1"}:
                continue
            clock = target["as_of"]
            require(target["run_id"] == parent and target["scope"] == "development"
                    and target["available_at"] == clock and variant not in dates[clock]
                    and receipt["first_outer_decision"] <= clock <= receipt["last_outer_decision"]
                    and clock[:10] < receipt["cutoff"]
                    and datetime.fromisoformat(clock).astimezone(NY).time() == time(10, 30),
                    "Invalid T7 weight reference")
            dates[clock][variant] = target
    require(len(dates) == receipt["oos_days"] and all(len(v) == 2 for v in dates.values()),
            "Reference weights do not cover the OOF calendar")
    return dates


def fraction(signal):
    if signal["prediction"] is None:
        return None
    n, below, ties = (signal[k] for k in ("history_n", "below", "equal"))
    require(isfinite(signal["prediction"]) and 0 <= below <= below + ties <= n, "Invalid percentile inputs")
    return (below + .5 * ties) / n if n else .5


def target_path(signals, dates, threshold):
    # A positive fixed upstream budget changes every T2/T3 dollar amount by the same factor.
    # Represent the holdings by a date in the original unit-budget release plus one scalar.
    base_clock, multiplier, equity = None, 0., 0.
    for s in signals:
        clock = s["decision_at"]
        original, unit = (dates[clock][v] for v in ("baseline", "fixed_t1"))
        q = fraction(s)
        source_value = s["prediction"]
        parent_budget = original["requested_equity_budget"]
        require((q is None and parent_budget is None) or (q is not None and parent_budget is not None
                and isclose(min(1., max(0., source_value / threshold)), parent_budget, abs_tol=1e-12)),
                "Raw T1 prediction failed to reproduce the original initial market budget")
        if q is not None:
            require(datetime.fromisoformat(s["forecast_decision_at"]) <= datetime.fromisoformat(s["available_at"])
                    <= datetime.fromisoformat(clock), "Signal was not available at allocation")
        if q is None:
            status = "missing_market"
        elif q == 0:
            status = "allocated"
            base_clock, multiplier, equity = None, 0., 0.
        elif unit["allocation_status"] == "allocated":
            status = "allocated"
            base_clock, multiplier, equity = clock, q, q * unit["equity_weight"]
            require(isclose(equity, fsum(q * w for w in unit["asset_weights"].values()), abs_tol=1e-12),
                    "Scaled stock vector does not reconcile")
        else:
            status = unit["allocation_status"]
            require(status in {"missing_sectors", "missing_stocks"}, "Unexpected unit portfolio status")
        require(0 <= equity <= 1, "Invalid stock exposure")
        yield dict(s, fold=unit["fold"], budget=q, allocation_status=status,
                   unit_basket_at=base_clock, unit_multiplier=multiplier, equity_weight=equity,
                   cash_weight=1. - equity, unit_equity_weight=unit["equity_weight"],
                   joint=source_value is not None and unit["allocation_status"] == "allocated")


def freeze(project, parent, study):
    from tools import t7_market_forecast_history as forecasts

    path, recipe, original, source, receipt = inputs(project, parent, study)
    folder = project.path("results", *path, "weights")
    def build(dest):
        dates = get_targets(source, receipt, parent)
        clocks = sorted(dates)
        signals = forecasts.forecast_history(project, original["source_binding"], clocks)
        states = list(target_path(signals, dates, original["optimization"]["baseline"]["market_threshold"]))
        require([r["decision_at"] for r in states] == clocks, "Forecasts and T7 clocks disagree")
        storage.write_lines(dest / "targets.jsonl", states)
        storage.write(dest / "receipt.json", dict(registration=study, parent=parent, decisions=len(states),
                      first=clocks[0], last=clocks[-1], reference_variant="fixed_t1",
                      parent_targets_sha256=recipe["parent_files"]["targets.jsonl"],
                      sha256=storage.file_hash(dest / "targets.jsonl"),
                      code={k:storage.file_hash(f) for k,f in
                            (("weights", __file__), ("forecast_history", forecasts.__file__))}))
    storage.publish(folder, build)
    saved = storage.read(folder / "receipt.json")
    require(saved["parent"] == parent and saved["registration"] == study and saved["decisions"] == receipt["oos_days"]
            and saved["parent_targets_sha256"] == recipe["parent_files"]["targets.jsonl"]
            and storage.file_hash(folder / "targets.jsonl") == saved["sha256"], "Invalid weight freeze")
    return folder


def score(project, parent, study):
    from tools import t7_market_quantile_stats as stats

    path, recipe, original, source, receipt = inputs(project, parent, study)
    folder = freeze(project, parent, study)
    frozen = storage.read_lines(folder / "targets.jsonl")
    weight_receipt = storage.read(folder / "receipt.json")
    file = source / "paired_returns.jsonl"
    require(storage.file_hash(file) == recipe["parent_files"][file.name], "Invalid frozen parent outcomes")
    pairs, valuations, daily = [], {}, []
    for r, obs in zip(frozen, storage.read_lines(file), strict=True):
        clock = r["decision_at"]
        times = [datetime.fromisoformat(obs[k]) for k in
                 ("decision_at", "entry_at", "valuation_at", "label_available_at")]
        require(clock == obs["decision_at"] and r["fold"] == obs["fold"]
                and r["joint"] == (obs["allocation_status"] == "joint_signal")
                and times[0] < times[1] < times[2] <= times[3] and times[3].date().isoformat() < recipe["cutoff"],
                "Parent return clocks or signal support disagree")
        unit = obs["gross_returns"]["fixed_t1"]
        require(unit is None or (r["joint"] and isfinite(unit)), "Unexpected parent score")
        value = None
        if r["joint"]:
            require(r["allocation_status"] == "allocated", "Qualified date paused")
            if unit is not None:
                value = r["budget"] * unit
            elif r["equity_weight"] == 0:
                value = 0.
        p = Pair(clock, r["fold"], r["joint"], r, {"equity_weight":r["unit_equity_weight"]}, value, unit)
        pairs.append(p)
        valuations[clock] = times[2].astimezone(NY).date().isoformat()
        daily.append(dict(decision_at=clock, fold=p.fold, gross_return=value, paired=p.scored))
    start, end = recipe["periods"]["focus"]
    summary = stats.summarize(pairs, start, end, valuation_dates=valuations)
    known = [r for r in frozen if r["budget"] is not None]
    paired = [p for p in pairs if p.scored]
    full = summary["periods"]["full"]["matched"]
    require(isclose(fmean(p.dynamic_equity for p in paired), full["reference_equity"], abs_tol=1e-12),
            "Full-period matched exposure differs")
    for d, p in zip(daily, pairs):
        d["reference_gross_full_budget"] = full["fixed_weight"] * p.unit_return if p.scored else None
    output = project.path("results", *path, "evaluation")
    storage.publish(output, lambda directory: storage.write_lines(directory / "paired.jsonl", daily))
    require(storage.read_lines(output / "paired.jsonl") == daily, "Conflicting daily evaluation")
    exposures = {}
    for name, subset in (("all", frozen), ("joint", [r for r in frozen if r["joint"]]),
                         ("paired", [p.baseline for p in paired])):
        budgets = [r["budget"] for r in subset if r["budget"] is not None]
        exposures[name] = dict(days=len(subset), equity=fmean(r["equity_weight"] for r in subset),
                               mean_budget=fmean(budgets), all_cash=sum(r["equity_weight"]==0 for r in subset))
    analysis = project.path("analysis", *path)
    result = dict(registration=study, parent=parent, scope=recipe["scope"], cutoff=recipe["cutoff"],
                  evidence=recipe["exposure"], reference=recipe["comparison"], method=recipe["mapping"],
                  weights_path=str(folder / "receipt.json"), weight_receipt=weight_receipt,
                  daily_path=str(output / "paired.jsonl"), daily_sha256=storage.file_hash(output / "paired.jsonl"),
                  statistics_sha256=storage.file_hash(stats.__file__), exposure=exposures,
                  coverage=dict(oof=len(pairs), paired=len(paired), joint=sum(p.joint for p in pairs),
                                allocation_status=Counter(r["allocation_status"] for r in frozen),
                                first_history_n=known[0]["history_n"], last_history_n=known[-1]["history_n"],
                                distinct_used_forecasts=len({(r["forecast_decision_at"],r["available_at"]) for r in known})),
                  statistics=summary)
    storage.publish(analysis, lambda directory: storage.write(directory / "report.json", result))
    require(storage.read(analysis / "report.json") == result, "Conflicting published analysis")
    return analysis / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument("parent")
    parser.add_argument("study")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    project = layout.Layout.from_config(root, storage.read(root / "config" / "project.json"))
    print((freeze if args.action == "freeze" else score)(project, args.parent, args.study))
