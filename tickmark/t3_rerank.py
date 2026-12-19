"""Re-rank frozen T3 scores on the point-in-time top 150, with a conditional rolling fit."""

import argparse
from collections import Counter
import heapq
import json
from pathlib import Path
import shutil
from statistics import mean
from typing import NamedTuple

from . import data, pipeline, storage, study, t3_rank_evaluation
from . import t3_rerank_benchmark, t3_rerank_inputs, t3_rerank_kernel
from .layout import safe_child
from .resources import JobMeter
from .t3_nomination import TRADE_RANK
from .t3_rff import _identity
from .t3_rff_evaluation import REPLICATES, ROUND_TRIP_BPS, _block_confidence


DEFAULT_RFF_RUN = "49804576dc586dace894df4e4be6c0fbf5f9cb953e6fc096174b5be69467733b"
NAME = "t3-frozen-rff-top-150-v1"
FOLDER = "frozen-rff-rerank"
EQUAL, LEARNED, RFF, LEGACY, QUARTER, HALF, THREE_QUARTERS = range(7)
ARMS = ("equal", "learned", "rff", "legacy_rff_overlay", "alpha_025", "alpha_050", "alpha_075")
GRID = (EQUAL, QUARTER, HALF, THREE_QUARTERS, RFF)
FROZEN_PAIRS = ((LEARNED, EQUAL), (RFF, EQUAL), (RFF, LEARNED), (LEGACY, EQUAL))
COSTS = tuple(ROUND_TRIP_BPS)
PRIMARY_COST = "high"
MIB = 1024 ** 2

PROTOCOL = {
    "target": "T3", "name": NAME, "classification": "exposed_development_historical_bar_proxy",
    "cohort": f"published point-in-time 13F ranks 1–{TRADE_RANK}",
    "reference_cohort": "identical frozen OOF universe before applying the rank cap",
    "sleeves": "one equal fixed sleeve per full-cohort equal-scoreable industry; empty scoped sleeve stays empty",
    "comparability": "on incompatible finite coverage, keep the reference pick as in the frozen study",
    "rolling_comparability": "evaluate the actual target and controls after each falls back to equal for coverage mismatch",
    "signal": "group average-tie percentiles of frozen equal and raw RFF; permanent security ID breaks ties",
    "alpha_grid": (0, 0.25, 0.5, 0.75, 1),
    "gate": "fit only if date-equal scoped raw RFF minus equal net is positive at high cost",
    "original_rff_contrast": "legacy fixed 1/3 score overlay minus equal also reported on both cohorts",
    "costs_round_trip_bps": ROUND_TRIP_BPS,
    "outcome": "same pick cancels; switch uses own five-session total-return difference, then peer-relative fallback",
    "eligibility": "all fixed sleeves paired per date; all alpha objectives paired on common fit dates",
    "fitting": "expanding maturity queue: at each frozen validation start use only earlier fully mature dates",
    "tie_and_warmup": "prefer smaller alpha on ties; start at alpha zero with no eligible history",
    "final_fit": "all complete and mature common development dates, subject to the earlier registered source cutoff",
    "turnover": "one-way turnover of consecutive equal-sleeve stock-plus-cash target weights; no fill claim",
    "test": "formal test domain untouched; prior development exposure retained",
}


class Outcome(NamedTuple):
    gross: float | None
    switches: int
    fallbacks: int
    empty: int
    maturity: str


def _applied_choice(picks, method):
    index, support = picks[method]
    original, equal_support = picks[EQUAL]
    return (original, True) if support != equal_support else (index, False)


def _paired(group, picks, candidate, reference, end, *, rolling):
    if rolling:
        original, reference_fallback = _applied_choice(picks, reference)
        variant, candidate_fallback = _applied_choice(picks, candidate)
        fallback = reference_fallback or candidate_fallback
    else:
        original, support = picks[reference]
        variant, other_support = picks[candidate]
        fallback = support != other_support
        if fallback:
            variant = original
    if original is None or variant == original:
        return Outcome(0.0, 0, int(fallback), int(original is None), end)
    a, b = group[variant], group[original]
    for field in (5, 6):
        if a[field] is not None and b[field] is not None:
            if a[7] is None or b[7] is None:
                raise ValueError("Scored five-session outcomes must carry label maturity")
            return Outcome(1e4 * (a[field] - b[field]), 1, 0, 0, max(end, a[7], b[7]))
    return Outcome(None, 1, 0, 0, end)


def _day(groups, picks, pairs, end, *, rolling=False):
    result = {}
    for candidate, reference, key in pairs:
        sleeves = [_paired(group, methods, candidate, reference, end, rolling=rolling)
                   for group, methods in zip(groups, picks, strict=True)]
        complete = bool(sleeves) and all(row.gross is not None for row in sleeves)
        result[key] = Outcome(mean(row.gross for row in sleeves) if complete else None,
                              sum(row.switches for row in sleeves), sum(row.fallbacks for row in sleeves),
                              sum(row.empty for row in sleeves),
                              max((row.maturity for row in sleeves), default=end))
    return result


def _pairs(pairs):
    return tuple((a, b, f"{ARMS[a]}-{ARMS[b]}") for a, b in pairs)


def _net(value, slots, scenario):
    if value.gross is None:
        return None
    return value.gross - ROUND_TRIP_BPS[scenario] * value.switches / slots


def _summarize(path, keys, *, intervals=True):
    labels = [f"{key}/{cost}" for key in keys for cost in COSTS]
    samples = [[row["net"][adjustment] for adjustment in labels] for row in path]
    return {
        "decision_dates": len(path),
        "comparisons": {
            label: {"mean_net_bps": mean(valid) if valid else None, "paired_dates": len(valid)}
            for label, column in zip(labels, zip(*samples, strict=True) if samples else [()] * len(labels),
                                     strict=True)
            for valid in [[value for value in column if value is not None]]
        },
        "paired_date_block_intervals": _block_confidence(samples, labels, REPLICATES) if path and intervals else {},
    }


def _row(decision, fold, slots, outcomes):
    return {
        "decision_at": decision, "fold": fold, "fixed_industry_slots": slots,
        "net": {f"{key}/{cost}": _net(value, slots, cost)
                for key, value in outcomes.items() for cost in COSTS},
        "switches": {key: value.switches for key, value in outcomes.items()},
        "pool_fallbacks": {key: value.fallbacks for key, value in outcomes.items()},
        "empty_reference_slots": {key: value.empty for key, value in outcomes.items()},
    }


def _kernel_input(groups):
    return tuple(tuple(row[:5] for row in group) for group in groups)


def _freeze(days, stage):
    full, inside, retained = [], [], []
    coverage = Counter()
    pairs = _pairs(FROZEN_PAIRS)
    for decision, end, fold, industry_groups in days:
        groups = tuple(group for _, group in industry_groups)
        choices = next(t3_rerank_kernel.solve((_kernel_input(groups),), stage, blend=False))
        active = tuple(i for i, (original, _) in enumerate(choices) if original[EQUAL][0] is not None)
        active_groups = tuple(groups[i] for i in active)
        n_slots = len(active)
        for scope, target in enumerate((full, inside)):
            selected = tuple(choices[i][scope] for i in active)
            target.append(_row(decision, fold, n_slots, _day(active_groups, selected, pairs, end)))
        top = tuple((industry_groups[i][0], tuple(row for row in groups[i] if 1 <= row[1] <= TRADE_RANK))
                    for i in active)
        retained.append((decision, end, fold, top))
        coverage["source_candidate_rows"] += sum(map(len, groups))
        coverage["in_top150_rows"] += sum(1 <= row[1] <= TRADE_RANK for group in groups for row in group)
        coverage["top150_mature_label_rows"] += sum(
            1 <= row[1] <= TRADE_RANK and row[7] is not None for group in groups for row in group
        )
        coverage["top150_common_equal_rff_score_rows"] += sum(
            1 <= row[1] <= TRADE_RANK and row[2] is not None and row[4] is not None
            for group in groups for row in group
        )
        coverage["top150_active_sleeve_rows"] += sum(len(group) for _, group in top)
        coverage["active_fixed_slots"] += n_slots
        coverage["empty_top150_fixed_slots"] += sum(not group for _, group in top)
    if not full:
        raise ValueError("No frozen development decision dates")
    return full, inside, retained, dict(coverage)


def _pool_sensitivity(full, inside):
    keys = [key for _, _, key in _pairs(FROZEN_PAIRS)]
    labels = [f"{key}/{cost}" for key in keys for cost in COSTS]
    paired_full, paired_inside, delta = [], [], []
    for before, after in zip(full, inside, strict=True):
        if before["decision_at"] != after["decision_at"] or before["fixed_industry_slots"] != after["fixed_industry_slots"]:
            raise ValueError("Pool attribution requires matched decision dates and fixed slots")
        dates = {key: (before["net"][key], after["net"][key]) for key in labels}
        dates = {key: (a, b) if a is not None and b is not None else (None, None)
                 for key, (a, b) in dates.items()}
        paired_full.append({"net": {key: a for key, (a, _) in dates.items()}})
        paired_inside.append({"net": {key: b for key, (_, b) in dates.items()}})
        delta.append({"net": {key: b - a if a is not None else None for key, (a, b) in dates.items()}})
    return {
        "full_frozen": _summarize(full, keys), "top150_frozen": _summarize(inside, keys),
        "full_frozen_on_matched_dates": _summarize(paired_full, keys, intervals=False)["comparisons"],
        "top150_frozen_on_matched_dates": _summarize(paired_inside, keys, intervals=False)["comparisons"],
        "top150_minus_full_on_matched_dates": _summarize(delta, keys),
    }


def _mature(queue, totals, count, origin):
    while queue and queue[0][0] < origin:
        _, _, scores = heapq.heappop(queue)
        for col, value in enumerate(scores):
            totals[col] += value
        count += 1
    return count


def _weight(totals):
    return max(range(len(GRID)), key=totals.__getitem__)


def _prediction_rows(decision, end, fold, groups, choices, weight):
    selected_method = GRID[weight]
    for (industry, group), methods in zip(groups, choices, strict=True):
        winner, fallback = _applied_choice(methods, selected_method)
        applied = EQUAL if fallback else selected_method
        if applied in (EQUAL, RFF):
            field = 2 if applied == EQUAL else 4
            scores = t3_rank_evaluation.percentiles(
                [{"asset": row[0], "signal": row[field]} for row in group], "signal"
            )
        else:
            scores = {group[index][0]: score for index, score in
                      t3_rerank_kernel.interior_scores(tuple(row[:5] for row in group), weight)}
        for i, row in enumerate(group):
            score = scores.get(row[0])
            yield dict(asset=row[0], decision_at=decision, end_at=end, fold=fold, industry=industry,
                       rank=row[1], planned_alpha=weight / 4, applied_alpha=0 if fallback else weight / 4,
                       score=score, unit="peer_rank_percentile", selected=i == winner,
                       missing_reason="no_frozen_input_score" if score is None else None)


def _target(groups, picks, method):
    if not groups:
        return {"cash": 1.0}
    weight = 1 / len(groups)
    target = Counter()
    for group, methods in zip(groups, picks, strict=True):
        index, _ = _applied_choice(methods, method)
        if index is not None:
            target[group[index][0]] += weight
    target["cash"] = 1 - sum(target.values())
    return target


def _turnover(before, after):
    return 0.5 * sum(abs(before.get(asset, 0.0) - after.get(asset, 0.0))
                     for asset in before.keys() | after.keys())


def _rolling(days, stage, cutoff, predicted, audit):
    queue, path, folds = [], [], []
    totals = [0.0] * len(GRID)
    previous_fold, eligible, ever_eligible = None, 0, 0
    weight = 0
    prior_targets = None
    for decision, end, fold, industry_groups in days:
        groups = tuple(group for _, group in industry_groups)
        choices = next(t3_rerank_kernel.solve((_kernel_input(groups),), stage, blend=True))
        picks = tuple(inside for _, inside in choices)
        if fold != previous_fold:
            eligible = _mature(queue, totals, eligible, decision)
            weight = _weight(totals)
            scores = [value / eligible for value in totals] if eligible else None
            folds.append(dict(fold=fold, validation_start=decision, mature_fit_dates=eligible,
                              alpha=weight / 4, fit_objective_net_bps=scores))
            previous_fold = fold
        grid_pairs = tuple((arm, EQUAL, str(i)) for i, arm in enumerate(GRID))
        training = _day(groups, picks, grid_pairs, end)
        objectives = tuple(_net(training[str(i)], len(groups), PRIMARY_COST) for i in range(len(GRID)))
        if all(value is not None for value in objectives):
            maturity = max(day.maturity for day in training.values())
            heapq.heappush(queue, (maturity, decision, objectives))
            ever_eligible += 1
        test_pairs = tuple((GRID[weight], arm, f"rolling-{ARMS[arm]}") for arm in (EQUAL, LEARNED, RFF))
        row = _row(decision, fold, len(groups), _day(groups, picks, test_pairs, end, rolling=True))
        targets = {name: _target(groups, picks, method) for name, method in
                   (("rolling", GRID[weight]), ("equal", EQUAL), ("learned", LEARNED), ("rff", RFF))}
        row["target_turnover"] = ({name: _turnover(prior_targets[name], target)
                                   for name, target in targets.items()} if prior_targets is not None else None)
        prior_targets = targets
        path.append(row)
        if groups:
            for row in _prediction_rows(decision, end, fold, industry_groups, picks, weight):
                predicted.write(storage.encode(row) + b"\n")
    final_count = _mature(queue, totals, eligible, cutoff)
    if not final_count:
        raise ValueError("Positive frozen gate had no jointly mature dates for the registered alpha grid")
    keys = [f"rolling-{ARMS[arm]}" for arm in (EQUAL, LEARNED, RFF)]
    validation = _summarize(path, keys)
    interior = {item["fold"] for item in folds if 0 < item["alpha"] < 1}
    interior_path = [row for row in path if row["fold"] in interior]
    validation["interior_alpha_validation"] = _summarize(interior_path, keys)
    comparison_days = [row["target_turnover"] for row in interior_path if row["target_turnover"] is not None]
    savings = {name: mean(day[name] - day["rolling"] for day in comparison_days) if comparison_days else None
               for name in ("learned", "rff")}
    validation["interior_alpha_validation"]["mean_one_way_turnover_saved"] = savings
    final_weight = _weight(totals)
    validator = validation["interior_alpha_validation"]["comparisons"]
    vs_equal = validator[f"rolling-equal/{PRIMARY_COST}"]["mean_net_bps"]
    def improves(name):
        net = validator[f"rolling-{name}/{PRIMARY_COST}"]["mean_net_bps"]
        turnover = savings[name]
        return (net is not None and net > 0) or (turnover is not None and turnover > 0)

    retained = (0 < final_weight < 4 and vs_equal is not None and vs_equal > 0
                and all(improves(name) for name in ("learned", "rff")))
    audit.update(
        folds=folds, rolling_validation=validation, final_alpha=final_weight / 4,
        final_fit_mature_dates=final_count, grid_scoreable_dates=ever_eligible,
        final_grid_high_cost_net_bps=[value / final_count for value in totals],
        interior_supported_on_net_or_target_turnover=retained,
        # The rolling evidence is historical and the account/turnover evidence remains separate.
        strategy_adoption="retain_existing_fusion",
        daily_rows=path,
    )


def _implementation():
    modules = (t3_rerank_inputs, t3_rerank_kernel, t3_rerank_benchmark)
    return {Path(path).name: storage.file_hash(path) for path in
            [__file__, *(m.__file__ for m in modules)]}


def _benchmark_path(layout, identity):
    return layout.path("training", "engineering", "t3", FOLDER, _identity(identity), "benchmark.json")


def publish_benchmark(layout):
    modules = (t3_rerank_kernel, t3_rerank_benchmark)
    implementation = {Path(m.__file__).name: storage.file_hash(m.__file__) for m in modules}
    result = {"implementation": implementation, **t3_rerank_benchmark.benchmark()}
    identity = storage.digest(result)
    receipt = _benchmark_path(layout, identity)
    if not receipt.is_file():
        storage.atomic_write(receipt, result)
    return dict(benchmark_id=identity, receipt=str(receipt), selected_stage=result["selected_stage"])


def _read_benchmark(layout, identity, implementation):
    result = storage.read(_benchmark_path(layout, identity))
    rounds = result["rounds"]
    if (storage.digest(result) != identity
            or result["implementation"] != {name: implementation[name] for name in result["implementation"]}
            or set(result["implementation"]) != {"t3_rerank_kernel.py", "t3_rerank_benchmark.py"}
            or [row["stage"] for row in rounds] != list(range(6))
            or any(row["digests"] != rounds[0]["digests"] for row in rounds)):
        raise ValueError("Benchmark must verify all five equivalent optimization rounds for the current code")
    return result


def _resources(layout, binding, meter, peak):
    available = meter.snapshot().get("system_available_physical_bytes")
    estimated = peak + binding["rows"] * 512 + 512 * MIB
    if available is None or available < estimated:
        raise RuntimeError(f"Available RAM {available} bytes is below required {estimated} bytes")
    for root in (layout.results, layout.training, layout.analysis):
        if shutil.disk_usage(root).free < max(256 * MIB, binding["rows"] * 768):
            raise RuntimeError(f"Insufficient space in project output root {root}")
    return {"estimated_peak_commit_bytes": estimated, "system_available_physical_bytes": available}


def run(layout, rff_id, benchmark_id):
    implementation = _implementation()
    bench = _read_benchmark(layout, benchmark_id, implementation)
    stage = bench["selected_stage"]
    meter = JobMeter()
    binding = t3_rerank_inputs.admit(layout, rff_id, min(pipeline.CUTOFF, data.HARD_STOP))
    cutoff = binding["cutoff"]
    resource_check = _resources(layout, binding, meter, bench["rounds"][stage]["resources"]["job_peak_commit_bytes"])
    spec = dict(protocol=PROTOCOL, cutoff=cutoff, frozen_rff_run=rff_id, baseline_run=binding["baseline_id"],
                delivery=binding["delivery_id"], folds=binding["fold_count"], benchmark=benchmark_id,
                optimization_stage=stage, implementation=implementation)
    identity = storage.digest(spec)
    scope = layout.scope("training", "development")
    train = layout.path("training", "development", "t3", FOLDER, identity)
    results = layout.path("results", "development", "t3", FOLDER, identity)
    analysis = layout.path("analysis", "development", "t3", FOLDER, identity, "summary.json")
    for suffix in ("", "-journal", "-wal", "-shm"):
        safe_child(scope, "research_trials.sqlite3" + suffix)
    with study.track(scope, "fit", spec) as trial:
        print(json.dumps(dict(status="registered", run_id=identity, trial=trial.key, cutoff=cutoff,
                              baseline=binding["baseline_id"], folds=binding["fold_count"],
                              optimization_stage=stage, **resource_check)), flush=True)
        if analysis.is_file():
            saved = storage.read(analysis)
            if saved["run_id"] != identity or storage.digest(saved["spec"]) != identity:
                raise ValueError("Published analysis does not match the registered input or method")
            for artifact in saved["artifacts"]:
                if storage.file_hash(Path(artifact["path"])) != artifact["sha256"]:
                    raise ValueError("Published artifact checksum differs")
            trial.result = {"run_id": identity, "status": saved["status"], "report": str(analysis), "reused": True}
            return trial.result
        full, inside, bounded, coverage = _freeze(t3_rerank_inputs.iter_days(layout, binding), stage)
        pool = _pool_sensitivity(full, inside)
        primary = pool["top150_frozen"]["comparisons"][f"rff-equal/{PRIMARY_COST}"]
        gate = primary["mean_net_bps"]
        status = "gate_no_scoreable_dates" if gate is None else "gate_failed" if gate <= 0 else "trained"
        print(json.dumps(dict(status="gate_evaluated", decision=status, **primary, coverage=coverage,
                              resources=meter.snapshot())), flush=True)
        audit = {}
        artifacts = []
        # Build date paths and new OOF scores together, publish only after a complete run.
        def build(staging):
            storage.write_lines(staging / "frozen_daily.jsonl",
                                (dict(full=f, top150=t) for f, t in zip(full, inside, strict=True)))
            if status == "trained":
                with (staging / "oof_ranks.jsonl").open("wb") as predictions:
                    _rolling(bounded, stage, cutoff + "T00:00:00+00:00", predictions, audit)
                storage.write_lines(staging / "rolling_daily.jsonl", audit.pop("daily_rows"))
                storage.write(staging / "fit_receipt.json", audit)

        if not storage.publish(results, build) and status == "trained":
            audit = storage.read(safe_child(results, "fit_receipt.json"))
        for filename in ("frozen_daily.jsonl", "oof_ranks.jsonl", "rolling_daily.jsonl", "fit_receipt.json"):
            path = safe_child(results, filename)
            if path.is_file():
                artifacts.append(dict(path=str(path), sha256=storage.file_hash(path)))
        if status == "trained":
            weight = safe_child(train, "weight.json")
            model = dict(run_id=identity, **{key: audit[key] for key in (
                "final_alpha", "final_fit_mature_dates", "final_grid_high_cost_net_bps",
                "folds", "strategy_adoption")})
            if not weight.is_file():
                storage.atomic_write(weight, model)
            elif storage.digest(storage.read(weight)) != storage.digest(model):
                raise ValueError("Published final weight differs from the registered fit")
            artifacts.append(dict(path=str(weight), sha256=storage.file_hash(weight)))
        outcome = dict(run_id=identity, spec=spec, trial=trial.key, status=status, gate=primary,
                       coverage=coverage, pool_comparison=pool, rolling=audit, artifacts=artifacts,
                       resources=meter.snapshot(), minimum_use_funds_usd=None)
        storage.atomic_write(analysis, outcome)
        trial.result = dict(run_id=identity, status=status, report=str(analysis), coverage=coverage,
                            high_cost_gate_net_bps=gate, final_alpha=audit.get("final_alpha"),
                            final_fit_mature_dates=audit.get("final_fit_mature_dates"))
        return trial.result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("benchmark", "run"))
    parser.add_argument("--frozen-rff", default=DEFAULT_RFF_RUN)
    parser.add_argument("--benchmark")
    args = parser.parse_args()
    if args.action == "benchmark":
        result = publish_benchmark(pipeline.LAYOUT)
    else:
        if not args.benchmark:
            parser.error("--benchmark is required to run the registered comparison")
        result = run(pipeline.LAYOUT, _identity(args.frozen_rff), _identity(args.benchmark))
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()

