"""Two-session smoothing of the frozen T3 equal A/B peer ranking."""
import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from random import Random
from statistics import mean, median
from time import perf_counter

import joblib
import numpy as np

from . import data, evaluation, methods, storage, study, t3_challenger, t3_expanded_input, t3_history
from . import t3_dual_label_evaluation, t3_nomination, t3_rff_evaluation
from .layout import Layout, safe_child
from .resources import JobMeter
from .t3_dual_label_evaluation import Candidate, _comparison, _finite, _gross, _select
from .t3_nomination import TRADE_RANK
from .t3_rff_evaluation import REPLICATES, ROUND_TRIP_BPS, _block_confidence


NAME = "peer-rank-two-day"
CUTOFF = "2026-01-01"
ARMS = ("original", "smooth")
CONTRAST = "smooth_minus_original"
SOURCES = {
    "frozen": ("historical", "dc5e7b0b15e4b527f29da89e2cdadd8fc7b7c0888feb80b519fc8e969ca42b63"),
    "expanded": ("challenger", "6cc4371e69b9dd78df26d4bd8b9d3684167eb072dce2e3df4ed7667d88644936"),
}
FINAL = "2b68fae99b62c916847df3728100ca0e2eb286a796fbdde78ba7588eebf3efde"
PROTOCOL = {
    "target": "T3", "study": NAME, "cutoff_exclusive": CUTOFF, "trade_rank": TRADE_RANK,
    "primary": "frozen A/B; expanded same-estimator A/B is secondary",
    "weights": {"A": .5, "B": .5, "today_rank": .5, "previous_session_rank": .5},
    "ranking": "same-day classified Top150 scored group; average tied percentiles; stable security ID wins ties",
    "history": "previous market session; require same permanent ID and industry; missing reverts to today",
    "selection": "one equal-weight slot per original-scoreable industry, identical arms",
    "outcome": "next open to fifth close; actual selected stock return difference, relative fallback as in original study",
    "cost": "approximate turnover-credit proxy: five staggered sleeves and same-industry replacements versus own t-5 selection; excludes gap carry, cross-sleeve netting and tradeability",
    "secondary_cost": "same-date different pick surcharge relative to original, as in 52-week study",
    "round_trip_bps": ROUND_TRIP_BPS,
    "primary_interval": {"sessions": 20, "sensitivity": [5, 40], "reps": REPLICATES, "one_sided_level": .95},
    "retention": {"lower_high_net_bps_strictly_above": 0, "natural_stock_day_min": .95,
                  "joint_multiname_slot_min": .95, "equal_slots_required": True},
    "classification": "exploratory_development_exposed_historical_bar_proxy",
}


def _picks(groups, previous, stage):
    next_ranks, picks = {}, {}
    stock_days, supported, multi, joint = 0, 0, 0, 0
    for industry, group in groups.items():
        scores = [row.baseline for row in group]
        count = len(group)
        ranks = evaluation._ranks(scores) if stage & 1 else [
            sum(other < value for other in scores) + (scores.count(value) - 1) / 2 for value in scores
        ]
        denominator = 2 * max(1, count - 1)
        numerators = [int(2 * rank) if count > 1 else 1 for rank in ranks]
        original = (_select(group, scores) if stage & 4 else
                    sorted(group, key=lambda row: (-row.baseline, row.asset))[0])
        old_denominator, old = previous.get(industry, (1, {}))
        if stage & 2:
            lagged = [old.get(row.asset) for row in group]
        else:
            lagged = [next((pct for asset, pct in old.items() if asset == row.asset), None) for row in group]
        # Both dates share their own industry denominator. Compare exact numerators
        # so a mathematical tie still falls to the permanent security identifier.
        smooth_scores = [2 * today * old_denominator if yesterday is None
                         else today * old_denominator + yesterday * denominator
                         for today, yesterday in zip(numerators, lagged, strict=True)]
        smooth = (_select(group, smooth_scores) if stage & 8 else
                  sorted(zip(group, smooth_scores, strict=True), key=lambda pair: (-pair[1], pair[0].asset))[0][0])
        present = sum(pct is not None for pct in lagged)
        stock_days += count
        supported += present
        multi += count > 1
        joint += present > 1
        next_ranks[industry] = (denominator, dict(zip((row.asset for row in group), numerators, strict=True)))
        gross = 0.0 if stage & 16 and smooth.asset == original.asset else _gross(smooth, original)
        picks[industry] = ([original.asset, smooth.asset], gross)
    return next_ranks, picks, (stock_days, supported, multi, joint)


def _profile(meter):
    rng = Random(173)
    # One representative 20-session Top150 fold, with ties, roster churn and no outcome feed.
    panels = [
        {str(ind): [Candidate(str(asset + (150 if j and (asset + j) % 53 == 0 else 0)),
                              asset + 1, str(ind), rng.randrange(30), None, None, None, rng.random())
                    for asset in range(ind * 15, (ind + 1) * 15)] for ind in range(10)}
        for j in range(20)
    ]

    def sequence(flags):
        previous, decisions = {}, []
        for panel in panels:
            previous, picks, counts = _picks(panel, previous, flags)
            decisions.append((picks, counts))
        return decisions

    reference = sequence(0)
    if _picks(panels[0], {}, 0)[2] != (150, 0, 10, 0):
        raise ValueError("Missing prior ranks did not preserve the full current pool")
    if any(p[0][0] != p[0][1] for p in reference[0][0].values()):
        raise ValueError("Missing prior ranks changed the original selections")
    if reference[1][1][1] >= 150 or not any(p[0][0] != p[0][1] for p in reference[1][0].values()):
        raise ValueError("Representative fixture did not exercise changing ranks and entrants")
    selected = 0
    rounds = []
    for bit, name in enumerate(("sorted midranks", "indexed prior scores", "one-pass original argmax",
                                 "one-pass smoothed argmax", "unchanged-name outcome shortcut")):
        candidate = selected | (1 << bit)
        if sequence(candidate) != reference:
            raise ValueError("Optimization changed choices, coverage or gross difference")
        samples = {flags: [] for flags in [selected, candidate]}
        for _ in range(9):
            for flags in [selected, candidate]:
                now = perf_counter()
                for _ in range(6):
                    sequence(flags)
                samples[flags].append((perf_counter() - now) / 6)
        base, proposed = (median(samples[flags]) for flags in [selected, candidate])
        if proposed < base:
            selected = candidate
        rounds.append({"step": bit + 1, "change": name, "previous_ms_per_fold": base * 1000,
                       "proposed_ms_per_fold": proposed * 1000, "kept": selected == candidate})
    return {"rounds": rounds, "selected": selected, "representative_days": len(panels),
            "identical_choices_coverage_and_gross": True, "resources": meter.snapshot()}


def _bindings(layout):
    output = {}
    cutoff = methods._utc(CUTOFF, cutoff=True)
    for arm, (folder, ident) in SOURCES.items():
        run = layout.path("training", "development", "t3", folder, "models", "runs", ident)
        results = layout.path("results", "development", "t3", folder, "models")
        plan = storage.read(safe_child(run, "manifest.json"))
        meta = storage.read(safe_child(results, "datasets", plan["dataset"], "manifest.json"))
        if (storage.digest(plan) != ident or
                storage.digest({key: value for key, value in meta.items() if key != "sha256"}) != plan["dataset"]
                or methods._utc(meta["cutoff"]) != cutoff or meta["target"] != "T3"
                or meta["label_version"] != t3_challenger.LABEL
                or any(plan["method_params"][m] != methods.PARAMS[m] for m in methods.DEFAULT_PAIR)):
            raise ValueError("Unverified A/B development provenance")
        output[arm] = (run, results, plan, meta)
    return output


def _evaluate(loaded, binding, stage):
    manifest, _, sessions, _, _ = loaded
    run, result_store, plan, meta = binding
    if manifest["version"] != meta["data_version"]:
        raise ValueError("Reconstructed outcomes do not use the issued A/B delivery")
    calendar = [day for day in sorted(sessions) if manifest["first_decision"] <= day <= manifest["last_decision"]]

    def dated(rows):
        return groupby(rows, lambda row: row["decision_at"][:10])

    def scores():
        for fold in methods.iter_evaluation_folds(run, result_store=result_store):
            yield from fold["predictions"]["equal"]

    def current_rows():
        index = t3_challenger._member_items(loaded)
        return data._iter_loaded(loaded, 32, member_items=index)

    @lru_cache(maxsize=128)
    def clock(value):
        return methods._utc(value)

    score_days = iter(dated(scores()))
    source_days = iter(dated(current_rows()))
    scored = next(score_days, None)
    source = next(source_days, None)
    previous, holding, daily = {}, deque(maxlen=5), []
    unique, historical = set(), set()
    for day in calendar:
        groups = defaultdict(list)
        eligible, seen = {}, set()
        if source is not None and source[0] == day:
            eligible = {r["sample_id"]: r for r in source[1]
                        if r["benchmark"] and r["trade_eligible"] and 1 <= r["rank"] <= TRADE_RANK}
            source = next(source_days, None)
        if scored is not None and scored[0] == day:
            for score in scored[1]:
                key = score["sample_id"]
                if key not in eligible:
                    continue
                row = eligible[key]
                if (key in seen or score["y"] != row["y"] or
                        any(clock(row[k]) != clock(score[k]) for k in ("decision_at", "available_at", "end_at")) or
                        ((row["label_available_at"] is None) != (score["label_available_at"] is None)) or
                        (row["label_available_at"] is not None and
                         clock(row["label_available_at"]) != clock(score["label_available_at"]))):
                    raise ValueError("Outcome, clock or sample mismatch with issued A/B predictions: " + key)
                seen.add(key)
                if _finite(score["prediction"]):
                    groups[row["benchmark"]].append(Candidate(
                        row["asset"], row["rank"], row["benchmark"], score["prediction"],
                        None, None, row["own_return"], row["y"]))
            scored = next(score_days, None)
        if set(eligible) != seen:
            raise ValueError("A/B prediction keys do not cover the point-in-time Top150 sample on " + day)
        today, chosen, counts = _picks(groups, previous, stage)
        for industry, (_, ranks) in today.items():
            unique.update(ranks)
            historical.update(ranks.keys() & previous.get(industry, (1, {}))[1].keys())
        last = holding[0] if len(holding) == 5 else {}
        selected = {industry: value[0] for industry, value in chosen.items()}
        swaps = [sum(names[i] != last[industry][i] for industry, names in selected.items() if industry in last)
                 for i in range(2)]
        yesterday = holding[-1] if holding else {}
        daily_swaps = [sum(names[i] != yesterday[industry][i] for industry, names in selected.items()
                           if industry in yesterday) for i in range(2)]
        disjoint = sum(names[0] != names[1] for names in selected.values())
        values = [value[1] for value in chosen.values()]
        slots = len(values)
        gross = mean(values) if slots and all(value is not None for value in values) else None
        new_slots = len(selected.keys() - last.keys())
        disappeared = len(last.keys() - selected.keys())
        daily.append({"date": day, "eligible": len(eligible), "original_score_stock_days": counts[0],
                      "natural_stock_days": counts[1], "multiname_slots": counts[2], "joint_slots": counts[3],
                      "slots": slots, "switches": dict(zip(ARMS, swaps, strict=True)),
                      "one_session_switches": dict(zip(ARMS, daily_swaps, strict=True)),
                      "slot_entries": new_slots, "slot_exits": disappeared, "different_from_original": disjoint,
                      "primary": _comparison(gross, swaps[1] - swaps[0], disjoint, slots),
                      "old_cost_method": _comparison(gross, disjoint, disjoint, slots), "picks": selected})
        holding.append(selected)
        previous = today
    if source is not None or scored is not None:
        raise ValueError("A/B samples or outcomes outside the admitted decision calendar")
    summary = _period(daily)
    series = [[row["primary"]["net_bps"]["high"]] for row in daily]
    bands = _block_confidence(series, [CONTRAST], REPLICATES)
    lower = bands.get("20", {}).get(CONTRAST, {}).get("lower_95pct_one_sided_familywise_bps")
    summary.update(
        span=[calendar[0], calendar[-1]], unique_stocks=len(unique), natural_unique_stocks=len(historical),
        fold_count=plan["fold_count"], source_rows=meta["rows"], source_dataset=plan["dataset"],
        block_bounds=bands, primary_lower_95pct_bps=lower,
        retain_development=(lower is not None and lower > 0 and summary["natural_stock_day_share"] >= .95
                            and summary["joint_multiname_slot_share"] >= .95),
        by_year={year: _period(list(rows)) for year, rows in groupby(daily, lambda row: row["date"][:4])},
        nonoverlapping_phases={str(i): _period(daily[i::5]) for i in range(5)},
    )
    return summary, daily


def _period(daily):
    scored = [row for row in daily if row["primary"]["gross_bps"] is not None]
    sums = {field: sum(row[field] for row in daily) for field in (
        "eligible", "original_score_stock_days", "natural_stock_days", "multiname_slots", "joint_slots",
        "slots", "different_from_original", "slot_entries", "slot_exits")}
    rates = {"natural_stock_day_share": sums["natural_stock_days"] / max(1, sums["original_score_stock_days"]),
             "joint_multiname_slot_share": sums["joint_slots"] / max(1, sums["multiname_slots"])}
    average = {mode: {
        "gross_bps": mean(row[mode]["gross_bps"] for row in scored) if scored else None,
        **{field: {cost: mean(row[mode][field][cost] for row in scored) if scored else None
                   for cost in ROUND_TRIP_BPS} for field in ("cost_delta_bps", "net_bps")},
    } for mode in ("primary", "old_cost_method")}
    return {"decision_dates": len(daily), "paired_dates": len(scored), **sums, **rates, **average,
            "switches": {arm: sum(row["switches"][arm] for row in daily) for arm in ARMS},
            "one_session_switches": {arm: sum(row["one_session_switches"][arm] for row in daily) for arm in ARMS},
            "paired_switches": {arm: sum(row["switches"][arm] for row in scored) for arm in ARMS}}


def _verify_final(layout, binding):
    run, _, _, meta = binding
    final = layout.path("training", "development", "t3", "challenger", "models", "final", FINAL)
    receipt = storage.read(safe_child(final, "receipt.json"))
    design = receipt["design"]
    if (storage.digest(design) != FINAL or design["source_oof_run"] != run.name
            or design["data_version"] != meta["data_version"] or design["dataset"] != binding[2]["dataset"]
            or methods._utc(receipt["last_label_available"]) >= methods._utc(CUTOFF, cutoff=True)):
        raise ValueError("Expanded final fit is not bound to the admitted development folds")
    for name in methods.DEFAULT_PAIR:
        path = safe_child(final, name + ".joblib")
        if storage.file_hash(path) != receipt["model_sha256"][name]:
            raise ValueError("Expanded final model checksum did not match")
        model = joblib.load(path)
        width = receipt["feature_count"]
        if model.n_features_in_ != width or not np.isfinite(model.predict(np.zeros((1, width)))).all():
            raise ValueError("Expanded final model reload did not produce a finite score")
    return {key: receipt[key] for key in ("rows", "feature_count", "last_label_available", "last_decision")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    cfg = storage.read(source / "config" / "project.json")
    if cfg["development_end_exclusive"] != CUTOFF or data.HARD_STOP != CUTOFF:
        raise ValueError("Expected the registered development freeze")
    layout = Layout.from_config(source, cfg)
    implementation = {module.__name__: storage.file_hash(module.__file__) for module in (
        data, evaluation, methods, t3_challenger, t3_expanded_input, t3_history,
        t3_dual_label_evaluation, t3_nomination, t3_rff_evaluation)}
    implementation[NAME] = storage.file_hash(__file__)
    specification = {"protocol": PROTOCOL, "protocol_id": storage.digest(PROTOCOL), "fit_identity": SOURCES,
                     "implementation": implementation, "final": FINAL}
    key = storage.digest(specification)
    training, results, analysis = (layout.path(role, "development", "t3", NAME, key)
                                   for role in ("training", "results", "analysis"))
    profile_path = safe_child(training, "performance.json")
    design = safe_child(training, "design.json")
    if not design.exists():
        storage.atomic_write(design, specification)
    if storage.digest(storage.read(design)) != key:
        raise ValueError("Design hash disagrees with its frozen identity")
    meter = JobMeter()
    if args.profile_only:
        if not profile_path.exists():
            storage.atomic_write(profile_path, _profile(meter))
        print(storage.encode(storage.read(profile_path)).decode())
        return
    profile = storage.read(profile_path)
    if len(profile["rounds"]) != 5 or not profile["identical_choices_coverage_and_gross"]:
        raise ValueError("Five-round engineering preflight did not complete")
    report = safe_child(analysis, "summary.json")
    if report.exists():
        published = storage.read(report)
        if published["design"] != key or any(
            storage.file_hash(safe_child(results, arm + "_daily.jsonl")) != published["daily_sha256"][arm]
            for arm in SOURCES
        ):
            raise ValueError("Published T3 comparison does not match its receipts")
        print(storage.encode({"status": "reused", "summary": str(report)}).decode())
        return
    bindings = _bindings(layout)
    with study.track(layout.scope("training", "development"), "evaluation", specification) as trial:
        native_id, native = t3_history._manifest(layout.data, CUTOFF)
        if native["cutoff"] != CUTOFF or native_id != bindings["frozen"][3]["data_version"]:
            raise ValueError("The frozen A/B run is not from the current admitted historical delivery")
        inventory = t3_expanded_input.inventory(layout.data, CUTOFF)
        print(storage.encode({"stage": "registered", "design": key, "cutoff_exclusive": CUTOFF}).decode(), flush=True)
        expanded, receipt = t3_expanded_input.load(layout.data, CUTOFF, expected_inventory=inventory)
        native_panel = expanded[-1].legacy
        native_days = [day for day in native_panel.days if t3_expanded_input.OLDER_THAN <= day < CUTOFF]
        native_manifest = dict(expanded[0], version=native_id, first_decision=native_days[0], last_decision=native_days[-6])
        native_loaded = (native_manifest, *expanded[1:4], native_panel)
        final_receipt = _verify_final(layout, bindings["expanded"])
        summary, daily_outputs = {}, {}
        for arm, inputs in (("frozen", native_loaded), ("expanded", expanded)):
            stats, daily = _evaluate(inputs, bindings[arm], profile["selected"])
            summary[arm], daily_outputs[arm] = stats, daily
            print(storage.encode({"stage": arm, "paired_dates": stats["paired_dates"]}).decode(), flush=True)

        def publish_daily(staging):
            for arm, daily in daily_outputs.items():
                storage.write_lines(safe_child(staging, arm + "_daily.jsonl"), daily)

        storage.publish(results, publish_daily)
        hashes = {arm: storage.file_hash(safe_child(results, arm + "_daily.jsonl")) for arm in SOURCES}
        storage.atomic_write(report, {"design": key, "protocol": PROTOCOL, "sources": SOURCES,
                                      "daily_sha256": hashes,
                                      "expanded_final_parent": FINAL, "expanded_final_verified": final_receipt,
                                      "expanded_input_receipt": receipt,
                                      "new_model_fits": 0, "performance": profile, "comparison": summary,
                                      "resources": meter.snapshot()})
        trial.result = {"status": "complete", "summary": str(report)}
    print(storage.encode(trial.result).decode())


if __name__ == "__main__":
    main()

