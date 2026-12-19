"""Two registered T3 development refinements on the frozen daily cohort."""
from collections import Counter, defaultdict
from statistics import mean
from time import perf_counter
import argparse

import joblib
import numpy as np
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import data, methods, pipeline, storage, study, t3_direction, t3_expanded_input
from . import t3_latest_challenges as baseline
from . import t3_consumer_tail, t3_direction_features, t3_direction_models, t3_gam
from . import t3_industrial_trees, t3_pairwise
from . import t3_rank_evaluation as paired
from .resources import JobMeter
from .t3_direction_models import PARAMS as MODEL_PARAMS
from .t3_rank_study import _old_reference, _old_scores, _report

DESIGN = "t3-daily-two-round-refit-v1"
CHALLENGES = "c94cad34e31ea99464b50f32d2dd55122a1444cb61facbefee9a75cc62e2b004"
OTHER = ("XLC", "XLF", "XLRE", "XLB", "XLP", "XLE", "XLU")
ROUNDS = {
    1: "Core predictors, historical subsector context where admitted, and OOF decision models",
    2: "Observable price-signal maturity and admitted supplemental context on fixed targets",
}


def _components():
    from . import t3_action_refit, t3_health_refit, t3_tech_refit
    return t3_tech_refit, t3_health_refit, t3_action_refit


def status(layout, cutoff):
    if methods._utc(cutoff, cutoff=True) > methods._utc(data.HARD_STOP, cutoff=True):
        raise ValueError("T3 refit cannot access formal-period observations")
    tech, _, _ = _components()
    original = baseline.status(layout, cutoff)
    report_path = layout.path("analysis", "development", "t3", "challenges", CHALLENGES, "report.json")
    report = storage.read(report_path)
    if (report["status"], report["parent"], report["cutoff"], report["folds"]) != (
            "complete", original["parent"], cutoff, len(original["folds"])):
        raise ValueError("Challenge predecessor is incompatible with the locked fold plan")
    receipts = {}
    for fold, plan in original["folds"].items():
        folder = layout.path("training", "development", "t3", "challenges", CHALLENGES, fold)
        receipt = storage.read(folder / "receipt.json")
        if receipt["start"] != plan["start"]:
            raise ValueError("Challenge fold differs from the locked decision clock")
        receipts[fold] = {k: receipt[k] for k in ("start", "n", "predictions")}
    destinations = {role: str(layout.path(role, "development", "t3", "refit"))
                    for role in ("training", "results", "analysis")}
    return {"direction": original, "challenge_id": CHALLENGES, "challenge_folds": receipts,
            "challenge_report": storage.file_hash(report_path), "destinations": destinations,
            "tech_sources": tech.sources(layout, cutoff)}


def _join_challenges(layout, spec, windows):
    permitted = baseline.SECTORS
    for fold, pool in windows.items():
        chosen = {row["sample_id"]: row for row in pool if row["industry"] in permitted}
        folder = layout.path("training", "development", "t3", "challenges", CHALLENGES, fold)
        target = folder / "forecasts.jsonl"
        receipt = spec["challenge_folds"][fold]
        if storage.file_hash(target) != receipt["predictions"]:
            raise ValueError("Frozen challenge forecast checksum changed")
        forecasts = storage.read_lines(target)
        if len(forecasts) != receipt["n"] or len(chosen) != len(forecasts):
            raise ValueError("Challenge fold no longer matches the admitted decision pool")
        for forecast in forecasts:
            row = chosen.pop(forecast["sample_id"])
            if row["industry"] == "XLV":
                row["old_gam"] = forecast.get("prob", {}).get("gam")
                raw = forecast.get("prob", {})
                row["old_gam_prior"] = raw.get("full_historical")
            if row["industry"] == "XLI":
                row["rank_predictions"].update(forecast.get("rank", {}))
            if row["industry"] == "XLY":
                row["old_tail"] = forecast.get("tail", {})


def _other_features(row, round_number):
    base = row["base_features"]
    if base is None or round_number == 1:
        return base
    event = row.get("signal_event") or {}
    return (*base, float(bool(event)), *(float(event.get(key) or 0) for key in (
        "signal_direction", "signal_age_sessions", "signal_directional_realized_change",
        "signal_directional_realized_relative_change", "prior_other_peers")))


def _other_fit(sectors, start, minimum, round_number):
    fitted, audit = {}, {}
    boundary = methods._utc(start)
    for industry in OTHER:
        candidates = sectors.get(industry, ())
        rows = [r for r in candidates if r["base_features"] is not None and r["y"] is not None
                and methods._utc(r["label_available_at"]) < boundary]
        daily = Counter(r["decision_at"][:10] for r in rows)
        pair_dates = sum(n >= 2 for n in daily.values())
        audit[industry] = {"mature_rows": len(rows), "mature_dates": len(daily), "mature_pair_dates": pair_dates,
                           "status": "insufficient_mature_dates_or_choices"}
        if len(daily) < minimum or (industry not in ("XLC", "XLF") and pair_dates < minimum):
            continue
        if industry != "XLF" and round_number == 1:
            audit[industry]["status"] = "exact_frozen_base_elastic_net_reuse"
            continue
        estimator = Ridge(**MODEL_PARAMS["ridge"]) if industry == "XLF" else ElasticNet(**MODEL_PARAMS["elastic_net"])
        x = [_other_features(r, round_number) for r in rows]
        y = [r["y"] for r in rows]
        fitted[industry] = make_pipeline(StandardScaler(), estimator).fit(x, y)
        audit[industry]["status"] = "fitted"
    return fitted, audit


def _other_predict(models, rows, round_number):
    out = {}
    sectors = defaultdict(list)
    for row in rows:
        sectors[row["industry"]].append(row)
    for industry in OTHER:
        pool = [r for r in sectors[industry] if r["industry"] == industry and r["base_features"] is not None]
        if industry != "XLF" and round_number == 1:
            for row in pool:
                score = row["rank_predictions"].get("base_elastic_net")
                if score is not None:
                    out[row["sample_id"]] = {"sector_refit": score}
        elif pool and industry in models:
            values = models[industry].predict([_other_features(r, round_number) for r in pool])
            out.update((r["sample_id"], {"sector_refit": float(v)}) for r, v in zip(pool, values, strict=True))
    return out


def _unit(train, result, start, rows, sectors, history, minimum, cutoff, number, modules):
    def build(work):
        models, audit, points = {}, {}, {}
        for module in modules:
            key = module.__name__.split(".")[-1]
            model, evidence = module.fit(sectors, history, start, minimum, cutoff, number)
            models[key], audit[key] = model, evidence
            for sample, values in module.predict(model, rows, number).items():
                points.setdefault(sample, {}).update(values)
        models["other"], audit["other"] = _other_fit(sectors, start, minimum, number)
        ready = {k for k, v in audit["other"].items() if v["status"] != "insufficient_mature_dates_or_choices"}
        for sample, values in _other_predict(models["other"], (r for r in rows if r["industry"] in ready), number).items():
            points.setdefault(sample, {}).update(values)
        predictions = [{"sample_id": row["sample_id"], "scores": points.get(row["sample_id"], {})} for row in rows]
        weight = work / "models.joblib"
        joblib.dump(models, weight, compress=3)
        storage.publish(result, lambda folder: storage.write_lines(folder / "predictions.jsonl", predictions))
        found = result / "predictions.jsonl"
        expected = storage.digest(predictions)
        if storage.digest(storage.read_lines(found)) != expected:
            raise ValueError("Recovered T3 refit predictions disagree on this fold")
        storage.write(work / "receipt.json", {"start": start, "n": len(rows), "round": number, "audit": audit,
                      "weights_sha256": storage.file_hash(weight), "predictions_sha256": storage.file_hash(found)})

    fresh = storage.publish(train, build)
    saved = storage.read(train / "receipt.json")
    path = result / "predictions.jsonl"
    if (saved["start"], saved["n"], saved["round"], saved["weights_sha256"], saved["predictions_sha256"]) != (
            start, len(rows), number, storage.file_hash(train / "models.joblib"), storage.file_hash(path)):
        raise ValueError("T3 refit fold receipt could not be verified")
    scores = storage.read_lines(path)
    for row, pred in zip(rows, scores, strict=True):
        if row["sample_id"] != pred["sample_id"]:
            raise ValueError("T3 refit fold forecasts have the wrong cohort")
        row.setdefault("new_scores", {})[number] = pred["scores"]
    return fresh, saved


def _rank_fields(row, keys):
    scores = dict(row["rank_predictions"])
    for number, methods_ in row.get("new_scores", {}).items():
        for name, value in methods_.items():
            if name in keys and isinstance(value, (int, float)) and np.isfinite(value):
                scores[f"r{number}_{name.removeprefix(f'tech_r{number}_')}"] = value
    return scores


def _rank_panel(rows, calendar, fields):
    eligible = defaultdict(list)
    for row in rows:
        eligible[row["decision_at"][:10]].append({
            **_rank_fields(row, fields),
            "asset": row["asset"], "sample_id": row["sample_id"], "y": row["y"], "own_return": row["own_return"],
        })
    for pool in eligible.values():
        for round_, methods_ in (
            (1, ("soxx_elastic_net", "soxx_shallow_gbr", "soxx_pairwise")),
            (2, ("elastic_net", "shallow_gbr", "pairwise")),
        ):
            left, right, logit = (f"r{round_}_{m}" for m in methods_)
            common = [r for r in pool if all(r.get(m) is not None for m in (left, right, logit))]
            for row in common:
                row[f"r{round_}_equal_two"] = None
                row[f"r{round_}_equal_three"] = None
            if len(common) < 2:
                continue
            a, b, c = (paired.percentiles(common, name) for name in (left, right, logit))
            for row in common:
                key = row["asset"]
                row[f"r{round_}_equal_two"] = (a[key]+b[key])/2
                row[f"r{round_}_equal_three"] = (a[key]+b[key]+c[key])/3
    compare = list(dict.fromkeys(("relative_20", "relative_10", "frozen_three",
                                 "base_elastic_net", "base_shallow_gbr",
                                 *sorted({name for pool in eligible.values() for r in pool for name in r
                                          if name.startswith(("r1_", "r2_"))}))))
    coverage = {name: sum(sum(row.get(name) is not None for row in pool) >= 2 for pool in eligible.values())
                for name in compare}
    pairs = [("relative_20", x) for x in compare if x != "relative_20"]
    pairs.extend((base, newer) for newer in compare if newer.startswith(("r1_", "r2_"))
                 for base in ("relative_10", "frozen_three"))
    pairs.extend(("r1_" + new[3:], new) for new in compare
                 if new.startswith("r2_") and "r1_" + new[3:] in compare)
    pairs.extend(("base_elastic_net", x) for x in compare
                 if x.startswith(("r1_", "r2_")) and "elastic" in x)
    pairs.extend(("base_shallow_gbr", x) for x in compare
                 if x.startswith(("r1_", "r2_")) and ("gbr" in x or "gbdt" in x))
    for reference, challenge in (
        ("r1_base_pairwise", "r1_soxx_pairwise"), ("r1_soxx_pairwise", "r2_pairwise"),
        ("r1_soxx_elastic_net", "r2_elastic_net"), ("r1_soxx_shallow_gbr", "r2_shallow_gbr"),
        ("r2_rolling_pairwise", "r2_dcc_pairwise"), ("r2_shrinkage_pairwise", "r2_dcc_pairwise"),
        ("r2_pairwise", "r2_dcc_pairwise"), ("r1_equal_two", "r1_equal_three"),
        ("r2_equal_two", "r2_equal_three"),
    ):
        if reference in compare and challenge in compare:
            pairs.append((reference, challenge))
    pairs = list(dict.fromkeys(pairs))
    counts = defaultdict(Counter)
    traces, paths = [], defaultdict(dict)
    for day, pool in sorted(eligible.items()):
        for reference, alternative in pairs:
            same_pool = [row for row in pool if row.get(reference) is not None and row.get(alternative) is not None]
            if len(same_pool) < 2:
                continue
            key = f"{alternative}_vs_{reference}"
            tally = counts[key]
            tally["comparable_days"] += 1
            original, replacement = (paired.ordering(same_pool, name)[0] for name in (reference, alternative))
            changed = original["asset"] != replacement["asset"]
            tally["switches"] += int(changed)
            observed = [r for r in same_pool if r["y"] is not None]
            if observed and all(method.startswith("base_") or any(x in method for x in (
                    "elastic_net", "shallow_gbr", "sector_refit")) for method in (reference, alternative)):
                tally["common_error_dates"] += 1
                for name, method in (("reference_mae_sum_bps", reference), ("challenger_mae_sum_bps", alternative)):
                    tally[name] += 10000 * mean(abs(r[method] - r["y"]) for r in observed)
            if len(observed) >= 2 and "pairwise" in alternative:
                target = np.asarray([r["y"] for r in observed])
                scores = np.asarray([r[alternative] for r in observed])
                i, j = np.triu_indices(len(observed), k=1)
                actual = np.sign(target[i] - target[j])
                predicted = np.sign(scores[i] - scores[j])
                valid = actual != 0
                if valid.any():
                    tally["pair_order_dates"] += 1
                    tally["pair_order_accuracy_sum"] += float(np.mean(
                        (actual[valid] == predicted[valid]) + 0.5 * (predicted[valid] == 0)))
            left, right = original["own_return"], replacement["own_return"]
            if left is None or right is None:
                tally["missing_own_outcomes"] += 1
                continue
            gross = 10000 * (right - left)
            ups = 10000 * (max(right, 0.) - max(left, 0.))
            downside = gross - ups
            tally.update(scored_days=1, scored_switches=int(changed))
            tally["more_upside_sum_bps"] += max(ups, 0.)
            tally["foregone_upside_sum_bps"] += max(-ups, 0.)
            tally["avoided_loss_sum_bps"] += max(downside, 0.)
            tally["added_loss_sum_bps"] += max(-downside, 0.)
            paths[key][day] = (gross, ups)
            if changed:
                traces.append({"day": day, "comparison": key, "from": original["sample_id"],
                               "to": replacement["sample_id"], "candidate_count": len(same_pool),
                               "from_own_bps": 10000 * left, "to_own_bps": 10000 * right, "delta_bps": gross})
    names = [f"{alt}_vs_{ref}" for ref, alt in pairs if paths[f"{alt}_vs_{ref}"]]
    intervals = {}
    for measure, ix in (("gross", 0), ("upside", 1)):
        # Chunk the bootstrap columns to bound memory, keeping the comparison-family correction.
        intervals[measure] = {}
        for offset in range(0, len(names), 6):
            batch = names[offset:offset+6]
            bands = paired._bands(
                [[paths[name].get(day, (float("nan"),)*2)[ix] for name in batch] for day in calendar],
                batch, comparison_count=len(names))
            for length, band in bands.items():
                intervals[measure].setdefault(length, {}).update(band)
    summaries = {}
    for key, values in counts.items():
        gross, ups = zip(*paths[key].values()) if paths[key] else ((), ())
        switches = values["scored_switches"]
        summaries[key] = {**values, "mean_gross_bps_all_comparable_observed_days": mean(gross) if gross else None,
                          "mean_upside_bps_all_comparable_observed_days": mean(ups) if ups else None,
                          "break_even_round_trip_bps_per_switch": sum(gross) / switches if switches else None,
                          "relative_return_mae_bps_equal_date": {
                              "reference": values["reference_mae_sum_bps"] / values["common_error_dates"],
                              "challenger": values["challenger_mae_sum_bps"] / values["common_error_dates"],
                              "dates": values["common_error_dates"],
                          } if values["common_error_dates"] else None,
                          "mean_pair_order_accuracy": values["pair_order_accuracy_sum"] / values["pair_order_dates"]
                          if values["pair_order_dates"] else None}
    alignment = defaultdict(list)
    old = ("relative_20", "relative_10")
    full = (*old, "frozen_three", "base_elastic_net", "base_shallow_gbr")
    for pool in eligible.values():
        pair = [r for r in pool if all(r.get(m) is not None for m in old)]
        common = [r for r in pair if all(r.get(m) is not None for m in full)]
        for name, subset in (("pair_all_dates", pair),
                             ("pair_on_full_model_dates", pair if len(common) >= 2 else []),
                             ("full_model_dates_and_pool", common)):
            if len(subset) < 2:
                continue
            left, right = (paired.ordering(subset, m)[0]["y"] for m in old)
            if left is not None and right is not None:
                alignment[name].append(10000 * (right-left))
    return {"candidate_dates": len(eligible), "two_candidate_score_dates": coverage, "comparisons": summaries,
            "relative_10_vs_20_alignment": {k: {"dates": len(v), "mean_relative_bps": mean(v)}
                                            for k, v in alignment.items()},
            "simultaneous_date_block_intervals": intervals}, traces


def _bounds(rows, cutoff):
    upper = methods._utc(cutoff, cutoff=True)
    for row in rows:
        clocks = [row["decision_at"]]
        clocks.extend(row[k] for k in ("features_available_at", "gam_features_available_at",
                                      "tech_features_available_at") if row.get(k))
        clocks.extend(row[k] for k, target in (("label_available_at", "y"),
                                              ("own_label_available_at", "own_return"))
                      if row[target] is not None)
        if any(methods._utc(clock) >= upper for clock in clocks):
            raise ValueError("T3 refit would cross the development observation boundary")
        if row.get("features_available_at") and methods._utc(row["features_available_at"]) > methods._utc(row["decision_at"]):
            raise ValueError("T3 refit has features published after the decision")


def _fit_round(layout, identity, number, windows, admitted, sectors, minimum, cutoff, meter, modules):
    train = layout.path("training", "development", "t3", "refit", identity, f"round-{number}")
    results = layout.path("results", "development", "t3", "refit", identity, f"round-{number}")
    plans = admitted["direction"]["folds"]
    last = next(reversed(windows))
    end = methods._utc(cutoff, cutoff=True).isoformat()
    history = defaultdict(list)
    for name, rows in windows.items():
        if name != last:
            for row in rows:
                history[row["industry"]].append(row)
    began = perf_counter()
    fresh, representative = _unit(train/last, results/last, plans[last]["start"], windows[last],
                                  sectors, history, minimum, cutoff, number, modules)
    probe = {"round": number, "fold": last, "seconds": round(perf_counter()-began, 3), "resources": meter.snapshot(),
             "bytes": storage.tree_bytes(train/last) + storage.tree_bytes(results/last)}
    baseline._progress("representative_fold_complete", **probe)
    history.clear()
    units = int(fresh)
    for index, (name, rows) in enumerate(windows.items(), start=1):
        if name != last:
            fresh, _ = _unit(train/name, results/name, plans[name]["start"], rows,
                             sectors, history, minimum, cutoff, number, modules)
            units += int(fresh)
        for row in rows:
            history[row["industry"]].append(row)
        if index % 15 == 0:
            baseline._progress("walk_forward_checkpoint", round=number, complete=index, total=len(windows))
    fresh, terminal = _unit(train/"final", results/"final", end, (), sectors, history, minimum, cutoff, number, modules)
    reloaded = joblib.load(train/"final"/"models.joblib")
    expected = {m.__name__.split(".")[-1] for m in modules} | {"other"}
    if set(reloaded) != expected:
        raise ValueError("Final T3 refit model bundle failed reload")
    round_meta = {"round": number, "completed_folds": len(windows), "new_units": units+int(fresh),
                  "models": str(train), "predictions": str(results), "probe": probe,
                  "representative_audit": representative["audit"], "terminal": terminal,
                  "terminal_reload": sorted(reloaded)}
    baseline._progress("round_complete", round=number, new_units=round_meta["new_units"])
    return round_meta, history


def run(layout, config, meter):
    cutoff = config["development_end_exclusive"]
    minimum = config["first_train_dates"]
    modules = _components()
    tech, health, action = modules
    admitted = status(layout, cutoff)
    spec = {"input": admitted, "protocol": {
        "target": "T3", "design": DESIGN, "clock": "next regular open through fifth session close",
        "primary_label": "own total return minus same-window industry total return",
        "direction_label": "own total return compared with fixed +/- 10 bps",
        "other_labels": "industrial own return difference; XLY occurrence and excess of historical own-loss Q90",
        "rounds": ROUNDS, "minimum_mature_dates": minimum,
        "training_rank": t3_direction.TRAIN_RANK, "evaluation_rank": t3_direction.TRADE_RANK,
        "own_promotion": "none", "model_params": MODEL_PARAMS, "weights": "equal rank in stated ensembles",
        "rank_benchmarks": ["relative_10", "relative_20", "frozen_three", "base_elastic_net", "base_shallow_gbr"],
        "measurement": ["same day and same candidate pool", "simulated gross switch gain and break-even cost",
                        "Brier with dates equally weighted", "block lengths 5, 20, 40"],
        "component_parameters": {m.__name__: getattr(m, "PARAMS", {}) for m in modules},
        "source_hashes": {m.__name__: storage.file_hash(m.__file__) for m in (
            *modules, t3_direction, t3_expanded_input, baseline, methods, paired,
            t3_consumer_tail, t3_direction_features, t3_direction_models, t3_gam, t3_industrial_trees, t3_pairwise)},
        "runner_sha256": storage.file_hash(__file__),
    }}
    with study.track(layout.scope("training", "development"), "fit", spec) as trial, threadpool_limits(1):
        baseline._progress("registered_and_loading", study=trial.key[:16])
        loaded, source = t3_expanded_input.load(
            layout.data, cutoff, expected_inventory=admitted["direction"]["daily_inventory"],
            include_unclassified=True)
        context = tech.project(loaded, layout, cutoff)
        old = _old_scores(*_old_reference(layout, cutoff))
        def enrich(raw, _):
            if raw["benchmark"] == "XLK":
                return tech.features(raw, context)
            if raw["benchmark"] == "XLV":
                values = baseline._gam_features(raw, loaded[-1])
                return {"gam_features": values, "gam_features_available_at": raw["decision_at"] if values is not None else None}
            return {}
        rows, calendar, projection, coverage, missing = t3_direction._project(loaded, old, enrich=enrich)
        tech_audit = context.audit
        del loaded, old, context
        _bounds(rows, cutoff)
        root = layout.path("training", "development", "t3", "direction", baseline.PARENT)
        windows = baseline._windows(admitted["direction"]["folds"], rows, root, cutoff)
        _join_challenges(layout, admitted, windows)
        sectors = defaultdict(list)
        for row in rows:
            sectors[row["industry"]].append(row)
        identity = storage.digest([trial.key, projection, source["delivery_id"]])
        baseline._progress("development_panel_ready", run=identity, rows=len(rows), folds=len(windows),
                           memory=meter.snapshot())
        completed = []
        for number in ROUNDS:
            detail, validated = _fit_round(layout, identity, number, windows, admitted, sectors,
                                           minimum, cutoff, meter, modules)
            completed.append(detail)
        dates = sorted(calendar)
        industry_report, decisions = {}, []
        keys = set(getattr(tech, "RANK_KEYS", ()))
        if not keys:
            keys = {key for row in validated["XLK"] for scores in row.get("new_scores", {}).values()
                    for key, value in scores.items()
                    if isinstance(value, (float, int)) and not isinstance(value, bool)}
        for name in ("XLK", *OTHER):
            rank_scores, trace = _rank_panel(validated.get(name, ()), dates, keys if name == "XLK" else {"sector_refit"})
            industry_report[name] = rank_scores
            decisions.extend({"industry": name, **point} for point in trace)
        action_results = action.evaluate(validated, dates, cutoff)
        if isinstance(action_results, tuple):
            action_results, action_trace = action_results
            decisions.extend(action_trace)
        probability = health.evaluate(validated, dates, cutoff)
        result = layout.path("results", "development", "t3", "refit", identity, "decisions")
        storage.publish(result, lambda folder: storage.write_lines(folder/"paired.jsonl", decisions))
        trace_file = result/"paired.jsonl"
        if storage.digest(storage.read_lines(trace_file)) != storage.digest(decisions):
            raise ValueError("T3 paired decision trace verification failed")
        report = layout.path("analysis", "development", "t3", "refit", identity, "report.json")
        payload = {"status": "complete", "design": DESIGN, "classification": "exploratory_development_exposed",
                   "cutoff": cutoff, "identity": identity, "data_id": source["delivery_id"],
                   "decisions_first": min(calendar), "decisions_last": max(calendar), "projection_sha256": projection,
                   "rounds": [{k: v for k, v in r.items() if k not in ("probe", "new_units")}
                              for r in completed], "tech_context": tech_audit,
                   "coverage": coverage, "missing": missing, "industry_ranking": industry_report,
                   "healthcare": probability, "decision_models": action_results, "account": admitted["direction"]["account"],
                   "paired_trace": str(trace_file), "paired_trace_sha256": storage.file_hash(trace_file)}
        _report(report, payload)
        trial.result = {"report": str(report), "run": identity, "new_units": [r["new_units"] for r in completed],
                        "probes": [r["probe"] for r in completed], "resources": meter.snapshot()}
    return trial.result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "train"))
    if parser.parse_args().command == "status":
        receipt = status(pipeline.LAYOUT, pipeline.CUTOFF)
        print(storage.encode({"folds": len(receipt["direction"]["folds"]),
                              "cutoff": pipeline.CUTOFF, "roots": receipt["destinations"],
                              "tech": receipt["tech_sources"]}).decode())
    else:
        print(storage.encode(run(pipeline.LAYOUT, pipeline.CONFIG, JobMeter())).decode())


if __name__ == "__main__":
    main()
