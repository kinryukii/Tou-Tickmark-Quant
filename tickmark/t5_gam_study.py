"""Registered T5 penalized GAM comparison on the admitted historical development delivery."""
import argparse
from collections import Counter, defaultdict
import json
from importlib.metadata import version
from pathlib import Path

from . import methods, pipeline, storage, study, t5_data, t5_replay
from .layout import safe_child
import re
from .resources import JobMeter


def _check_results(training, results, run, spec):
    receipt = storage.read(safe_child(results, "receipt.json"))
    if receipt["run"] != run or storage.encode(receipt["spec"]) != storage.encode(spec):
        raise ValueError("T5 result belongs to a different registered design")
    for name in ("scores.json", "predictions.jsonl", "fits.json"):
        if storage.file_hash(safe_child(results, name)) != receipt["outputs"][name]:
            raise ValueError("T5 result checksum mismatch: " + name)
    fits = storage.read(safe_child(results, "fits.json"))
    for group, entries in fits.items():
        for fold in [*entries["folds"], entries["final"]]:
            tag = fold["fold"]
            ref = spec.get("base_reference")
            parent = safe_child(training.parent, ref) if group == "base" and ref else training
            root = safe_child(parent, group, "final" if tag == "final" else f"fold-{tag:05}")
            path = safe_child(root, "receipt.json")
            if storage.file_hash(path) != fold["receipt_sha256"]:
                raise ValueError("T5 model receipt checksum mismatch")
            detail = storage.read(path)
            if detail["identity"]["fitted"] and storage.file_hash(safe_child(root, "models.joblib")) != detail["model_sha256"]:
                raise ValueError("T5 model checksum mismatch")
    return receipt


def _state_action_groups(rows, details):
    names = ("unrealized_return", "holding_sessions", "remaining_review_slots", "participation_30m")
    cuts = ((0., .05), (3., 6.), (1., 13.), (.001, .01))
    stats = defaultdict(Counter)
    for row in rows:
        if any(row[k] is None for k in ("state_gam", "state_tree", "y")):
            continue
        values = details[row["sample_id"]][0][-4:]
        for name, value, edges in zip(names, values, cuts, strict=True):
            bucket = sum(value >= threshold for threshold in edges)
            cell = stats[name, bucket]
            effect = int(row["state_gam"] > 0) - int(row["state_tree"] > 0)
            cell["rows"] += 1
            cell["changed"] += int(bool(effect))
            cell["paired_usd"] += effect * row["y"]
    return {name: {"edges_left_inclusive": list(edges), "bins": [dict(stats[name, i]) for i in range(3)]}
            for name, edges in zip(names, cuts, strict=True)}


def run(benchmark_id, base_reference=None):
    meter = JobMeter()
    from . import t5_gam, t5_gam_benchmark, t5_gam_fit, t5_gam_scores, t5_holding_features as holding

    project = pipeline.LAYOUT
    bench = t5_gam_benchmark.verified(project, benchmark_id)
    resources = meter.snapshot()
    available = resources.get("system_available_physical_bytes")
    if available is not None and available < bench["peak_working_set_bytes"]:
        raise MemoryError("Available machine RAM is below the measured synthetic T5 working set")
    root = safe_child(project.data, "T5")
    state = t5_data.preflight(root, cutoff=pipeline.CUTOFF, shared_root=project.data,
                              historical_replay=True, required_accounting=t5_replay.simple_accounting())
    if not state["ready"] or state["kind"] != "real":
        raise ValueError("T5 historical development input is unavailable: " + state["status"])
    minimum, width = (pipeline.CONFIG[k] for k in ("first_train_dates", "fold_dates"))
    dependencies = ("t5_gam_study", "t5_gam_scores", "t5_gam_fit", "t5_gam", "t5_holding_features",
                    "t5_data", "t5_replay", "t5_history_build", "methods", "labels", "study")
    protocol = dict(target="T5", study="paired_hold_one_session_gam_v1",
                    benchmark_id=benchmark_id, optimization=bench["optimization"],
                    data_mode=state["evidence_mode"], label_version=state["label_version"],
                    accounting=t5_replay.simple_accounting(), upstream=state["upstream"],
                    base_features=list(t5_data.FEATURES), additional_features=list(holding.HOLDING_FEATURES),
                    additional_sources=holding.holding_metadata(project, state, root),
                    gam=t5_gam.PARAMS, shallow_tree=methods.PARAMS["shallow_gbr"], min_train_dates=minimum,
                    fold_dates=width, action="predict positive USD: hold; otherwise sell",
                    maturity="strictly before fold start or the exclusive cutoff for the final fit",
                    final="all mature, complete rows of each specification, at least two distinct dates",
                    comparisons=["within each input set: GAM, tree and frozen fifth-session exit",
                                 "on intersecting predictions: state GAM vs base GAM and state tree vs base tree",
                                 "isolate state features: fit the same estimator on the same eligible training and prediction rows with only base inputs"],
                    primary="mean action-difference times realized hold-minus-sell USD, including unchanged actions",
                    phases=["before_due", "at_due", "past_due", "unknown"],
                    keep="per phase: positive lower 95% paired bounds against tree and fixed; across folds and dates",
                    interval="2000 circular within-fold moving-block replicates, five sessions, seed 47; requires >=2 scored folds and >=10 dates",
                    state_action_bins=[[0,.05],[3,6],[1,13],[.001,.01]],
                    exposure="revised, previously exposed development window; single-review historical execution proxy",
                    versions={n: version(n) for n in ("numpy","scipy","scikit-learn","joblib","pyarrow")},
                    code={n: storage.file_hash(Path(__file__).with_name(n+".py")) for n in dependencies})
    spec = {"delivery_id": state["delivery_id"], "cutoff": state["cutoff"], "protocol": protocol}
    parent = None
    if base_reference is not None:
        if not re.fullmatch("[0-9a-f]{64}", base_reference):
            raise ValueError("Invalid T5 base reference identity")
        prior_folder = project.path("results","development","t5","gam",base_reference)
        previous = storage.read(safe_child(prior_folder, "receipt.json"))
        prior = previous["spec"]
        locked = ("target","base_features","gam","shallow_tree","min_train_dates","fold_dates","maturity",
                  "optimization","benchmark_id","accounting","upstream","versions","action","label_version")
        if (storage.digest({"stage":"fit","spec":prior}) != base_reference or prior.get("base_reference")
                or any(prior[k] != spec[k] for k in ("delivery_id","cutoff"))
                or any(protocol[k] != prior["protocol"][k] for k in locked)
                or any(protocol["code"][k] != prior["protocol"]["code"][k] for k in
                       ("t5_gam","t5_data","methods","labels","t5_replay"))):
            raise ValueError("Incompatible T5 base model reference")
        parent = project.path("training","development","models","T5","gam",base_reference)
        _check_results(parent,prior_folder,base_reference,prior)
        spec["base_reference"] = base_reference
    with study.track(project.scope("training","development"), "fit", spec) as trial:
        training = project.path("training","development","models","T5","gam",trial.key)
        results = project.path("results","development","t5","gam",trial.key)
        new_fits = 0
        def build(temp):
            nonlocal new_fits
            indexed, details, decisions, coverage = t5_gam_fit.prepare(
                holding.iter_extended(project, {**state, "holding_metadata": protocol["additional_sources"]}, root), state["cutoff"], state["delivery_id"], holding.HOLDING_FEATURES)
            if parent and coverage["base_content_sha256"] != previous["coverage"]["base_content_sha256"]:
                raise ValueError("Base reference and extension do not have identical examples and labels")
            units = methods._units(indexed, minimum, width)
            manifest, parts, _ = t5_data._delivery(root,state["cutoff"],project.data,True)
            if storage.digest(manifest) != state["delivery_id"]:
                raise ValueError("T5 delivery changed during preparation")
            calendar, _ = t5_data._calendar(parts["t5_calendar"], manifest["sources"]["calendar"])
            prepared = meter.snapshot()
            fits, new_fits = t5_gam_fit.train_models(indexed, details, decisions, units, training, minimum=minimum,
                                                       optimization=bench["optimization"], extra_names=holding.HOLDING_FEATURES,
                                                       base_reference=parent, matched_control=True)
            fitted = meter.snapshot()
            scores = t5_gam_scores.compare(decisions, sorted(calendar))
            scores["state_action_groups"] = _state_action_groups(decisions, details)
            for group in ("base", "state"):
                common = [r for r in decisions if r["fixed"] is not None and r["y"] is not None
                          and r[group+"_gam"] is not None and r[group+"_tree"] is not None]
                shared = t5_gam_scores.compare(common, sorted(calendar))
                scores[group+"_three_way_common"] = {name: shared[group+"_gam_vs_"+name]
                                                       for name in ("fixed", group+"_tree")}
            selection = {}
            for phase in ("before_due", "at_due"):
                for group in ("base","state"):
                    comparison = [scores[group+"_three_way_common"][op]["by_phase"][phase] for op in ("fixed",group+"_tree")]
                    selection[group+"_"+phase] = all(v.get("block_95_usd") and v["block_95_usd"][0] > 0 for v in comparison)
            scores["eligible_to_replace"] = selection
            eligible = [r for r in decisions if not r["base_gap"] and r["y"] is not None]
            retained = [r for r in eligible if details[r["sample_id"]][0] is not None]
            missing = [r for r in eligible if details[r["sample_id"]][0] is None]
            def members(rows, key):
                return {r[key] for r in rows if r[key]}
            coverage["state_relative_to_eligible_base"] = {
                "retained_rows": len(retained), "missing_rows": len(missing),
                "lost_dates": len({r["decision_at"][:10] for r in eligible} - {r["decision_at"][:10] for r in retained}),
                "lost_known_holdings": len(members(eligible, "holding_id") - members(retained, "holding_id")),
                "missing_rows_without_holding_id": sum(not r["holding_id"] for r in missing),
                "lost_securities": len(members(eligible, "asset") - members(retained, "asset")),
                "reasons": dict(Counter(r["state_gap"] for r in missing))}
            coverage["securities"] = len({d["asset"] for d in decisions})
            coverage["decision_dates"] = len({d["decision_at"][:10] for d in decisions})
            # Keep every review including missing forecasts. Labels remain in the immutable source delivery.
            storage.write_lines(temp/"predictions.jsonl", ({k:v for k,v in d.items() if k != "y"} for d in decisions))
            storage.write(temp/"scores.json",scores)
            storage.write(temp/"fits.json",fits)
            storage.write(temp/"receipt.json",dict(run=trial.key, spec=spec, classification=trial.classification,
                coverage=coverage, profiles={"before":resources,"after_input":prepared,"after_models":fitted,"end":meter.snapshot()},
                model_directory=str(training), base_model_directory=str(parent or training), outputs={p:storage.file_hash(temp/p) for p in
                    ("predictions.jsonl","scores.json","fits.json")}))
        reused = not storage.publish(results, build)
        receipt = _check_results(training,results,trial.key,spec)
        trial.result = dict(run_id=trial.key,attempt=trial.attempt,reused=reused,new_fits=new_fits,
                            receipt=str(results/"receipt.json"),model_directory=str(training),
                            input_rows=receipt["coverage"]["reviews"])
        return trial.result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--base-reference")
    args = parser.parse_args()
    print(json.dumps(run(args.benchmark, args.base_reference)))
