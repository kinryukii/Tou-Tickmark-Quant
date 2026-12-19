"""Re-run a frozen T7 split recipe with an immutable, label-only valuation delivery."""
import argparse
import hashlib
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
import re

from . import data, layout, pipeline, storage, study, t7_split
from .resources import JobMeter


CLOCKS = ("decision_at", "entry_at", "valuation_at", "end_at")
MODE = "t7-valuation-label-repair-v1"


def _identity(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected a frozen T7 record identity")
    return value


def _metadata(project, cutoff, base_run_id, repair_id):
    folder = layout.safe_child(project.data, "T7", "valuation-repairs", repair_id)
    source = layout.safe_child(folder, "receipt.json")
    receipt = storage.read(source)
    if receipt["repair_id"] != repair_id or receipt["base_run_id"] != base_run_id:
        raise ValueError("T7 valuation repair targets a different bundle or base run")
    count = receipt["count"]
    if type(count) is not int or count <= 0:
        raise ValueError("T7 valuation repair bundle contains no admitted paths")
    checksum = receipt["sha256"]
    if isinstance(checksum, dict):
        checksum = checksum["paths.jsonl"]
    _identity(checksum)
    registration = project.path("training", t7_split.SCOPE, t7_split.ROLE, "split_training",
                                base_run_id, "valuation_repairs", repair_id, "registration.json")
    if Path(receipt["registration"]) != registration or receipt["hashes"]["paths.jsonl"] != checksum:
        raise ValueError("T7 repair receipt changed the registration or path checksum")
    declaration = storage.read(registration)
    base_output = project.path("results", t7_split.SCOPE, t7_split.ROLE, "split_training",
                               base_run_id, "receipt.json")
    base_receipt = storage.read(base_output)
    if (storage.digest(declaration) != repair_id or declaration["base_run_id"] != base_run_id
            or declaration["cutoff"] != cutoff or declaration["target"] != "T7"
            or declaration["scope"] != "exploratory_development"
            or not declaration["purpose"].startswith("fill only missing five-close valuation paths")
            or base_receipt["run_id"] != base_run_id
            or declaration["baseline_decisions_sha256"] != base_receipt["files"]["decisions.jsonl"]
            or count > declaration["expected_paths"]):
        raise ValueError("T7 repair is not bound to the admitted baseline and development purpose")
    sessions = {asset: [data._day(day) for day in security["sessions"]]
                for asset, security in declaration["securities"].items()}
    if (not sessions or any(not days or sorted(set(days)) != days for days in sessions.values())
            or sum(len(days) for days in sessions.values()) != declaration["expected_security_sessions"]):
        raise ValueError("Invalid security/session bounds in T7 valuation repair registration")
    last = max(days[-1] for days in sessions.values())
    if last >= min(cutoff, data.HARD_STOP):
        raise ValueError("T7 repair is not a physically bounded development projection")
    payload = layout.safe_child(folder, "paths.jsonl")
    return payload, {
        "repair_id": repair_id, "base_run_id": base_run_id, "count": count,
        "last_knowledge_date": last, "security_sessions": sessions,
        "receipt_sha256": storage.file_hash(source), "paths_sha256": checksum,
    }


def _read_patches(path, binding):
    hasher = hashlib.sha256()
    result = defaultdict(dict)
    count = 0
    with path.open("rb") as stream:
        for line in stream:
            count += 1
            if count > binding["count"]:
                raise ValueError("T7 repair bundle exceeded its registered path count")
            hasher.update(line)
            row = json.loads(line)
            decision, entry, valuation, end = tuple(data._stamp(row[key]) for key in CLOCKS)
            asset, path_values = row["asset"], row["path"]
            allowed = binding["security_sessions"].get(asset, ())
            horizon = tuple(day for day in allowed if entry[:10] <= day <= valuation[:10])
            if (not decision < entry < valuation < end or end[:10] > binding["last_knowledge_date"]
                    or len(horizon) != 5 or (horizon[0], horizon[-1]) != (entry[:10], valuation[:10])):
                raise ValueError("A T7 repair row has an unexpected clock or is outside the admitted sessions")
            if not isinstance(asset, str) or not asset or asset in result[decision]:
                raise ValueError("Missing or duplicate repair security in a T7 decision")
            if (not isinstance(path_values, list) or len(path_values) != 5
                    or any(type(value) not in (float, int) or not isfinite(value) or value <= -1
                           for value in path_values)):
                raise ValueError("A T7 repair must contain five finite cumulative gross close returns")
            result[decision][asset] = ((entry, valuation, end), tuple(path_values))
    if count != binding["count"] or hasher.hexdigest() != binding["paths_sha256"]:
        raise ValueError("T7 valuation repair payload differs from its frozen identity")
    return result


def _overlay(days, patches):
    remaining = set(patches)
    for day in days:
        decision = data._stamp(day["decision_at"])
        if decision not in patches:
            yield day
            continue
        if decision not in remaining:
            raise ValueError("Duplicate T7 decision while applying a repair")
        remaining.remove(decision)
        clock = tuple(data._stamp(day[key]) for key in CLOCKS[1:])
        values = dict(day["asset_paths"])
        for asset, (expected, path) in patches[decision].items():
            if clock != expected or asset in values:
                raise ValueError("T7 repair must match the original horizon and fill an otherwise missing path")
            values[asset] = path
        yield dict(day, asset_paths=values)
    if remaining:
        raise ValueError("Registered valuation repair dates are absent from the frozen T7 source")


def _samples(project, cutoff, recipe, patches):
    days = t7_split.t7_split_risk.read_sessions(project, cutoff, recipe["source_binding"])
    rows = tuple(t7_split._samples(_overlay(days, patches)))
    for row in rows:
        bound = patches.get(data._stamp(row["decision_at"]))
        if not bound:
            continue
        positive = {a for action in row["actions"] for a, weight in action["weights"].items() if weight > 0}
        if not bound.keys() <= positive:
            raise ValueError("T7 repair contains an asset outside the original matched-action holdings")
    return rows


def rerun(project, cutoff, base_run_id, repair_id):
    base_run_id, repair_id = _identity(base_run_id), _identity(repair_id)
    scope, role = t7_split.SCOPE, t7_split.ROLE
    base = project.path("training", scope, role, "split_training", base_run_id, "registration.json")
    original = storage.read(base)
    current = t7_split._recipe(project, cutoff)
    if storage.digest(original) != base_run_id or storage.digest(current) != base_run_id:
        raise ValueError("T7 split recipe, frozen inputs or implementation changed since the base run")
    path, bound = _metadata(project, cutoff, base_run_id, repair_id)
    recipe = original | {
        "valuation_repair": bound | {
            "mode": MODE, "implementation": storage.file_hash(__file__),
            "rule": "add missing realized five-close paths only; feature clocks and action set unchanged",
        }
    }
    run_id = storage.digest(recipe)
    training = project.path("training", scope, role, "split_training", run_id)
    output = project.path("results", scope, role, "split_training", run_id)
    registration, receipt_path = training / "registration.json", output / "receipt.json"
    meter = JobMeter()

    def build(folder):
        patches = _read_patches(path, bound)
        rows = _samples(project, cutoff, recipe, patches)
        t7_split._build(folder, run_id, recipe, rows, meter)
        result_path = folder / "receipt.json"
        result = storage.read(result_path)
        storage.write(result_path, result | {"valuation_repair": bound, "evidence": "exploratory_development"})

    with study.track(project.scope("training", scope), "fit", {"protocol": recipe, "cutoff": cutoff}) as trial:
        storage.publish(training, lambda folder: storage.write(folder / "registration.json", recipe))
        if storage.digest(storage.read(registration)) != run_id:
            raise ValueError("T7 valuation repair changed after rerun registration")
        storage.publish(output, build)
        result = t7_split._verify(output, run_id)
        if result["valuation_repair"] != bound:
            raise ValueError("T7 split rerun receipt differs from its registered valuation repair")
        trial.result = dict(run_id=run_id, receipt=str(receipt_path), folds=result["folds"], status=result["status"])
    return {
        "status": "completed", "run_id": run_id, "base_run_id": base_run_id, "repair_id": repair_id,
        "receipt": str(receipt_path), "registration": str(registration), "publication": result,
        "attempt": trial.attempt,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--repair", required=True)
    args = parser.parse_args()
    print(storage.encode(rerun(pipeline.LAYOUT, pipeline.CUTOFF, args.base, args.repair)).decode("utf-8"))


if __name__ == "__main__":
    main()
