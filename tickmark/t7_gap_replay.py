"""Re-evaluate the T7 split study with the registered March and April repairs."""
import argparse
from collections import defaultdict
from math import isfinite
import re
import sys

from . import data, layout, pipeline, storage, study, t7_april_backfill, t7_split, t7_valuation_repair
from .resources import JobMeter


def _april_metadata(project, cutoff, base_run, april_id):
    role = t7_april_backfill.ROLE
    training = project.path("training", "development", *role, april_id)
    output = project.path("results", "development", *role, april_id)
    spec = storage.read(training / "registration.json")
    receipt = storage.read(output / "receipt.json")
    dates = spec["decision_to_original_forecast_date"]
    if (storage.digest(spec) != april_id or spec["base_run"] != base_run
            or spec["cutoff"] != cutoff or spec["scope"] != "development"
            or receipt["run_id"] != april_id or receipt["prior_run"] != base_run
            or receipt["forecast_rows"] <= 0 or max(dates) >= cutoff):
        raise ValueError("April forecast repair differs from its admitted baseline or bounds")
    files = receipt["files"]
    if not re.fullmatch(r"[0-9a-f]{64}", files["forecasts.jsonl"]):
        raise ValueError("Unverifiable April forecast payload identity")
    return output / "forecasts.jsonl", dict(
        repair_id=april_id, dates=dates, forecast_rows=receipt["forecast_rows"],
        forecasts_sha256=files["forecasts.jsonl"], receipt_sha256=storage.file_hash(output / "receipt.json"),
    )


def _read_forecasts(path, binding, cutoff):
    if storage.file_hash(path) != binding["forecasts_sha256"]:
        raise ValueError("April forecasts changed after the repair freeze")
    records = storage.read_lines(path)
    if len(records) != binding["forecast_rows"]:
        raise ValueError("April repair count differs from the bound receipt")
    by_date = defaultdict(list)
    seen = set()
    for record in records:
        feature, decision, known, end = (data._stamp(record[k]) for k in
                ("features_available_at", "decision_at", "available_at", "end_at"))
        asset = record["asset"]
        value = record["prediction"]
        key = (decision, asset)
        if (key in seen or decision[:10] not in binding["dates"].values()
                or record["source_correction"] != binding["repair_id"] or record["original_prediction"] is not None
                or not feature <= decision < known < end or end[:10] >= cutoff
                or type(value) not in (int, float) or not isfinite(value)):
            raise ValueError("Invalid registered April T3 supplement row")
        seen.add(key)
        by_date[decision[:10]].append((asset, record["benchmark"], known, end, value))
    return by_date


def _forecast_overlay(days, forecasts, dates):
    seen = set()
    for day in days:
        clock = data._stamp(day["decision_at"])
        date = clock[:10]
        if date not in dates:
            yield day
            continue
        seen.add(date)
        scores = dict(day["scores"])
        for asset, benchmark, known, expiry, value in forecasts[dates[date]]:
            if known <= clock < expiry and day["universe"].get(asset) == benchmark:
                if asset in scores:
                    raise ValueError("April repair can only fill an otherwise absent decision score")
                scores[asset] = value
        joint = day["market"] is not None and any(day["universe"][asset] in day["sectors"] for asset in scores)
        yield dict(day, scores=scores, joint_signal=joint)
    if set(dates) != seen:
        raise ValueError("The original T7 source did not include all registered April decisions")


def rerun(project, cutoff, base_id, march_id, april_id, *, followup_base=None, followup_id=None):
    for identity in (base_id, march_id, april_id):
        t7_valuation_repair._identity(identity)
    scope, role = t7_split.SCOPE, t7_split.ROLE
    base = project.path("training", scope, role, "split_training", base_id, "registration.json")
    original = storage.read(base)
    if storage.digest(original) != base_id or storage.digest(t7_split._recipe(project, cutoff)) != base_id:
        raise ValueError("Original T7 split recipe changed")
    march_path, march = t7_valuation_repair._metadata(project, cutoff, base_id, march_id)
    april_path, april = _april_metadata(project, cutoff, base_id, april_id)
    repair = dict(base_run_id=base_id, march=march, april=april,
                  policy="fill absent realized paths in March and prior-session T3 scores on four April dates; "
                         "scope is exploratory; use identical split protocol and rerun the common controls",
                  implementation=storage.file_hash(__file__))
    if (followup_base is None) != (followup_id is None):
        raise ValueError("Specify both the prior replay and its follow-up valuation repair")
    followup_path = None
    if followup_id is not None:
        t7_valuation_repair._identity(followup_base)
        t7_valuation_repair._identity(followup_id)
        prior_path = project.path("results", scope, role, "split_training", followup_base)
        prior = t7_split._verify(prior_path, followup_base)["gap_repairs"]
        if prior["base_run_id"] != base_id or prior["march"] != march or prior["april"] != april:
            raise ValueError("Follow-up valuations target a different repaired replay")
        followup_path, followup = t7_valuation_repair._metadata(project, cutoff, followup_base, followup_id)
        repair["april_valuation"] = followup
    recipe = original | {"gap_repairs": repair}
    identity = storage.digest(recipe)
    training = project.path("training", scope, role, "split_training", identity)
    output = project.path("results", scope, role, "split_training", identity)
    meter = JobMeter()

    def build(folder):
        paths = t7_valuation_repair._read_patches(march_path, march)
        if followup_path is not None:
            followup_paths = t7_valuation_repair._read_patches(followup_path, followup)
            if paths.keys() & followup_paths.keys() or any(k[:10] not in april["dates"] for k in followup_paths):
                raise ValueError("Unexpected or duplicate decision clock in the April valuation overlay")
            paths.update(followup_paths)
        forecasts = _read_forecasts(april_path, april, cutoff)
        days = t7_split.t7_split_risk.read_sessions(project, cutoff, recipe["source_binding"])
        days = t7_valuation_repair._overlay(days, paths)
        rows = tuple(t7_split._samples(_forecast_overlay(days, forecasts, april["dates"])))
        for row in rows:
            repaired = paths.get(data._stamp(row["decision_at"]))
            if repaired and not repaired.keys() <= {asset for action in row["actions"] for asset in action["weights"]}:
                raise ValueError("T7 valuation repair references an asset outside the fixed alternatives")
        t7_split._build(folder, identity, recipe, rows, meter)
        receipt = folder / "receipt.json"
        storage.write(receipt, storage.read(receipt) | {"gap_repairs": repair})

    with study.track(project.scope("training", scope), "fit", {"protocol": recipe, "cutoff": cutoff}) as trial:
        storage.publish(training, lambda folder: storage.write(folder / "registration.json", recipe))
        if storage.digest(storage.read(training / "registration.json")) != identity:
            raise ValueError("T7 gap-repair registration changed")
        print(f"Registered T7 combined gap replay {identity}", file=sys.stderr, flush=True)
        storage.publish(output, build)
        results = t7_split._verify(output, identity)
        if results["gap_repairs"] != repair:
            raise ValueError("T7 gap-repair receipt differs from its registered inputs")
        trial.result = {"run_id": identity, "folds": results["folds"], "receipt": str(output / "receipt.json")}
    return {"run_id": identity, "receipt": str(output / "receipt.json"),
            "coverage": str(output / "coverage.json"), "comparison": str(output / "comparison.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--march", required=True)
    parser.add_argument("--april", required=True)
    parser.add_argument("--followup-base")
    parser.add_argument("--followup")
    args = parser.parse_args()
    print(storage.encode(rerun(pipeline.LAYOUT, pipeline.CUTOFF, args.base, args.march, args.april,
                               followup_base=args.followup_base, followup_id=args.followup)).decode())
