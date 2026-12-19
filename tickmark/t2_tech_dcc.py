"""Run the fixed DCC comparison against a published technology ETF observation."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
import tempfile
from time import perf_counter

from threadpoolctl import threadpool_limits

from . import pipeline, storage, study, t2_dcc, t2_etf, t2_etf_data, t2_etf_models, t2_etf_state, t2_structure
from .layout import safe_child
from .resources import JobMeter

VARIANT = "tech_subsector_dcc"
FILES = ("dcc-asof.jsonl.gz", "dcc-evaluation.jsonl.gz", "summary.json")
MAX_JOB_BYTES = 3 * 1024**3


def bind(project, config, snapshot, base_run):
    delivery = t2_etf_data.preflight(project, config, snapshot=snapshot, tech_subsectors=True)
    if not delivery["ready"]:
        raise ValueError("; ".join(delivery["missing"]))
    if not re.fullmatch(r"[0-9a-f]{64}", base_run):
        raise ValueError("Use the full technology ETF observation run ID")
    scope = "development", "t2", t2_etf.TECH_VARIANT, base_run
    report = storage.read(project.path("analysis", *scope, "report.json"))
    result = project.path("results", *scope)
    manifest = storage.read(safe_child(result, "manifest.json"))
    signal = safe_child(result, "signals.jsonl.gz")
    checksum = manifest["files"]["signals.jsonl.gz"]
    if (report["run"] != base_run or manifest["run"] != base_run
            or report["input_id"] != delivery["delivery_id"] or report["cutoff"] != delivery["cutoff"]
            or report["design"]["state"]["parent"] != delivery["reference"]
            or report["summary"]["symbols"] != delivery["symbols"]
            or not signal.is_file() or not re.fullmatch(r"[0-9a-f]{64}", checksum)):
        raise ValueError("The published observation does not match the frozen technology ETF delivery")
    return delivery, signal, checksum, report["summary"]["inputs"]["input_sha256"]


def _implementation():
    return pipeline._implementation("t2_tech_dcc", "t2_dcc", "t2_etf_data", "t2_etf_models",
                                    "t2_structure", "t2_etf", "resources")


def _profile_spec():
    return {"variant": VARIANT, "implementation": _implementation(), "design": t2_dcc.TECH_DESIGN,
            "sessions": t2_structure.FIXTURE_DAYS}


def _profile_path(project):
    return project.path("training", "engineering", "t2", VARIANT,
                        storage.digest(_profile_spec()), "resources.json")


def _resources(meter):
    sample = t2_structure._resources(meter)
    if sample["job_peak_commit_bytes"] > MAX_JOB_BYTES:
        raise ValueError("Registered DCC job memory ceiling exceeded")
    return sample


def _evaluate(dest, loaded, signals, cutoff, meter):
    counts = {"forecast_rows": 0, "evaluation_rows": 0}
    with ExitStack() as stack:
        forecasts, evaluation = (stack.enter_context(t2_etf._compressed(dest, name)) for name in FILES[:2])

        def forecast(row):
            counts["forecast_rows"] += 1
            if counts["forecast_rows"] % 512 == 0:
                _resources(meter)
            # The bound observation already owns the sample and Ledoit鈥揥olf matrices.
            result = {**row, "packed_correlation": {"dcc": row["packed_correlation"]["dcc"]}}
            t2_etf._write_line(forecasts, result)

        def evaluate(row):
            counts["evaluation_rows"] += 1
            t2_etf._write_line(evaluation, row)

        with threadpool_limits(limits=1):
            score = t2_dcc.evaluate(loaded, signals, cutoff=cutoff, forecast_sink=forecast,
                                    evaluation_sink=evaluate, tech_comparison=True)
    if (counts["evaluation_rows"] != score["common_support"]["dates"]
            or not counts["forecast_rows"] or not score["full_basket"]["common_support"]["dates"]):
        raise ValueError("DCC did not produce the expected paired and full-basket score coverage")
    summary = {"rows": counts, "score": score}
    storage.write(dest / FILES[2], summary)
    return summary


def _fixture_signals(loaded):
    returns = loaded["returns"]
    symbols = loaded["symbols"]
    market = symbols.index(loaded["reference"])
    complete = t2_etf_models._roll_missing(returns, 60)
    for i, day in enumerate(loaded["sessions"]):
        relation, _ = t2_etf_models._relationship(
            returns, i, symbols, market, 60, len(returns), 2, complete
        )
        yield {"session": day, "decision_at": loaded["decision_at"][i], "relationship": relation}


def benchmark(project, meter):
    path = _profile_path(project)
    if path.is_file():
        return storage.read(path)
    fixture = t2_etf._fixture(tech_subsectors=True)
    for field in ("sessions", "decision_at", "returns"):
        fixture[field] = fixture[field][:t2_structure.FIXTURE_DAYS]
    folder = project.path("results", "engineering", "t2", VARIANT)
    folder.mkdir(parents=True, exist_ok=True)
    before = _resources(meter)
    start = perf_counter()
    with tempfile.TemporaryDirectory(prefix=".dcc-profile-", dir=folder) as stage:
        stage = Path(stage)
        result = _evaluate(stage, fixture, _fixture_signals(fixture), "2026-01-01", meter)
        payload_bytes = storage.tree_bytes(stage)
    after = _resources(meter)
    receipt = {"spec": _profile_spec(), "synthetic_only": True, "rows": result["rows"],
               "seconds": round(perf_counter() - start, 4), "resources": after,
               "read_write_bytes": {k: after[k] - before[k] for k in ("io_read_bytes", "io_write_bytes")},
               "temporary_payload_bytes": payload_bytes}
    storage.atomic_write(path, receipt)
    return receipt


def run(project, config, meter, snapshot, base_run):
    delivery, signal, checksum, original_inputs = bind(project, config, snapshot, base_run)
    profile = _profile_path(project)
    if storage.read(profile)["spec"] != _profile_spec():
        raise ValueError("The synthetic DCC resource profile does not match the implementation")
    protocol = {"target": "T2", "variant": VARIANT, "model": t2_dcc.TECH_DESIGN,
                "implementation": _implementation(), "symbols": delivery["symbols"],
                "scope": "exploratory_development_with_prior_exposure",
                "single_blas_thread": True, "job_peak_commit_limit_bytes": MAX_JOB_BYTES}
    spec = {"protocol": protocol, "cutoff": delivery["cutoff"], "delivery_id": delivery["delivery_id"],
            "base_observation_run": base_run, "base_signal_sha256": checksum}
    key = storage.digest(spec)
    scope = "development", "t2", VARIANT, key
    results = project.path("results", *scope)
    report = project.path("analysis", *scope, "report.json")

    def publish(dest):
        loaded = t2_etf_data.load(project, delivery)
        if loaded["audit"]["input_sha256"] != original_inputs or storage.file_hash(signal) != checksum:
            raise ValueError("The development input or published relationship signal changed")
        _resources(meter)
        _evaluate(dest, loaded, t2_etf_state._rows(signal), delivery["cutoff"], meter)
        storage.write(dest / "manifest.json", {
            "run": key, "files": {name: storage.file_hash(dest / name) for name in FILES}
        })

    with study.track(project.scope("training", "development"), "fit", spec) as trial:
        created = storage.publish(results, publish)
        t2_etf._verified(results, FILES, key)
        summary_path = safe_child(results, FILES[2])
        summary = storage.read(summary_path)
        score = summary["score"]
        output = {"run": key, "study_id": trial.key, "spec": spec, "evidence": protocol["scope"],
                  "resource_profile": str(profile), "base_signal": str(signal), "summary": str(summary_path),
                  "dcc_asof": str(safe_child(results, FILES[0])),
                  "paired_evaluation": str(safe_child(results, FILES[1])),
                  "available_cohort": score["common_support"], "full_basket": score["full_basket"]["common_support"],
                  "coverage": score["coverage"], "rows": summary["rows"]}
        new_report = not report.is_file()
        if new_report:
            storage.atomic_write(report, output)
        elif storage.read(report) != output:
            raise ValueError("The immutable DCC report differs from the saved comparison")
        trial.result = {"target": "T2", "variant": VARIANT, "run": key, "report": str(report)}
        receipt = project.path("training", "development", "t2", "attempts", f"{trial.attempt}.json")
        result = {**trial.result, "receipt": str(receipt), "status": "historical_development_complete",
                  "new_computation": created, "payload_verified": True, "resources": _resources(meter),
                  "new_payload_bytes": (storage.tree_bytes(results) if created else 0)
                                       + (report.stat().st_size if new_report else 0)}
        storage.atomic_write(receipt, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "benchmark", "run"))
    parser.add_argument("--observation-run")
    parser.add_argument("--historical-snapshot")
    args = parser.parse_args()
    project, config = pipeline.LAYOUT, pipeline.CONFIG
    if args.action == "benchmark":
        output = benchmark(project, JobMeter())
    else:
        if not args.observation_run or not args.historical_snapshot:
            parser.error("Select the frozen technology ETF observation run and historical snapshot")
        if args.action == "status":
            delivery, signal, checksum, _ = bind(project, config, args.historical_snapshot, args.observation_run)
            output = {k: delivery[k] for k in ("delivery_id", "cutoff", "reference", "symbols")}
            output.update(ready=True, base_signal=str(signal), base_signal_sha256=checksum)
        else:
            output = run(project, config, JobMeter(), args.historical_snapshot, args.observation_run)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

