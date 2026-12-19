"""Refresh the published T2 state with a newer bound member snapshot and reuse daily fits."""
import argparse
from collections import Counter
import gzip
import json
import re
from pathlib import Path

from . import pipeline, storage, study, t2_etf, t2_etf_data
from .layout import safe_child
from .resources import JobMeter

VARIANT = "industry_observation_state_refresh"
FILES = ("state-delta.jsonl.gz", "summary.json")


def _base(project, run):
    if not re.fullmatch(r"[a-f0-9]{64}", run):
        raise ValueError("Select the complete T2 observation run ID")
    results = project.path("results", "development", "t2", t2_etf.VARIANT, run)
    report = project.path("analysis", "development", "t2", t2_etf.VARIANT, run, "report.json")
    manifest = t2_etf._verified(results, t2_etf.RESULT_FILES, run)
    info = storage.read(report)
    if info["run"] != run:
        raise ValueError("T2 base report does not bind to the requested run")
    return results, manifest, info


def _rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def iter_state(project, base_run, refresh_run=None):
    """Read the latest state with only the bound state rows replaced."""
    base, manifest, _ = _base(project, base_run)
    rows = _rows(safe_child(base, "state.jsonl.gz"))
    if refresh_run is None:
        yield from rows
        return
    if not re.fullmatch(r"[a-f0-9]{64}", refresh_run):
        raise ValueError("Select the complete T2 state refresh ID")
    delta = project.path("results", "development", "t2", VARIANT, refresh_run)
    identity = t2_etf._verified(delta, FILES, refresh_run)
    if identity["base_run"] != base_run or identity["base_state_sha256"] != manifest["files"]["state.jsonl.gz"]:
        raise ValueError("T2 state refresh has a different base state")
    patches = iter(_rows(safe_child(delta, "state-delta.jsonl.gz")))
    patch = next(patches, None)
    for row in rows:
        if patch is not None and patch["session"] < row["session"]:
            raise ValueError("T2 state patch is unordered or its decision session does not exist")
        if patch is not None and patch["session"] == row["session"]:
            if patch["decision_at"] != row["decision_at"]:
                raise ValueError("T2 state refresh has a different decision clock")
            yield patch
            patch = next(patches, None)
        else:
            yield row
    if patch is not None:
        raise ValueError("T2 state refresh extends outside the base session grid")


def refresh(project, config, meter, base_run, snapshot):
    results, manifest, base = _base(project, base_run)
    state = t2_etf_data.preflight(project, config, snapshot=snapshot)
    if not state["ready"]:
        return state, 2
    if state["cutoff"] != base["cutoff"]:
        raise ValueError("A source cutoff change requires a new T2 full fit")
    spec = {"target": "T2", "variant": VARIANT, "cutoff": state["cutoff"], "delivery_id": state["delivery_id"],
            "base_run": base_run, "base_state_sha256": manifest["files"]["state.jsonl.gz"],
            "fit_identity": {"run": base_run}, "implementation": pipeline._implementation(
                "t2_etf_state", "t2_etf", "t2_etf_data")}
    key = storage.digest(spec)
    folder = project.path("results", "development", "t2", VARIANT, key)
    report = project.path("analysis", "development", "t2", VARIANT, key, "report.json")

    def build(staging):
        loaded = t2_etf_data.load(project, state)
        if loaded["audit"]["input_sha256"] != base["summary"]["inputs"]["input_sha256"]:
            raise ValueError("Daily inputs changed; a state-only T2 refresh cannot reuse the earlier fits")
        changed = 0
        additions = Counter()
        removals = Counter()
        with t2_etf._compressed(staging, FILES[0]) as sink:
            old = _rows(safe_child(results, "state.jsonl.gz"))
            new = t2_etf.state_records(loaded, 2)
            for previous, updated in zip(old, new, strict=True):
                if any(previous[key] != updated[key] for key in ("session", "decision_at")):
                    raise ValueError("Decision date/time changed and requires a full T2 fit")
                if previous["state"] == updated["state"]:
                    continue
                for symbol in previous["state"].keys() | updated["state"].keys():
                    before = previous["state"].get(symbol, {})
                    after = updated["state"].get(symbol, {})
                    for name in before.keys() | after.keys():
                        if before.get(name) != after.get(name):
                            if not name.startswith(("breadth_", "last30_")):
                                raise ValueError("Daily state features changed; a state-only T2 refresh cannot reuse the earlier fits")
                            if before.get(name) is None:
                                additions[name] += 1
                            if after.get(name) is None:
                                removals[name] += 1
                changed += 1
                t2_etf._write_line(sink, updated)
        storage.write(staging / "summary.json", {
            "updated_session_count": changed, "newly_available_values": dict(additions),
            "no_longer_available_values": dict(removals), "market_session_count": len(loaded["sessions"]),
            "snapshot": state["breadth_minute_snapshot"], "member_coverage": {
                name: loaded["audit"]["coverage"][name] for name in ("breadth", "last30")},
        })
        storage.write(staging / "manifest.json", {
            "run": key, "base_run": base_run, "base_state_sha256": spec["base_state_sha256"],
            "files": {name: storage.file_hash(staging / name) for name in FILES},
        })

    with study.track(pipeline._study_scope("development"), "evaluation", spec) as trial:
        created = storage.publish(folder, build)
        t2_etf._verified(folder, FILES, key)
        summary = storage.read(safe_child(folder, "summary.json"))
        result = {"run": key, "base_run": base_run, "summary": summary, "base_report": str(project.path(
            "analysis", "development", "t2", t2_etf.VARIANT, base_run, "report.json")),
            "base_state": str(safe_child(results, "state.jsonl.gz")),
            "delta_manifest": str(safe_child(folder, "manifest.json")), "fit_count": 0,
            "consumer": "tickmark.t2_etf_state.iter_state(project, base_run, refresh_run)"}
        if report.is_file():
            if storage.read(report) != result:
                raise ValueError("T2 state refresh report identity changed")
            report_bytes = 0
        else:
            storage.atomic_write(report, result)
            report_bytes = report.stat().st_size
        trial.result = {"target": "T2", "variant": VARIANT, "run": key, "report": str(report)}
        receipt = project.path("training", "development", "t2", "attempts", f"{trial.attempt}.json")
        record = {**trial.result, **result, "receipt": str(receipt), "resources": meter.snapshot(),
                  "incremental_bytes": report_bytes + (storage.tree_bytes(folder) if created else 0)}
        storage.atomic_write(receipt, record)
        return record, 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update the T2 member-state inputs without refitting daily models")
    parser.add_argument("--base-run", required=True)
    parser.add_argument("--historical-snapshot", required=True)
    args = parser.parse_args()
    output, code = refresh(pipeline.LAYOUT, pipeline.CONFIG, JobMeter(), args.base_run, args.historical_snapshot)
    print(json.dumps(output, indent=2))
    raise SystemExit(code)
