"""Versioned historical industry-structure training orchestration."""
import argparse
from contextlib import ExitStack
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import tempfile
from time import perf_counter

from . import pipeline, storage, study, t2_etf, t2_etf_state
from .layout import safe_child
from .resources import JobMeter

TARGET = "T2"
VARIANT = "sector_structure"
PARTS = ("hierarchical_clustering", "dcc")
FIXTURE_DAYS = 1350


def designs():
    from . import t2_clusters, t2_dcc

    return dict(zip(PARTS, (t2_clusters.DESIGN, t2_dcc.DESIGN), strict=True))


def _implementation():
    return pipeline._implementation("t2_structure", "t2_clusters", "t2_dcc", "t2_etf_data",
                                    "t2_etf", "t2_etf_state", "t2_etf_models")


def _state(project, config, snapshot, base_run, refresh_run):
    from . import t2_etf_data

    status = t2_etf_data.preflight(project, config, snapshot=snapshot)
    if not status["ready"]:
        return status
    try:
        if not base_run or not re.fullmatch(r"[a-f0-9]{64}", base_run):
            raise ValueError("Select the complete T2 observation base run")
        result = project.path("results", "development", "t2", t2_etf.VARIANT, base_run)
        manifest = storage.read(safe_child(result, "manifest.json"))
        signal = safe_child(result, "signals.jsonl.gz")
        if manifest["run"] != base_run or not signal.is_file():
            raise ValueError("The bound T2 observation signals were not published")
        report = project.path("analysis", "development", "t2", t2_etf.VARIANT, base_run, "report.json")
        base = storage.read(report)
        if base["run"] != base_run or base["cutoff"] != status["cutoff"]:
            raise ValueError("T2 observation run has a different development boundary")
        if refresh_run:
            if not re.fullmatch(r"[a-f0-9]{64}", refresh_run):
                raise ValueError("Invalid T2 state refresh ID")
            refreshed = project.path("results", "development", "t2", t2_etf_state.VARIANT, refresh_run)
            update = storage.read(safe_child(refreshed, "manifest.json"))
            if update["run"] != refresh_run or update["base_run"] != base_run:
                raise ValueError("T2 state refresh belongs to a different observation run")
    except (KeyError, ValueError, OSError) as exc:
        return {**status, "ready": False, "status": "missing_bound_t2_observation", "missing": [str(exc)]}
    return {**status, "base_run": base_run, "refresh_run": refresh_run, "signal": str(signal),
            "base_report": str(report), "signal_sha256": manifest["files"]["signals.jsonl.gz"]}


def status(project, config, *, snapshot=None, base_run=None, refresh_run=None):
    return _state(project, config, snapshot, base_run, refresh_run)


def _t2_run(loaded, signals, cutoff, stage, sink, audit, state_rows=None):
    from . import t2_clusters, t2_dcc

    if stage < 2:
        signals = list(signals())
        reusable = lambda: iter(signals)
    else:
        reusable = signals
    last = {}
    status = iter(state_rows) if state_rows is not None else iter(())
    state = next(status, None)

    def clusters(event):
        nonlocal state

        while state is not None and state["session"] < event["session"]:
            state = next(status, None)
        if state is not None and state["session"] == event["session"]:
            rows = state["state"]
            observation = []
            for group in event["groups"]:
                selected = [rows[s] for s in group if s in rows]
                strength = [r["vs_spy_20"] for r in selected if r["vs_spy_20"] is not None]
                breadth = [r["breadth_breadth"] for r in selected if r.get("breadth_breadth") is not None]
                observation.append({
                    "mean_vs_spy_20": sum(strength) / len(strength) if strength else None,
                    "mean_observed_member_breadth": sum(breadth) / len(breadth) if breadth else None,
                    "breadth_etf_coverage": len(breadth),
                })
            event = {**event, "group_context": observation}
        sink("hierarchical_clustering", event)
        last["hierarchical_clustering"] = event

    def dcc(event):
        sink("dcc", event)
        last["dcc"] = event

    asof_cluster = clusters
    asof_dcc = dcc
    if stage == 0:
        cluster_buffer, dcc_buffer = [], []
        asof_cluster, asof_dcc = cluster_buffer.append, dcc_buffer.append
    clusters_score = t2_clusters.evaluate(loaded, reusable(), cutoff=cutoff, stage=stage,
                                         forecast_sink=asof_cluster, evaluation_sink=lambda row: audit(
                                             "hierarchical_clustering", row))
    dcc_score = t2_dcc.evaluate(loaded, reusable(), cutoff=cutoff, forecast_sink=asof_dcc,
                               evaluation_sink=lambda row: audit("dcc", row))
    if stage == 0:
        for event in cluster_buffer:
            clusters(event)
        for event in dcc_buffer:
            dcc(event)
    return {"hierarchical_clustering": clusters_score, "dcc": dcc_score}, last


def _fixture():
    loaded = t2_etf._fixture()
    for key in ("sessions", "decision_at", "returns"):
        loaded[key] = loaded[key][:FIXTURE_DAYS]
    loaded["audit"] = {"synthetic": True}
    return loaded


def _fake_signals(loaded):
    from . import t2_etf_models

    ret, dates, symbols = loaded["returns"], loaded["sessions"], loaded["symbols"]
    market = symbols.index("SPY")
    complete = t2_etf_models._roll_missing(ret, 60)
    for i, day in enumerate(dates):
        relationship, _ = t2_etf_models._relationship(ret, i, symbols, market, 60, len(ret), 2, complete)
        yield {"session": day, "decision_at": loaded["decision_at"][i], "relationship": relationship}


def _resources(meter):
    report = meter.snapshot()
    if not {"process_peak_working_set_bytes", "io_read_bytes", "io_write_bytes", "job_peak_commit_bytes"} <= report.keys():
        raise ValueError("Representative job and process measurements are required")
    return report


def _bench_key():
    return {"target": TARGET, "days": FIXTURE_DAYS, "methods": designs(),
            "implementation": _implementation(), "single_blas_thread": True}


def _benchmark_path(project, stage):
    return project.path("training", "engineering", TARGET.lower(), VARIANT, "resources",
                        storage.digest(_bench_key()), f"profile-{stage}.json")


def _hash_event(digest, row):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [clean(v) for v in value]
        if isinstance(value, float):
            return (round(value, 7) or 0.0) if math.isfinite(value) else None
        return value

    digest.update(storage.encode(clean(row)) + b"\n")


def benchmark(project, meter, stage):
    from threadpoolctl import threadpool_limits

    key = _bench_key()
    receipt = _benchmark_path(project, stage)
    if receipt.is_file():
        saved = storage.read(receipt)
        if saved["identity"] != key or saved["stage"] != stage:
            raise ValueError("Invalid representative benchmark receipt")
        return saved
    prior = storage.read(_benchmark_path(project, stage-1)) if stage else None
    folder = project.path("results", "engineering", TARGET.lower(), VARIANT)
    folder.mkdir(parents=True, exist_ok=True)
    loaded = _fixture()
    start_resources = _resources(meter)
    digests = {f"{name}/{role}": hashlib.sha256() for name in PARTS for role in ("asof", "audit")}
    start = perf_counter()
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(prefix=".representative-", dir=folder) as temp:
        tmp = Path(temp)
        with ExitStack() as stack:
            streams = {name: stack.enter_context(t2_etf._compressed(tmp, name.replace("/", "-") + ".jsonl.gz"))
                       for name in digests}

            def emit(name, role, row):
                key = f"{name}/{role}"
                _hash_event(digests[key], row)
                t2_etf._write_line(streams[key], row)

            def sink(name, row):
                emit(name, "asof", row)

            def audit(name, row):
                emit(name, "audit", row)

            raw_signals = tuple(_fake_signals(loaded))
            _t2_run(loaded, lambda: iter(raw_signals), "2026-01-01", stage, sink, audit)
        projected_bytes = storage.tree_bytes(tmp)
    resources = _resources(meter)
    current = {name: h.hexdigest() for name, h in digests.items()}
    if prior is not None and prior["paired_output_signatures"] != current:
        raise ValueError("The optimization changed representative as-of or evaluation outputs")
    saved = {"identity": key, "stage": stage, "receipt": str(receipt), "synthetic_only": True,
             "paired_output_signatures": current, "elapsed_s": round(perf_counter() - start, 5),
             "temporary_payload_bytes": projected_bytes, "resources": resources,
             "io_delta_bytes": {k: resources[k] - start_resources[k] for k in ("io_read_bytes", "io_write_bytes")}}
    storage.atomic_write(receipt, saved)
    return saved


def _profiles(project):
    paths = [_benchmark_path(project, stage) for stage in range(3)]
    if not all(p.is_file() for p in paths):
        raise ValueError("Run three synthetic resource profiles (baseline and two optimization stages) before full training")
    profiles = [storage.read(path) for path in paths]
    if any(p["identity"] != _bench_key() or p["stage"] != stage for stage, p in enumerate(profiles)):
        raise ValueError("Representative resource receipt identity mismatch")
    if len({storage.digest(p["paired_output_signatures"]) for p in profiles}) != 1:
        raise ValueError("Representative outputs changed across optimization stages")
    return [{k: p[k] for k in ("stage", "receipt", "elapsed_s", "resources")} for p in profiles]


def train(project, config, meter, *, snapshot=None, base_run=None, refresh_run=None):
    import joblib
    from threadpoolctl import threadpool_limits

    state = _state(project, config, snapshot, base_run, refresh_run)
    if not state["ready"]:
        return state, 2
    profiles = _profiles(project)
    protocol = {"target": TARGET, "variant": VARIANT, "designs": designs(),
                "implementation": _implementation(), "selection": "fixed development evaluation on exposed historical data",
                "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pyarrow", "joblib")},
                "thread_limit": 1, "job_peak_commit_limit_bytes": 3 * 1024**3}
    inputs = {"source_delivery": state["delivery_id"], "base_observation": base_run, "state_refresh": refresh_run}
    spec = {"cutoff": state["cutoff"], "delivery_id": storage.digest(inputs), "inputs": inputs, "protocol": protocol}
    key = storage.digest(spec)
    target_path = TARGET.lower(), VARIANT, key
    results = project.path("results", "development", *target_path)
    models = project.path("training", "development", *target_path)
    report = project.path("analysis", "development", *target_path, "report.json")
    file_names = tuple(f"{name}-{kind}.jsonl.gz" for name in PARTS for kind in ("asof", "evaluation"))
    from . import t2_etf_data

    start = _resources(meter)
    created_model = False

    def bound_resources():
        resources = _resources(meter)
        if resources["job_peak_commit_bytes"] > protocol["job_peak_commit_limit_bytes"]:
            raise ValueError("Registered resource ceiling exceeded")
        return resources

    def write(staging):
        nonlocal created_model

        loaded = t2_etf_data.load(project, state)
        previous = storage.read(Path(state["base_report"]))
        if previous["summary"]["inputs"]["input_sha256"] != loaded["audit"]["input_sha256"]:
            raise ValueError("Industry structure requires the daily panel bound to the frozen Ledoit-Wolf baseline")
        if storage.file_hash(Path(state["signal"])) != state["signal_sha256"]:
            raise ValueError("Frozen T2 signal payload failed checksum")
        bound_resources()
        with ExitStack() as stack:
            asof_streams = {name: stack.enter_context(t2_etf._compressed(staging, f"{name}-asof.jsonl.gz"))
                            for name in PARTS}
            evaluation_streams = {name: stack.enter_context(t2_etf._compressed(staging, f"{name}-evaluation.jsonl.gz"))
                                  for name in PARTS}
            counts = dict.fromkeys((*asof_streams, *evaluation_streams), 0)

            def sink(name, row):
                counts[name] += 1
                if counts[name] % 512 == 0:
                    bound_resources()
                if "outcomes" in row:
                    raise ValueError("Outcome fields cannot be written into as-of artifacts")
                t2_etf._write_line(asof_streams[name], row)

            def audit(name, row):
                t2_etf._write_line(evaluation_streams[name], row)

            def signals():
                yield from t2_etf_state._rows(Path(state["signal"]))

            scores, final = _t2_run(loaded, signals, state["cutoff"], 2, sink, audit,
                                    t2_etf_state.iter_state(project, base_run, refresh_run))
        if not all(counts.values()) or not all(final.values()):
            raise ValueError("Candidate method did not deliver a trained or observed final state")
        storage.write(staging / "summary.json", {"sessions": len(loaded["sessions"]),
            "session_range": [loaded["sessions"][0], loaded["sessions"][-1]], "symbols": list(loaded["symbols"]),
            "input_audit": loaded["audit"], "published_rows": counts, "scores": scores})

        def save(dest):
            path = dest / "model.joblib"
            joblib.dump(final, path, compress=3)
            verified = joblib.load(path)
            if joblib.hash(final) != joblib.hash(verified):
                raise ValueError("Candidate final state reload failed")
            storage.write(dest / "manifest.json", {"run": key, "files": {"model.joblib": storage.file_hash(path)},
                                                  "reload_verified": True})

        created_model = storage.publish(models, save)
        t2_etf._verified(models, ("model.joblib",), key)
        storage.write(staging / "manifest.json", {"run": key, "files": {
            name: storage.file_hash(staging / name) for name in (*file_names, "summary.json")}})

    with study.track(pipeline._study_scope("development"), "fit", spec) as trial, threadpool_limits(limits=1):
        created = storage.publish(results, write)
        t2_etf._verified(results, (*file_names, "summary.json"), key)
        t2_etf._verified(models, ("model.joblib",), key)
        summary = storage.read(safe_child(results, "summary.json"))
        output = {"study_id": trial.key, "run": key, "target": TARGET, "variant": VARIANT, "inputs": inputs,
                  "cutoff": state["cutoff"], "design": protocol["designs"], "development_only": True,
                  "summary": summary, "profiles": profiles, "prediction_directory": str(results),
                  "model": str(safe_child(models, "model.joblib"))}
        if report.is_file():
            if storage.read(report) != output:
                raise ValueError("Report differs for an existing immutable experiment")
            report_bytes = 0
        else:
            storage.atomic_write(report, output)
            report_bytes = report.stat().st_size
        trial.result = {"target": TARGET, "variant": VARIANT, "run": key, "report": str(report)}
        receipt = project.path("training", "development", TARGET.lower(), "attempts", f"{trial.attempt}.json")
        resources = bound_resources()
        result = {**trial.result, "status": "historical_development_complete", "receipt": str(receipt),
                  "new_computation": created, "reload_verified": True,
                  "new_payload_bytes": report_bytes + (storage.tree_bytes(results) if created else 0)
                                       + (storage.tree_bytes(models) if created_model else 0),
                  "session_range": summary["session_range"], "published_rows": summary["published_rows"],
                  "resources": resources, "read_write_bytes": {k: resources[k] - start[k]
                                                               for k in ("io_read_bytes", "io_write_bytes")}}
        storage.atomic_write(receipt, result)
    return result, 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark historical T2 industry structure methods")
    parser.add_argument("action", choices=("benchmark",))
    parser.add_argument("--stage", required=True, choices=(0, 1, 2), type=int)
    args = parser.parse_args()
    result = benchmark(pipeline.LAYOUT, JobMeter(), args.stage)
    print(json.dumps({k: v for k, v in result.items() if k != "identity"}, indent=2))
