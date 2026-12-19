"""Historical T2 ETF observation; publish as-of features separately from evaluation labels."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import date, timedelta
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

from . import pipeline, storage, study
from .layout import safe_child
from .resources import JobMeter

VARIANT = "industry_observation"
TECH_VARIANT = "industry_observation_tech_subsectors"
WINDOWS = (1, 5, 20, 60)
MIN_DATES = 252
FOLD_DATES = 63
MAJOR_GAP = {"relative": .25, "additional_eligible_dates": 252}
BENCHMARK_DAYS = 1600
BENCHMARK_SEED = 20120817
DESIGN = {
    "target": "T2", "variant": VARIANT, "scope": "development",
    "state": {
        "total_return_windows": list(WINDOWS), "parent": "SPY", "daily_state_lag_sessions": 1,
        "volatility": "daily EWMA squared-return variance, lambda 0.94, annualized, 20 consecutive observations",
        "relative_volume": "latest completed lagged session over its preceding 20-session same-source mean",
        "member_inputs": "use admitted breadth and last 30 minutes only when observed; never fill from future",
    },
    "relationships": {"methods": ["sample", "Ledoit-Wolf"], "rolling_sessions": 60,
                      "realized_covariance_sessions": 20, "reference": "SPY", "return_input_lag_sessions": 1},
    "leading": {
        "model": "Ridge", "first_train_dates": MIN_DATES, "fold_dates": FOLD_DATES,
        "baseline": "target ETF and SPY own lagged information",
        "challenger": "same baseline with other ETFs' lagged information",
        "endpoint": "next regular session open to fifth regular session close",
        "fit_rule": "only matured outcomes strictly before the validation fold",
        "metric": "paired absolute error on identical held-out targets and dates",
    },
    "active_tilt": False, "selection": "fixed exploratory historical protocol",
    "legacy_materiality": MAJOR_GAP,
}

RESULT_FILES = ("state.jsonl.gz", "signals.jsonl.gz", "evaluation.jsonl.gz", "summary.json")
MODEL_FILES = ("model.joblib", "receipt.json")


def _modules():
    from . import t2_etf_data, t2_etf_models

    return t2_etf_data, t2_etf_models


def _design(tech_subsectors):
    if not tech_subsectors:
        return DESIGN
    return {**DESIGN, "variant": TECH_VARIANT,
            "state": {**DESIGN["state"], "parent": "XLK"},
            "relationships": {**DESIGN["relationships"], "reference": "XLK"},
            "leading": {**DESIGN["leading"], "baseline": "target ETF and XLK own lagged information"}}


def preflight(project, config, *, snapshot=None, tech_subsectors=False):
    source, _ = _modules()
    return source.preflight(project, config, snapshot=snapshot, tech_subsectors=tech_subsectors)


def _compound(raw, width, stage):
    import numpy as np

    n, cols = raw.shape
    values = np.full((n, cols), np.nan)
    if n <= width:
        return values
    if stage == 0:
        for i in range(width, n):
            values[i] = np.prod(1 + raw[i-width:i], axis=0) - 1
    elif stage == 1:
        windows = np.lib.stride_tricks.sliding_window_view(raw[:-1], width, axis=0)
        values[width:] = np.prod(1 + windows, axis=2) - 1
    else:
        # Prefix subtraction uses O(rows x assets), independent of the longest window.
        finite = np.isfinite(raw) & (raw > -1)
        logs = np.zeros_like(raw)
        np.log1p(raw, out=logs, where=finite)
        sums = np.vstack((np.zeros((1, cols)), np.cumsum(logs, axis=0)))
        bad = np.vstack((np.zeros((1, cols), dtype=int), np.cumsum(~finite, axis=0)))
        values[width:] = np.expm1(sums[width:n] - sums[:n-width])
        values[width:][bad[width:n] != bad[:n-width]] = np.nan
    return values


def _relative_volume(volume, sources, stage):
    import numpy as np

    out = np.full_like(volume, np.nan)
    # i is decision, i-1 is the last available ETF daily bar.
    if len(volume) <= 21:
        return out
    if stage == 0:
        for i in range(21, len(out)):
            prior = volume[i-21:i-1]
            same = (sources[i-21:i] == sources[i-1]).all(axis=0)
            denom = prior.mean(axis=0)
            ok = same & (sources[i-1] > 0) & (denom > 0)
            out[i, ok] = volume[i-1, ok] / denom[ok]
        return out
    if stage == 1:
        history = np.lib.stride_tricks.sliding_window_view(volume[:-1], 21, axis=0)
        source_history = np.lib.stride_tricks.sliding_window_view(sources[:-1], 21, axis=0)
        means = history[:, :, :-1].mean(axis=2)
        same = (source_history == source_history[:, :, -1:]).all(axis=2)
        numerator = history[:, :, -1]
    else:
        finite = np.isfinite(volume)
        sums = np.vstack((np.zeros((1, volume.shape[1])), np.cumsum(np.where(finite, volume, 0), axis=0)))
        missing = np.vstack((np.zeros((1, volume.shape[1]), dtype=int), np.cumsum(~finite, axis=0)))
        means = (sums[20:-2] - sums[:-22]) / 20
        changes = np.cumsum(np.vstack((np.zeros((1, volume.shape[1]), dtype=int),
                                      sources[1:] != sources[:-1])), axis=0)
        same = (changes[20:-1] == changes[:-21]) & (missing[20:-2] == missing[:-22])
        numerator = volume[20:-1]
    out[21:] = np.divide(numerator, means, out=np.full_like(means, np.nan),
                         where=same & (sources[20:-1] > 0) & (means > 0))
    return out


def _volatility(raw):
    import numpy as np

    out = np.full_like(raw, np.nan)
    current = np.zeros(raw.shape[1])
    count = np.zeros(raw.shape[1], dtype=int)
    for i in range(1, len(raw)):
        lagged = raw[i-1]
        known = np.isfinite(lagged)
        current = np.where(known, np.where(count > 0, .94 * current + .06 * lagged**2, lagged**2), 0)
        count = np.where(known, count + 1, 0)
        out[i] = np.where(count >= 20, np.sqrt(252 * current), np.nan)
    return out


def _number(value):
    from math import isfinite

    return float(value) if isfinite(value) else None


def state_records(loaded, stage):
    sessions, symbols = loaded["sessions"], loaded["symbols"]
    returns = loaded["returns"]
    reference = loaded.get("reference", "SPY")
    reference_index = symbols.index(reference)
    changes = {width: _compound(returns, width, stage) for width in WINDOWS}
    volume = _relative_volume(loaded["volume"], loaded["volume_source"], stage)
    volatility = _volatility(returns)
    attached = {f"{prefix}_{name}": series
                for prefix in ("breadth", "last30")
                for name, series in loaded[prefix].items()}
    for i, session in enumerate(sessions):
        rows = {}
        for j, symbol in enumerate(symbols):
            fields = {f"return_{width}": _number(values[i, j]) for width, values in changes.items()}
            fields.update({f"vs_{reference.lower()}_{width}": _number(values[i, j] - values[i, reference_index])
                           for width, values in changes.items()})
            fields.update(annualized_ewma_volatility=_number(volatility[i, j]), relative_volume_20=_number(volume[i, j]))
            fields.update({name: _number(values[i, j]) for name, values in attached.items()})
            if any(value is not None for value in fields.values()):
                rows[symbol] = fields
        yield {"session": session, "decision_at": loaded["decision_at"][i], "state": rows}


@contextmanager
def _compressed(folder, name):
    path = safe_child(folder, name)
    with path.open("wb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output, compresslevel=3, mtime=0) as stream:
        yield stream


def _write_line(stream, value):
    stream.write(storage.encode(value) + b"\n")


def _relationship_changes(previous, current):
    if not previous or not current:
        return None
    before = dict(zip(previous["symbols"], previous["market_beta"], strict=True))
    after = dict(zip(current["symbols"], current["market_beta"], strict=True))
    beta = [(symbol, after[symbol] - before[symbol]) for symbol in sorted(before.keys() & after.keys())]

    def pairs(relationship):
        symbols = relationship["symbols"]
        keys = ((left, right) for i, left in enumerate(symbols) for right in symbols[i:])
        return {key: value for key, value in zip(keys, relationship["residual_ledoit_wolf_corr"], strict=True)
                if key[0] != key[1] and value is not None}

    old, new = pairs(previous), pairs(current)
    corr = [(list(pair), new[pair] - old[pair]) for pair in sorted(old.keys() & new.keys())]
    return {"largest_market_beta_changes": sorted(beta, key=lambda item: (-abs(item[1]), item[0]))[:3],
            "largest_residual_correlation_changes": sorted(corr, key=lambda item: (-abs(item[1]), item[0]))[:3]}


def _run_models(loaded, stage, sink, *, fit_final=True):
    _, model = _modules()
    return model.evaluate(
        loaded["sessions"], loaded["symbols"], loaded["returns"],
        adjusted_open=loaded["adjusted_open"], adjusted_close=loaded["adjusted_close"],
        cutoff=loaded.get("cutoff", "2026-01-01"), stage=stage, min_train_dates=MIN_DATES,
        fold_dates=FOLD_DATES, fit_final=fit_final, record_sink=sink, reference=loaded.get("reference", "SPY"),
    )


def _signature_update(digest, value):
    import math

    def normalized(x):
        if isinstance(x, dict):
            return {k: normalized(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [normalized(v) for v in x]
        if isinstance(x, float):
            value = round(x, 6)
            return (value or 0.0) if math.isfinite(value) else None
        return x

    digest.update(storage.encode(normalized(value)))
    digest.update(b"\n")


def _fixture(tech_subsectors=False):
    import numpy as np

    days = []
    d = date(2012, 1, 3)
    while len(days) < BENCHMARK_DAYS:
        if d.weekday() < 5:
            days.append(d.isoformat())
        d += timedelta(days=1)
    symbols = ("SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC")
    if tech_subsectors:
        symbols = ("XLK", *(f"SIM{i:02d}" for i in range(1, len(symbols) - 1)))
    rng = np.random.default_rng(BENCHMARK_SEED)
    shape = len(days), len(symbols)
    returns = rng.normal(.0005, .008, size=shape)
    returns[:, 1:] += .65 * returns[:, :1]
    close = 100 * np.cumprod(1 + returns, axis=0)
    opened = close / (1 + rng.normal(0, .001, shape))
    volume = rng.integers(100000, 9000000, shape).astype(float)
    sources = np.ones(shape, dtype=int)
    sources[680:, 6] = 2
    for j, first in ((len(symbols) - 2, 470), (len(symbols) - 1, 880)):
        for panel in (returns, close, opened, volume):
            panel[:first, j] = np.nan
        sources[:first, j] = 0
    breadth = np.full(shape, np.nan)
    breadth[1020:] = rng.uniform(.2, .8, size=shape)[1020:]
    return {"sessions": tuple(days), "symbols": symbols, "returns": returns, "adjusted_close": close,
            "adjusted_open": opened, "volume": volume, "volume_source": sources,
            "breadth": {"breadth": breadth}, "last30": {"return": breadth / 100},
            "decision_at": tuple(d + "T23:59:59+00:00" for d in days), "reference": symbols[0]}


def _implementation():
    return pipeline._implementation("t2_etf", "t2_etf_data", "t2_etf_models", "resources")


def _bench_key(tech_subsectors=False):
    return {"fixture_seed": BENCHMARK_SEED, "days": BENCHMARK_DAYS, "design": _design(tech_subsectors),
            "implementation": _implementation(), "limits": {"threads": 1}}


def _bench_path(project, stage, tech_subsectors=False):
    key = _bench_key(tech_subsectors)
    return project.path("training", "engineering", "t2", key["design"]["variant"], "resources",
                        storage.digest(key), f"stage-{stage}.json")


def _meter_snapshot(meter, *, required=True):
    sample = meter.snapshot()
    if required and not {"job_peak_commit_bytes", "io_read_bytes", "io_write_bytes",
                         "process_peak_working_set_bytes"} <= sample.keys():
        raise ValueError("T2 requires complete process and job resource measurement")
    return sample


def benchmark(project, meter, stage, *, tech_subsectors=False):
    import sklearn
    from threadpoolctl import threadpool_limits

    key = _bench_key(tech_subsectors)
    variant = key["design"]["variant"]
    path = _bench_path(project, stage, tech_subsectors)
    if stage and not _bench_path(project, stage-1, tech_subsectors).is_file():
        raise ValueError("Record the preceding T2 resource stage first")
    if path.is_file():
        existing = storage.read(path)
        if existing["key"] != key or existing["stage"] != stage:
            raise ValueError("T2 resource profile identity mismatch")
        return {k: v for k, v in existing.items() if k not in ("folds", "key")} | {"receipt": str(path)}

    resources = _meter_snapshot(meter)
    project.path("results", "engineering", "t2", variant).mkdir(parents=True, exist_ok=True)
    fixture = _fixture(tech_subsectors)
    reference = hashlib.sha256()
    measurements = {}
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(
            prefix=".resource-", dir=project.path("results", "engineering", "t2", variant)) as tmp:
        tmp = Path(tmp)
        start = perf_counter()
        with _compressed(tmp, "state.jsonl.gz") as out:
            records = state_records(fixture, stage)
            if stage == 0:
                records = list(records)
            for row in records:
                _signature_update(reference, row)
                _write_line(out, row)
        measurements["state_seconds"] = perf_counter() - start
        start = perf_counter()
        with _compressed(tmp, "representative.jsonl.gz") as out:
            def write_record(row):
                _signature_update(reference, row)
                _write_line(out, row)

            summary, records, _ = _run_models(fixture, stage, write_record if stage == 2 else None, fit_final=False)
            for row in records:
                write_record(row)
        measurements["model_and_evaluation_seconds"] = perf_counter() - start
        payload_bytes = storage.tree_bytes(tmp)
    snapshot = _meter_snapshot(meter)
    receipt = {"key": key, "stage": stage, "kind": "synthetic_representative_fold_profile",
               "profile": ("reference", "vectorized_rolling_and_reused_features", "prefix_windows_and_streaming")[stage],
               "folds": summary["leading"].get("fold_trace", []), "canonical_rounded_sha256": reference.hexdigest(),
               "representative_output_bytes": payload_bytes, "formal_payload_bytes": 0,
               "seconds": measurements, "resources": snapshot,
               "io_delta_bytes": {k: snapshot[k] - resources[k] for k in ("io_read_bytes", "io_write_bytes")},
               "sklearn": sklearn.__version__}
    storage.atomic_write(path, receipt)
    if stage:
        previous = storage.read(_bench_path(project, stage-1, tech_subsectors))
        if previous["canonical_rounded_sha256"] != receipt["canonical_rounded_sha256"]:
            raise ValueError(f"T2 stage {stage} changes representative results; see {path}")
    return {k: v for k, v in receipt.items() if k not in ("folds", "key")} | {"receipt": str(path)}


def _checked_profile(project, tech_subsectors=False):
    key = _bench_key(tech_subsectors)
    paths = [_bench_path(project, stage, tech_subsectors) for stage in range(3)]
    if not all(p.is_file() for p in paths):
        raise ValueError("T2 training requires baseline and both optimization measurements for this implementation")
    profiles = [storage.read(path) for path in paths]
    if any(p["stage"] != i or p["key"] != key for i, p in enumerate(profiles)):
        raise ValueError("T2 optimization receipt identity mismatch")
    if len({p["canonical_rounded_sha256"] for p in profiles}) != 1:
        raise ValueError("T2 optimization must preserve representative predictions and state")
    return [{"receipt": str(path), "stage": p["stage"], "seconds": p["seconds"], "resources": p["resources"]}
            for path, p in zip(paths, profiles, strict=True)]


def _verified(folder, files, run):
    manifest = pipeline._verified_manifest(folder, files)
    if manifest["run"] != run:
        raise ValueError("T2 observation run identity failed")
    return manifest


def _coverage_update(counts, row):
    for symbol, fields in row["state"].items():
        for label, current in fields.items():
            if current is not None:
                counts[symbol][label] += 1


def _publish_result(directory, models, data, run, observer):
    from collections import defaultdict
    import joblib

    newly_fitted = False

    def build(staging):
        nonlocal newly_fitted

        counts = defaultdict(Counter)
        with ExitStack() as stack:
            sinks = {name: stack.enter_context(_compressed(staging, name)) for name in RESULT_FILES[:3]}
            for record in state_records(data, 2):
                _coverage_update(counts, record)
                _write_line(sinks["state.jsonl.gz"], record)

            positions = {session: i for i, session in enumerate(data["sessions"])}
            previous = None

            def sink(record):
                nonlocal previous
                if positions[record["session"]] % 128 == 0:
                    observer()
                audit = record.pop("outcomes")
                record["decision_at"] = data["decision_at"][positions[record["session"]]]
                record["relationship_changes"] = _relationship_changes(previous, record["relationship"])
                previous = record["relationship"]
                _write_line(sinks["signals.jsonl.gz"], record)
                if audit:
                    _write_line(sinks["evaluation.jsonl.gz"], {"session": record["session"], "outcomes": audit})

            summary, _, final = _run_models(data, 2, sink)
        if not final:
            raise ValueError("T2 expanding folds produced no final leading model")
        year_folds = summary["leading"].get("fold_trace", [])
        if not year_folds:
            raise ValueError("T2 leading validation produced no forward-fold evidence")
        if data.get("reference") == "XLK":
            expected = set(data["symbols"]) - {"XLK"}
            trained = set(final["baselines"])
            scored = set(summary["leading"]["by_symbol"])
            if trained != expected or scored != expected:
                raise ValueError(f"Missing technology ETF fits or paired scores: {sorted(expected - (trained & scored))}")
        storage.write(staging / "summary.json", {
            "market_sessions": len(data["sessions"]), "session_range": [data["sessions"][0], data["sessions"][-1]],
            "symbols": list(data["symbols"]), "inputs": data["audit"],
            "state_usable_by_symbol": {k: dict(v) for k, v in sorted(counts.items())}, **summary,
        })

        def save_models(dest):
            path = safe_child(dest, "model.joblib")
            joblib.dump(final, path, compress=3)
            loaded = joblib.load(path)
            if set(loaded) != set(final) or joblib.hash(loaded) != joblib.hash(final):
                raise ValueError("T2 model reload differs from fitted model")
            storage.write(dest / "receipt.json", {"run": run, "model_keys": sorted(final),
                                                   "roundtrip_hash": joblib.hash(final), "reload_verified": True})
            storage.write(dest / "manifest.json", {"run": run,
                                                   "files": {name: storage.file_hash(dest / name) for name in MODEL_FILES}})

        newly_fitted = storage.publish(models, save_models)
        _verified(models, MODEL_FILES, run)
        storage.write(staging / "manifest.json", {"run": run,
            "files": {name: storage.file_hash(staging / name) for name in RESULT_FILES}})

    created = storage.publish(directory, build)
    _verified(directory, RESULT_FILES, run)
    _verified(models, MODEL_FILES, run)
    return created, newly_fitted


def train(project, config, meter, *, snapshot=None, tech_subsectors=False):
    import sklearn
    from threadpoolctl import threadpool_limits

    source, model = _modules()
    state = preflight(project, config, snapshot=snapshot, tech_subsectors=tech_subsectors)
    if not state["ready"]:
        return state, 2
    profiles = _checked_profile(project, tech_subsectors)
    design = _design(tech_subsectors)
    variant = design["variant"]
    model_contract = model.DESIGN
    if tech_subsectors:
        model_contract = {**model_contract, "market": "XLK",
                          "leading": model_contract["leading"].replace("SPY", "XLK")}
    protocol = {**design, "model_contract": model_contract, "implementation": _implementation(),
                "versions": {name: version(name) for name in ("numpy", "scikit-learn", "pyarrow", "joblib")},
                "single_blas_thread": True,
                "resource_limits": {"max_job_peak_commit_bytes": 3 * 1024**3, "min_disk_free_bytes": 256 * 1024**2,
                                    "max_job_io_write_bytes": 1024**3} | config.get("t2_resource_limits", {})}
    spec = {"delivery_id": state["delivery_id"], "cutoff": state["cutoff"], "protocol": protocol}
    if tech_subsectors:
        spec["symbols"] = state["symbols"]
        spec["evidence_mode"] = state["evidence_mode"]
    key = storage.digest(spec)
    result_dir = project.path("results", "development", "t2", variant, key)
    models = project.path("training", "development", "t2", variant, key)
    report = project.path("analysis", "development", "t2", variant, key, "report.json")
    scope = project.scope("training", "development")
    for suffix in ("", "-journal", "-wal", "-shm"):
        safe_child(scope, "research_trials.sqlite3" + suffix)
    resource_start = _meter_snapshot(meter)
    limits = protocol["resource_limits"]
    peak_cap = limits["max_job_peak_commit_bytes"]
    disk_floor = limits["min_disk_free_bytes"]
    write_cap = limits["max_job_io_write_bytes"]

    def observe():
        sample = _meter_snapshot(meter)
        if sample["job_peak_commit_bytes"] > peak_cap or sample["io_write_bytes"] > write_cap:
            raise ValueError("T2 job exceeded its registered memory or write budget")
        if min(shutil.disk_usage(directory).free for directory in (scope, project.results, project.analysis)) < disk_floor:
            raise ValueError("T2 volume reached its registered free-space floor")
        return sample

    observe()
    with study.track(scope, "fit", spec) as trial, threadpool_limits(limits=1):
        data_seconds = 0.0
        if result_dir.is_dir():
            _verified(result_dir, RESULT_FILES, key)
            _verified(models, MODEL_FILES, key)
            created = fitted = False
        else:
            start = perf_counter()
            loaded = source.load(project, state)
            loaded["cutoff"] = state["cutoff"]
            data_seconds = perf_counter() - start
            observe()
            created, fitted = _publish_result(result_dir, models, loaded, key, observe)
        summary = storage.read(safe_child(result_dir, "summary.json"))
        output = {
            "run": key, "study_id": trial.key, "design": design, "model_contract": model_contract,
            "input_id": state["delivery_id"],
            "cutoff": state["cutoff"], "resources_profile": profiles, "summary": summary,
            "evidence": "historical_development_with_prior_exposure",
            "inputs_for_T3": str(safe_child(result_dir, "state.jsonl.gz")),
            "relationship_and_forecasts": str(safe_child(result_dir, "signals.jsonl.gz")),
            "validation_only": str(safe_child(result_dir, "evaluation.jsonl.gz")),
            "not_a_position_instruction": True,
        }
        if report.is_file():
            if storage.read(report) != output:
                raise ValueError("Same T2 run referred to a different report")
            report_bytes = 0
        else:
            storage.atomic_write(report, output)
            report_bytes = report.stat().st_size
        trial.result = {"target": "T2", "variant": variant, "run": key, "report": str(report),
                        "model": str(safe_child(models, "model.joblib"))}
        receipt = project.path("training", "development", "t2", "attempts", f"{trial.attempt}.json")
        resources = observe()
        result = {**trial.result, "status": "historical_development_complete",
                  "receipt": str(receipt), "fold_refits_performed": bool(created),
                  "new_final_model": bool(fitted), "reload_verified": True,
                  "new_payload_bytes": report_bytes + (storage.tree_bytes(result_dir) if created else 0)
                                       + (storage.tree_bytes(models) if fitted else 0),
                  "sklearn": sklearn.__version__, "markets": summary["session_range"], "market_sessions": summary["market_sessions"],
                  "input_seconds": round(data_seconds, 4), "resources": resources,
                  "io_delta_bytes": {k: resources[k] - resource_start[k] for k in ("io_read_bytes", "io_write_bytes")}}
        storage.atomic_write(receipt, result)
    return result, 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="T2 industry observation resource profile")
    cli.add_argument("action", choices=("benchmark",))
    cli.add_argument("--stage", type=int, required=True, choices=(0, 1, 2))
    cli.add_argument("--tech-subsectors", action="store_true")
    args = cli.parse_args()
    print(json.dumps(benchmark(pipeline.LAYOUT, JobMeter(), args.stage,
                               tech_subsectors=args.tech_subsectors), indent=2))
