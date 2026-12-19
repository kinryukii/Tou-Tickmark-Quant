"""Train the registered T6 next-open quantile trees on admitted development data."""
import argparse
import json
import re

from . import pipeline, storage, study, t6_overnight_proxy as proxy
from .layout import safe_child
from .resources import JobMeter


METHOD = "t6-next-open-shallow-quantile-trees-v1"
PROXY_CODE = ("t6_overnight_tree", "t6_overnight_tree_engine", "t6_overnight_tree_fit",
              "t6_overnight_tree_baseline", "t6_overnight_tree_scores", "t6_gap")


def _benchmark(project, key):
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("T6 benchmark key must identify a registered engineering artifact")
    path = project.path("training", "engineering", "t6", "overnight-tree-benchmark", key, "benchmark.json")
    payload = storage.read(path)
    selected = payload["selected_by_measurement"]
    if (storage.digest(payload) != key or not payload["identical_tree_and_prediction_hashes"]
            or [stage["stage"] for stage in payload["stages"]] != list(range(6))
            or selected not in range(6) or payload["fresh_process_repeats"] < 3
            or payload["engine_sha256"] != pipeline._implementation("t6_overnight_tree_engine")["t6_overnight_tree_engine"]):
        raise ValueError("T6 training needs a validated five-round benchmark of the current tree engine")
    picked = payload["stages"][selected]
    peak = picked["median_peak_job_commit_bytes"] or picked["median_peak_working_set_bytes"]
    if not isinstance(peak, int) or peak <= 0:
        raise ValueError("T6 benchmark does not establish a peak memory measurement")
    return selected, payload, peak


def _published_receipt(path, spec, training, key):
    receipt = storage.read(safe_child(path, "receipt.json"))
    if (receipt["run"] != key or storage.encode(receipt["spec"]) != storage.encode(spec)
            or set(receipt["outputs"]) != {"oof.jsonl.gz", "scores.json"}
            or set(receipt["fit_outputs"]) != {"models.joblib", "folds.json"}
            or any(storage.file_hash(safe_child(path, name)) != expected
                   for name, expected in receipt["outputs"].items())
            or any(storage.file_hash(safe_child(training, "fit", name)) != expected
                   for name, expected in receipt["fit_outputs"].items())):
        raise ValueError("T6 tree publication failed dependency or payload verification")
    return receipt


def run(benchmark_key, baseline_run):
    meter = JobMeter()
    import joblib
    import numpy as np
    import sklearn

    from . import t6_overnight_tree_baseline as baseline
    from . import t6_overnight_tree_fit as tree_fit
    from . import t6_overnight_tree_scores as tree_scores
    from .t6_overnight_tree_engine import TREE_PARAMETERS

    project, source = pipeline.LAYOUT, pipeline.LAYOUT.data
    optimization, benchmark, peak = _benchmark(project, benchmark_key)
    if (benchmark["tree_parameters"] != TREE_PARAMETERS
            or benchmark["model_versions"] != {"numpy": np.__version__, "scikit-learn": sklearn.__version__}):
        raise ValueError("T6 benchmark tree parameters or library versions differ from the training environment")
    start_resources = meter.snapshot()
    available = start_resources.get("system_available_physical_bytes")
    if available is not None and available < peak:
        raise MemoryError("Free physical RAM is below the measured representative T6 job peak")

    state, roster, files, _, _ = proxy.t6_vintage_delivery._snapshot(
        source, pipeline.CUTOFF, expanded=True, earlier_roster=True,
    )
    cutoff = state["cutoff"]
    calendar = proxy.t6_roster.read_calendar(source, roster)
    first = state["daily_training_first_decision"]
    last = min(sorted(calendar)[-2], max(item["last"] for item in roster["quarters"]))
    etfs = proxy._etf_sources(source, cutoff)
    proxy_spec = proxy._registered(project, state, first, last, "train", etfs)
    parent = baseline.plan(project, proxy_spec, baseline_run)
    protocol = dict(proxy_spec["protocol"], method=METHOD, linear_baseline=parent,
                    tree_parameters=TREE_PARAMETERS, target_transform="gap minus stock quantile",
                    selection="fixed parameters; no model or performance choice on historical outcomes",
                    crossing="ascending rearrangement; also retain raw native forecasts",
                    final_fit="all admitted feature rows with mature targets before cutoff; excluded from OOF",
                    fallback="C to B to A to E using shared price-line rules",
                    scores=tree_scores.SCORE_PROTOCOL)
    spec = dict(proxy_spec, protocol=protocol, protocol_id=storage.digest(protocol),
                benchmark={"key": benchmark_key, "optimization_stage": optimization,
                           "model_versions": benchmark["model_versions"]},
                implementation=proxy_spec["implementation"] | pipeline._implementation(*PROXY_CODE))
    with study.track(project.scope("training", "development"), "fit", spec) as trial:
        training = project.path("training", "development", "t6", "overnight-daily-proxy", trial.key)
        results = project.path("results", "development", "t6", "overnight-daily-proxy", trial.key)
        registration = safe_child(training, "registration.json")
        if not registration.exists():
            storage.atomic_write(registration, spec)
        if storage.encode(storage.read(registration)) != storage.encode(spec):
            raise ValueError("T6 tree registration changed")

        def build(temp):
            sessions, members = proxy.t6_roster.read(source, roster, cutoff)
            prices, peers = proxy.t6_vintage_delivery.load_daily(
                safe_child(source, "T6"), files, expanded=True, include_peers=True,
            )
            prices = proxy.t6_vintage._bounded_prices(prices, sessions, cutoff)
            benchmarks = proxy._etf_bars(source, etfs, sessions, cutoff)
            rows, days = proxy.make_panel(sessions, members, peers, prices, first, last, cutoff,
                                          benchmarks=benchmarks)
            del prices, peers, benchmarks
            coverage = proxy._coverage(rows)
            resources = {"before_read": start_resources, "panel_ready": meter.snapshot()}
            linear, linear_folds, line_arrays = baseline.load(project, parent, rows, days, cutoff)
            resources["linear_ready"] = meter.snapshot()
            fitted = tree_fit.fit_panel(rows, days, cutoff, linear_folds, optimization)
            resources["trees_ready"] = meter.snapshot()
            if not fitted["models"]:
                raise ValueError("T6 tree panel has no method with enough mature training data")

            scores = tree_scores.score(rows, linear, fitted["native"], fitted["raw"], fitted["matched"],
                                       fitted["day_ids"], fitted["folds"])
            zero_counts = {"comparable_rows": 0, "changed_rows": 0, "changed_availability_rows": 0}
            line_impact = {method: {line: dict(zero_counts) for line in ("stop", "defer", "resume")}
                           for method in tree_fit.proxy_fit.METHODS}
            oof_rows = proxy._write_predictions(temp / "oof.jsonl.gz",
                                                tree_fit.prediction_rows(rows, fitted, line_arrays, line_impact))
            scores["fallback_line_impact_vs_linear"] = line_impact
            scores["execution_evidence"] = "none; line differences count stock-days, not orders or fills"
            storage.write(temp / "scores.json", scores)

            fit = safe_child(training, "fit")
            fold_payload = {"folds": fitted["folds"], "final": fitted["final"],
                            "baseline_folds": [fold["fold"] for fold in linear_folds]}
            model_bundle = {"method": METHOD, "run": trial.key, "cutoff": cutoff, "quantiles": proxy.QUANTILES,
                            "tree_parameters": TREE_PARAMETERS, "models": fitted["models"]}

            def write_fit(stage):
                joblib.dump(model_bundle, stage / "models.joblib", compress=3)
                storage.write(stage / "folds.json", fold_payload)

            if not storage.publish(fit, write_fit):
                if storage.encode(storage.read(safe_child(fit, "folds.json"))) != storage.encode(fold_payload):
                    raise ValueError("T6 recovered fit folds differ from the registered panel")
                cached = joblib.load(safe_child(fit, "models.joblib"))
                if any(cached[field] != model_bundle[field] for field in
                       ("method", "run", "cutoff", "quantiles", "tree_parameters")):
                    raise ValueError("T6 recovered model metadata differs from the current fit")

            summary = {"folds": len(fitted["folds"]), "oof_rows": oof_rows, "final": fitted["final"],
                       "native_fitted_folds": {method: sum(fold["methods"][method]["status"] == "fit"
                                                          for fold in fitted["folds"])
                                               for method in tree_fit.METHODS}}
            resources["published_payloads"] = meter.snapshot()
            storage.write(temp / "receipt.json", {
                "run": trial.key, "spec": spec, "status": "development_proxy_trees_complete",
                "classification": trial.classification, "coverage": coverage, "summary": summary,
                "registration": str(registration), "resources": resources,
                "outputs": {name: storage.file_hash(temp / name) for name in ("oof.jsonl.gz", "scores.json")},
                "fit_outputs": {name: storage.file_hash(safe_child(fit, name))
                                for name in ("models.joblib", "folds.json")},
            })

        reused = not storage.publish(results, build)
        receipt = _published_receipt(results, spec, training, trial.key)
        trial.result = {"run": trial.key, "fit": str(safe_child(training, "fit")),
                        "receipt": str(safe_child(results, "receipt.json")), "reused": reused,
                        **{key: receipt[key] for key in ("status", "coverage", "summary", "resources")}}
        return trial.result


def main():
    from .t6_overnight_tree_baseline import DEFAULT_BASELINE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, help="key of the five-round engineering benchmark")
    parser.add_argument("--baseline", default=DEFAULT_BASELINE, help="registered linear next-open proxy run")
    args = parser.parse_args()
    print(json.dumps(run(args.benchmark, args.baseline), ensure_ascii=False))


if __name__ == "__main__":
    main()

