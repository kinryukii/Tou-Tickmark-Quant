"""Train and score T2's own-ETF plus SPY day/night Ridge study in development."""

import argparse
import gzip
import json
import shutil
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import pipeline, storage, study, t2_daynight_model as model, t2_etf, t2_etf_data, t2_rank1
from .layout import safe_child
from .resources import JobMeter


VARIANT = "etf_daynight_ridge"
PARITY_ATOL = model.PARITY_ATOL
MIN_FREE_DISK = 256 * 1024**2
MAX_COMMIT = 3 * 1024**3
PROTOCOL = {
    "target": "T2",
    "variant": VARIANT,
    "scope": "development",
    "evidence": "historical adjusted-bar proxy, previously examined development window",
    "universe": "11 US sector ETFs and SPY; SPY is a feature source only",
    "features_available": "through the preceding completed session; matching segment for each leg",
    "label": "next regular open to fifth regular close, five day and four overnight log returns",
    "comparisons": {"split": "day and night Ridge using their own feature families",
                    "direct": "Ridge on total log return using both feature families",
                    "legacy": "current own-ETF plus SPY close-to-close feature Ridge"},
    "search": "five sequential rounds in elapsed inner forward folds; matched row MAE",
    "outer": {"initial_sessions": t2_etf.MIN_DATES, "fold_sessions": t2_etf.FOLD_DATES,
              "purge_sessions": 5},
    "selection": "replay the frozen five-round rule over all allowed development, then refit all eligible rows",
    "metric": "same-row unweighted MAE of simple adjusted returns, reported in basis points",
    "interval": {"level": 0.95, "trials": t2_rank1.N_BOOT, "blocks": t2_rank1.BLOCKS,
                 "unit": "trading session including all its sector observations", "primary_block": 20,
                 "seed": t2_rank1.PROTOCOL["inference"]["seed"]},
    "retain_if": "primary paired gain interval lower endpoint strictly greater than zero",
    "parity_absolute_tolerance": PARITY_ATOL,
}

MODEL_FILES = ("model.joblib", "fit.json")
RESULT_FILES = ("oof.jsonl.gz", "summary.json")
REPORT_FILES = ("report.json",)


def _score(panel, fit):
    y = fit["targets"]
    forecasts = fit["predictions"]
    pair = np.isfinite(y) & np.isfinite(forecasts["split"]) & np.isfinite(forecasts["direct"])
    if not pair.any():
        raise ValueError("No matched development observations")
    loss = {name: np.abs(pred - y) * 1e4 for name, pred in forecasts.items()}
    delta = loss["direct"] - loss["split"]
    days = np.asarray(panel["sessions"])

    def metrics(mask):
        mae = {}
        for name, values in loss.items():
            available = mask & np.isfinite(values)
            if available.any():
                mae[name] = {"bp": float(values[available].mean()), "rows": int(available.sum())}
        return {"rows": int(mask.sum()), "sessions": int(mask.any(axis=1).sum()),
                "mae": mae, "gain_bp": float(delta[mask].mean())}

    date_mask = pair.any(axis=1)
    observed_days = days[date_mask]
    weights = pair.sum(axis=1)[date_mask]
    sums = np.where(pair, delta, 0.0).sum(axis=1)[date_mask]
    intervals = {block: t2_rank1._interval(sums, weights, block) for block in t2_rank1.BLOCKS}
    by_year = {}
    for year in sorted({d[:4] for d in observed_days}):
        year_mask = pair & np.char.startswith(days, year)[:, None]
        by_year[year] = metrics(year_mask)
    by_sector = {}
    for col, ticker in enumerate(panel["symbols"]):
        if pair[:, col].any():
            sector_mask = np.zeros_like(pair)
            sector_mask[:, col] = pair[:, col]
            by_sector[ticker] = metrics(sector_mask)
    fold_gains = []
    for start in range(t2_etf.MIN_DATES, len(days), t2_etf.FOLD_DATES):
        window = slice(start, start + t2_etf.FOLD_DATES)
        if pair[window].any():
            fold_gains.append(float(delta[window][pair[window]].mean()))
    legacy = pair & np.isfinite(loss["legacy"])
    legacy_gain = float((loss["legacy"] - loss["split"])[legacy].mean()) if legacy.any() else None
    return (pair, {**metrics(pair), "first_decision": str(observed_days[0]),
                   "last_decision": str(observed_days[-1]), "gain_95_intervals_bp": intervals,
                   "gain_vs_legacy_bp_on_legacy_rows": legacy_gain,
                   "folds_improved": sum(gain > 0 for gain in fold_gains), "folds": len(fold_gains),
                   "years_improved": sum(s["gain_bp"] > 0 for s in by_year.values()),
                   "by_year": by_year, "by_sector": by_sector, "retain": intervals[20][0] > 0})


def _write_oof(path, panel, fit, matched, cutoff):
    sessions = panel["sessions"]
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as output:
        for i, j in np.argwhere(matched):
            last = sessions[i + 5]
            if last >= cutoff:
                raise ValueError("Fold-out label crosses the development cutoff")
            forecasts = {k: float(v[i, j]) for k, v in fit["predictions"].items() if np.isfinite(v[i, j])}
            record = {"session": sessions[i], "decision_at": panel["decision_at"][i],
                      "symbol": panel["symbols"][j], "entry_session": sessions[i + 1],
                      "label_end_session": last, "observation_evidence": "historical_bar_proxy",
                      "unit": "fractional_total_return", "label": float(fit["targets"][i, j]),
                      "predictions": forecasts}
            output.write(storage.encode(record) + b"\n")


def _synthetic(cutoff):
    panel = t2_etf._fixture()
    meter = JobMeter()
    started = perf_counter()
    with threadpool_limits(limits=1):
        fit = model.evaluate(panel, cutoff=cutoff)
        pair, score = _score(panel, fit)
        end = 700
        altered = dict(panel)
        altered["adjusted_open"] = panel["adjusted_open"].copy()
        altered["adjusted_close"] = panel["adjusted_close"].copy()
        altered["adjusted_open"][end:] *= 1.18
        altered["adjusted_close"][end:] *= 0.91
        other = model.evaluate(altered, cutoff=cutoff, fit_final=False)
    for name, forecasts in fit["predictions"].items():
        np.testing.assert_allclose(forecasts[:end + 1], other["predictions"][name][:end + 1],
                                   rtol=0, atol=PARITY_ATOL, equal_nan=True)
    broken = {**panel, "sessions": (*panel["sessions"][:-1], cutoff)}
    try:
        model.evaluate(broken, cutoff=cutoff, fit_final=False)
    except ValueError:
        pass
    else:
        raise ValueError("Development guard admitted the first formal-test calendar date")
    if len(fit["selection"]["rounds"]) != 5 or not fit["models"] or score["folds"] < 2:
        raise ValueError("Synthetic acceptance did not exercise all rounds, folds, and refit")
    if not fit["parity"]["passed"] or fit["coverage"]["final_training_rows"] != fit["coverage"]["mature_eligible_rows"]:
        raise ValueError("Synthetic parity or full-coverage refit failed")
    return {"status": "synthetic_passed", "rows": int(pair.sum()), "folds": score["folds"],
            "parity": fit["parity"], "future_mutation_cut": panel["sessions"][end],
            "seconds": perf_counter() - started, "resources": meter.snapshot()}


def _resources(project, meter, benchmark):
    current = meter.snapshot()
    peak = benchmark["resources"]["process_peak_working_set_bytes"]
    if (current["job_peak_commit_bytes"] > MAX_COMMIT
            or current["system_available_physical_bytes"] < max(2 * peak, MIN_FREE_DISK)):
        raise ValueError("T2 day/night resource budget requires more available RAM")
    if min(shutil.disk_usage(project.path(role, "development")).free
           for role in ("training", "results", "analysis")) < MIN_FREE_DISK:
        raise ValueError("T2 day/night development disk headroom is insufficient")
    return current


def train(project, snapshot, reference):
    state, _ = t2_rank1._binding(project, snapshot, reference)
    spec = {"protocol": PROTOCOL, "round_candidates": model.ROUNDS, "cutoff": state["cutoff"],
            "input": state["delivery_id"], "reference": reference,
            "implementation": pipeline._implementation("t2_daynight", "t2_daynight_model", "t2_rank1",
                                                        "t2_etf_data", "t2_etf_models", "resources"),
            "packages": {name: version(name) for name in ("numpy", "pyarrow", "scikit-learn")}}
    key = storage.digest(spec)
    paths = {role: project.path(role, "development", "t2", VARIANT, key)
             for role in ("training", "results", "analysis")}
    scope = project.scope("training", "development")
    for suffix in ("", "-journal", "-wal", "-shm"):
        safe_child(scope, "research_trials.sqlite3" + suffix)
    meter = JobMeter()
    with study.track(scope, "fit", spec) as attempt, threadpool_limits(limits=1):
        new_model = new_oof = False
        if paths["results"].is_dir():
            t2_rank1._verify(paths["results"], key, RESULT_FILES)
            t2_rank1._verify(paths["training"], key, MODEL_FILES)
            summary = storage.read(safe_child(paths["results"], "summary.json"))
            benchmark = summary["benchmark"]
        else:
            benchmark = _synthetic(state["cutoff"])
            _resources(project, meter, benchmark)
            panel = t2_etf_data.load(project, state, returns_only=True)
            fit = model.evaluate(panel, cutoff=state["cutoff"])
            matched, metrics = _score(panel, fit)
            if not fit["parity"]["passed"]:
                raise ValueError("No successful same-input Ridge parity check")
            if fit["coverage"]["final_training_rows"] != fit["coverage"]["mature_eligible_rows"]:
                raise ValueError("Final training could not use every mature eligible row")

            def write_model(folder):
                path = folder / "model.joblib"
                joblib.dump(fit["models"], path, compress=3)
                reloaded = joblib.load(path)
                reloaded_digest = storage.digest(reloaded)
                if reloaded_digest != storage.digest(fit["models"]):
                    raise ValueError("Saved T2 day/night model does not round-trip")
                predictions = model.predict_final(panel, reloaded, cutoff=state["cutoff"])
                if any(not np.isfinite(values[-1]).any() for values in predictions.values()):
                    raise ValueError("Saved T2 day/night model could not score the final eligible decision")
                storage.write(folder / "fit.json", {"run": key, "cutoff": state["cutoff"],
                                                    "selection": fit["selection"], "coverage": fit["coverage"],
                                                    "model_payload": reloaded_digest,
                                                    "reload_forecast_verified": True})

            new_model = t2_rank1._publish(paths["training"], key, MODEL_FILES, write_model)
            fit_manifest = storage.read(safe_child(paths["training"], "manifest.json"))
            summary = {"run": key, "spec": spec, "metrics": metrics, "parity": fit["parity"],
                       "final_selection": fit["selection"], "coverage": fit["coverage"],
                       "fold_trace": fit["trace"], "input_audit": panel["audit"],
                       "fit_manifest": fit_manifest, "benchmark": benchmark}

            def write_result(folder):
                _write_oof(folder / "oof.jsonl.gz", panel, fit, matched, state["cutoff"])
                storage.write(folder / "summary.json", summary)

            new_oof = t2_rank1._publish(paths["results"], key, RESULT_FILES, write_result)
        report = {**{k: summary[k] for k in ("coverage", "metrics", "parity", "final_selection")},
                  "run": key, "protocol": PROTOCOL, "cutoff": state["cutoff"],
                  "input": state["delivery_id"], "reference": reference,
                  "result": str(paths["results"] / "summary.json"),
                  "model": str(paths["training"] / "fit.json")}
        t2_rank1._publish(paths["analysis"], key, REPORT_FILES,
                          lambda folder: storage.write(folder / "report.json", report))
        attempt.result = {"run": key, "report": str(paths["analysis"] / "report.json"),
                          "model": str(paths["training"] / "model.joblib")}
        usage = _resources(project, meter, benchmark)
    return {**attempt.result, "status": "development_complete", "new_model": new_model,
            "new_oof": new_oof, "attempt": attempt.attempt, "resources": usage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "acceptance", "train"))
    parser.add_argument("--snapshot")
    parser.add_argument("--reference-run")
    args = parser.parse_args()
    if args.action == "acceptance":
        result = _synthetic(pipeline.CUTOFF)
    elif args.action == "status":
        state, _ = t2_rank1._binding(pipeline.LAYOUT, args.snapshot, args.reference_run)
        result = {k: state[k] for k in ("status", "cutoff", "delivery_id", "adjusted_bounds")}
    else:
        result = train(pipeline.LAYOUT, args.snapshot, args.reference_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
