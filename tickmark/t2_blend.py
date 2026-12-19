"""Fit one development-only T2 ETF blend from two frozen OOF deliveries."""

import argparse
from datetime import date, datetime, timedelta
import gzip
from importlib.metadata import version
import json
import math
import re
from time import perf_counter

from . import pipeline, storage, study, t2_daynight, t2_rank1
from . import t2_blend_calculation as calculation
from .layout import safe_child
from .resources import JobMeter


VARIANT = "etf_daynight_blend"
UNIVERSE = {"XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"}
ATOL = 1e-10
RECEIPTS = {"training": ("model.json", "fit.json"), "results": ("weights_oof.jsonl.gz", "summary.json"),
            "analysis": ("report.json",)}
PROTOCOL = {
    "target": "T2", "variant": VARIANT, "scope": "development",
    "evidence": "previously examined development history; adjusted-return OOF proxy",
    "prediction": "published own_spy plus w times (frozen split minus published own_spy); one scalar in [0,1]",
    "target_label": "next regular open to fifth regular close, fractional adjusted total return",
    "comparison": ["published own_spy", "frozen split", "equal blend", "historically learned scalar blend"],
    "metric": "arithmetic mean by trading date of mean paired absolute error on common ETF rows, in bp",
    "outer": {"initial_common_dates": 378, "fold_dates": 63, "fit_labels": "label end strictly before fold start"},
    "inner": {"initial_common_dates": 126, "fold_dates": 63, "candidate_evaluation": "same mature inner OOF rows"},
    "rounds": calculation.ROUNDS,
    "bootstrap": {"level": 0.95, "blocks": t2_rank1.BLOCKS, "primary": 20, "draws": t2_rank1.N_BOOT,
                  "seed": t2_rank1.PROTOCOL["inference"]["seed"], "unit": "whole date; circular moving blocks"},
    "retention": "learned requires positive lower 95% endpoints vs own_spy and equal; otherwise equal requires "
                 "positive lower endpoint vs own_spy; otherwise own_spy",
    "final_fit": "select via the registered nested forward procedure and fit its learned proposal using all "
                 "mature eligible common rows; do not use fitted predictions as validation",
    "base_models_refitted": 0,
}


def _identity(value):
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Supply the full frozen development run identity")
    return value


def _binding(project, split, legacy, max_cutoff):
    runs = {"split": ("etf_daynight_ridge", _identity(split)),
            "baseline": ("industry_observation", _identity(legacy))}
    reports = {}
    folders = {}
    sources = {}
    for leg, (variant, run) in runs.items():
        report = project.path("analysis", "development", "t2", variant, run, "report.json")
        reports[leg] = storage.read(report)
        if reports[leg]["run"] != run:
            raise ValueError("Frozen T2 report identity mismatch")
        folders[leg] = project.path("results", "development", "t2", variant, run)
        manifest = storage.read(safe_child(folders[leg], "manifest.json"))
        frozen_fit = project.path("training", "development", "t2", variant, run, "model.joblib")
        model_manifest = storage.read(safe_child(frozen_fit.parent, "manifest.json"))
        names = ("oof.jsonl.gz",) if leg == "split" else ("signals.jsonl.gz", "evaluation.jsonl.gz")
        if manifest["run"] != run or model_manifest["run"] != run:
            raise ValueError("Frozen T2 payload identity mismatch")
        sources[leg] = {"run": run, "report_hash": storage.file_hash(report),
                        "result_hashes": {name: manifest["files"][name] for name in names},
                        "final_model_hash": model_manifest["files"]["model.joblib"]}

    split_report, base_report = reports["split"], reports["baseline"]
    cutoff = min(split_report["cutoff"], base_report["cutoff"])
    if (split_report["cutoff"] != base_report["cutoff"] or cutoff > max_cutoff
            or split_report["reference"] != legacy or split_report["input"] != base_report["input_id"]
            or split_report["protocol"]["scope"] != "development"):
        raise ValueError("Frozen T2 predictions do not share the development data identity and cutoff")
    spec = {"protocol": PROTOCOL, "sources": sources, "delivery": split_report["input"], "cutoff": cutoff,
            "numpy": version("numpy"),
            "implementation": pipeline._implementation("t2_blend", "t2_blend_calculation", "t2_rank1")}
    return spec, folders


def _session(value, cutoff):
    if date.fromisoformat(value).isoformat() != value or value >= cutoff:
        raise ValueError("T2 OOF input must be inside its development admission cutoff")
    return value


def _records(folder, name, digest, cutoff):
    path = safe_child(folder, name)
    if storage.file_hash(path) != digest:
        raise ValueError(f"Frozen T2 payload hash mismatch: {path}")
    with gzip.open(path, "rb") as stream:
        for line in stream:
            row = json.loads(line)
            _session(row["session"], cutoff)
            yield row


def _decision(value):
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("T2 OOF decision time requires an explicit offset")
    return result


def _paired(spec, folders):
    cutoff = spec["cutoff"]

    def records(leg, name):
        return _records(folders[leg], name, spec["sources"][leg]["result_hashes"][name], cutoff)

    baselines = {}
    for row in records("baseline", "signals.jsonl.gz"):
        day = row["session"]
        if day in baselines:
            raise ValueError("Duplicate T2 baseline forecast date")
        values = {symbol: float(item["own_spy"]) for symbol, item in row["lead_forecast"].items()
                  if symbol in UNIVERSE}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("Invalid T2 baseline forecast")
        baselines[day] = (_decision(row["decision_at"]), values)

    observed = {}
    for row in records("baseline", "evaluation.jsonl.gz"):
        label = row["outcomes"]["lead_realized"]
        if not label:
            continue
        day, maturity = row["session"], _session(label["matures_on"], cutoff)
        if day in observed or maturity <= day:
            raise ValueError("Invalid T2 baseline label maturity or duplicate date")
        observed[day] = (maturity, label["returns"])

    source_days = sorted(baselines)
    positions = {day: i for i, day in enumerate(source_days)}
    base_keys = {(day, symbol) for day, (_, values) in observed.items()
                 for symbol in values if symbol in baselines[day][1]}
    seen = set()
    paired = []
    timings = {}
    split_only = 0
    embedded_count = 0
    max_base_difference = 0.0
    for row in records("split", "oof.jsonl.gz"):
        day, symbol = key = row["session"], row["symbol"]
        maturity = _session(row["label_end_session"], cutoff)
        entry = _session(row["entry_session"], cutoff)
        if symbol not in UNIVERSE or key in seen or not day < entry <= maturity:
            raise ValueError("Invalid, duplicate, or out-of-basket T2 OOF row")
        seen.add(key)
        if row["unit"] != "fractional_total_return" or row["observation_evidence"] != "historical_bar_proxy":
            raise ValueError("T2 OOF label units or evidence mismatch")
        if key not in base_keys:
            split_only += 1
            continue

        label, split = float(row["label"]), float(row["predictions"]["split"])
        decision, values = baselines[day]
        baseline = values[symbol]
        if (maturity != observed[day][0] or decision != _decision(row["decision_at"])
                or positions[entry] != positions[day] + 1 or positions[maturity] != positions[day] + 5
                or not all(math.isfinite(value) for value in (label, split, baseline))
                or not math.isclose(label, observed[day][1][symbol], rel_tol=0, abs_tol=ATOL)):
            raise ValueError("Frozen T2 sources disagree on the decision or label")
        embedded = row["predictions"].get("legacy")
        if embedded is not None:
            embedded_count += 1
            max_base_difference = max(max_base_difference, abs(float(embedded) - baseline))
        paired.append((day, symbol, maturity, label, baseline, split))
        timings[key] = (row["decision_at"], entry)

    paired.sort()
    if not paired:
        raise ValueError("No aligned T2 development observations")
    coverage = {
        "paired_rows": len(paired), "paired_dates": len({p[0] for p in paired}),
        "etfs": sorted({p[1] for p in paired}), "first_decision": paired[0][0], "last_decision": paired[-1][0],
        "last_label_maturity": max(p[2] for p in paired), "published_baseline_rows": len(base_keys),
        "frozen_split_rows": len(seen), "baseline_only": len(base_keys - seen), "split_only": split_only,
        "legacy_rows_compared": embedded_count, "legacy_vs_published_max_abs_difference": max_base_difference,
    }
    return paired, coverage, timings


def _acceptance():
    start = perf_counter()
    cutoff = "2026-01-01"
    first = date(2020, 1, 2)
    days = [(first + timedelta(days=i)).isoformat() for i in range(463)]
    rows = []
    for i, day in enumerate(days[:-5]):
        for j, symbol in enumerate(("XLB", "XLC", "XLE", "XLF")):
            if i % 13 == 0 and j == 3:
                continue
            base = (j - i % 7) * 0.002
            split = base + (-1) ** (i + j) * (0.008 + i % 5 * 0.001)
            rows.append((day, symbol, days[i + 5], base + 0.31 * (split - base), base, split))
    fit, _, forecasts = calculation.evaluate(rows, cutoff)
    if abs(fit["final_weight"] - 0.31) > ATOL or not forecasts:
        raise ValueError("Synthetic T2 blend failed exact known-weight recovery")
    changed = [(day, symbol, end, y + (0.1 if day >= days[441] else 0), base, split)
               for day, symbol, end, y, base, split in rows]
    other, _, forecasts_after = calculation.evaluate(changed, cutoff)
    if not 0 <= other["final_weight"] <= 1:
        raise ValueError("T2 blend fitted weight is outside the convex interval")
    earlier = [row for row in forecasts if rows[row[0]][0] < days[441]]
    if not earlier or earlier != [row for row in forecasts_after if rows[row[0]][0] < days[441]]:
        raise ValueError("Future labels affected earlier T2 blend weights")
    try:
        _session(cutoff, cutoff)
    except ValueError:
        pass
    else:
        raise ValueError("T2 development source cutoff was unenforced")
    return {"known_weight": fit["final_weight"], "rows": len(rows), "forecast_rows": len(forecasts),
            "future_prefix_parity": True, "cutoff_rejection": True, "seconds": perf_counter() - start}


def _write_forecasts(folder, key, rows, timings, forecasts):
    with (folder / "weights_oof.jsonl.gz").open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
            for idx, fold, weight, half, learned in forecasts:
                day, symbol, maturity, *_ = rows[idx]
                decision, entry = timings[day, symbol]
                record = {"run": key, "session": day, "symbol": symbol, "label_end_session": maturity,
                          "decision_at": decision, "entry_session": entry,
                          "unit": "fractional_total_return", "fold": fold, "learned_weight": weight,
                          "observation_evidence": "historical_bar_proxy",
                          "prediction_half": half, "prediction_learned": learned}
                stream.write(storage.encode(record) + b"\n")


def train(project, split, legacy):
    spec, folders = _binding(project, split, legacy, pipeline.CUTOFF)
    key = storage.digest(spec)
    paths = {role: project.path(role, "development", "t2", VARIANT, key) for role in RECEIPTS}
    scope = project.scope("training", "development")
    for suffix in ("", "-journal", "-wal", "-shm"):
        safe_child(scope, "research_trials.sqlite3" + suffix)
    meter = JobMeter()
    with study.track(scope, "fit", spec) as attempt:
        if all(folder.is_dir() for folder in paths.values()):
            for role, folder in paths.items():
                t2_rank1._verify(folder, key, RECEIPTS[role])
            created = dict.fromkeys(paths, False)
        else:
            benchmark = _acceptance()
            benchmark["resources"] = meter.snapshot()
            t2_daynight._resources(project, meter, benchmark)
            read_start = perf_counter()
            rows, coverage, timings = _paired(spec, folders)
            read_seconds = perf_counter() - read_start
            fit, metrics, forecasts = calculation.evaluate(rows, spec["cutoff"])
            selection = fit["selected_strategy"]
            weight = {"legacy": 0.0, "half": 0.5, "learned": fit["final_weight"]}[selection]
            model = {"run": key, "cutoff": spec["cutoff"], "weight": weight, "retained": selection,
                     "learned_proposal": fit["final_weight"], "sources": spec["sources"],
                     "base_models_refitted": 0}
            report = {"run": key, "scope": "development", "cutoff": spec["cutoff"], "retained": selection,
                      "coverage": coverage, "metrics": metrics, "weight": weight, "fit": fit["final_weight"],
                      "final_fit_receipt": str(paths["training"] / "fit.json"),
                      "fold_receipt": str(paths["results"] / "summary.json")}
            t2_daynight._resources(project, meter, benchmark)

            def save_training(folder):
                storage.write(folder / "model.json", model)
                if storage.read(folder / "model.json") != model:
                    raise ValueError("T2 blend JSON weight did not round-trip")
                storage.write(folder / "fit.json", {"run": key, "spec": spec, "fit": fit, "coverage": coverage,
                                                    "benchmark": benchmark, "input_seconds": read_seconds})

            def save_results(folder):
                _write_forecasts(folder, key, rows, timings, forecasts)
                storage.write(folder / "summary.json", {"run": key, "metrics": metrics, "coverage": coverage,
                                                       "sources": spec["sources"]})

            builders = {"training": save_training, "results": save_results,
                        "analysis": lambda folder: storage.write(folder / "report.json", report)}
            created = {role: t2_rank1._publish(folder, key, RECEIPTS[role], builders[role])
                       for role, folder in paths.items()}

        attempt.result = {"run": key, "report": str(paths["analysis"] / "report.json"),
                          "model": str(paths["training"] / "model.json")}
    return {**attempt.result, "status": "development_complete", "attempt": attempt.attempt,
            "classification": attempt.classification, "created": created, "resources": meter.snapshot()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acceptance", "train"))
    parser.add_argument("--split-run")
    parser.add_argument("--baseline-run")
    args = parser.parse_args()
    if args.action == "acceptance":
        result = _acceptance()
    else:
        if not args.split_run or not args.baseline_run:
            parser.error("train requires --split-run and --baseline-run")
        result = train(pipeline.LAYOUT, args.split_run, args.baseline_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
