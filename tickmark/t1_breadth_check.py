"""Expanding-fold check of whether shared 13F breadth adds information to T1 analogs."""
import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import json
import re
import sqlite3

import numpy as np
from threadpoolctl import threadpool_limits

from . import pipeline, storage, study, t1_market, t1_market_data
from .layout import safe_child
from .resources import JobMeter

VARIANT = "market_breadth_same_training_v1"
DESIGN = {
    "target": "T1",
    "variant": VARIANT,
    "methods": ["index_only", "index_and_shared_13f_breadth"],
    "difference": "one contemporaneously available breadth dimension",
    "training": "same eligible matured decision rows, including breadth coverage, for both models",
    "evaluation": "same decision dates with contemporaneous breadth and matured label, including fallback",
    "fold_dates": t1_market.FOLD,
    "minimum_training_rows": t1_market.MIN_TRAIN,
    "model": t1_market.DESIGN["analog"],
    "label": t1_market.DESIGN["label"],
    "paired_bootstrap": t1_market.DESIGN["validation"],
}


def _paired_fits(observed, target, first):
    index_only = observed[:, :3].copy()
    index_only[~np.isfinite(observed).all(axis=1), 0] = np.nan
    left, common = t1_market._analog_fit(index_only, target, first)
    right, _ = t1_market._analog_fit(observed, target, first)
    if (left is None) != (right is None) or (left is not None and
            (not np.array_equal(left[0], right[0]) or not np.array_equal(left[-1], right[-1]))):
        raise ValueError("T1 breadth comparison training rows or labels diverged")
    return left, right, common["train_rows"]


def evaluate(loaded, cutoff):
    days = loaded["days"]
    clocks = loaded["decision_at"]
    end = datetime.combine(date.fromisoformat(cutoff), datetime.min.time(), timezone.utc)
    if (cutoff > "2026-01-01" or not days or len(days) != len(clocks)
            or any(a >= b for a, b in zip(days, days[1:])) or any(
                datetime.fromisoformat(t).astimezone(timezone.utc) >= end for t in clocks)
            or days[-1] >= cutoff):
        raise ValueError("T1 breadth evaluation requires a bounded chronological development grid")
    returns, features = t1_market._features(loaded)
    labels, _ = t1_market._outcomes(loaded, returns)
    result = {}
    for col, symbol in enumerate(t1_market.SYMBOLS):
        observed = features[:, col]
        target = labels[:, col]
        mean, probability = t1_market._baseline(target)
        eligible = np.isfinite(observed).all(axis=1) & np.isfinite(target)
        samples = []
        use = [0, 0]
        fallbacks = [0, 0]
        folds = []
        for first in range(t1_market.MIN_TRAIN, len(days), t1_market.FOLD):
            left, right, train_count = _paired_fits(observed, target, first)
            if left is None:
                continue
            last = min(len(days), first + t1_market.FOLD)
            ids = np.flatnonzero(eligible[first:last]) + first
            folds.append({"first_decision": days[first], "last_decision": days[last-1],
                          "maturity_through": days[left[0][-1]+6], "same_training_rows": train_count,
                          "paired_scored_dates": len(ids)})
            if not folds[-1]["maturity_through"] < days[first]:
                raise ValueError("T1 breadth labels reached the validation fold")
            for i in ids:
                a = t1_market._analog(left, observed[i, :3], days, mean[i], probability[i])
                b = t1_market._analog(right, observed[i], days, mean[i], probability[i])
                use[0] += int(a["mode"] == "analog")
                use[1] += int(b["mode"] == "analog")
                fallbacks[0] += int(a["mode"] != "analog")
                fallbacks[1] += int(b["mode"] != "analog")
                samples.append((i, t1_market._point(target[i], b["mean"], a["mean"],
                                                     b["down_frequency"], a["down_frequency"])))
        paired = t1_market._scores(samples)
        if samples:
            paired = {
                "rows": paired["rows"], "time_blocks": paired["time_blocks"],
                "index_only": {"mae": paired["historical_mean_mae"], "brier": paired["historical_frequency_brier"]},
                "index_plus_breadth": {"mae": paired["mae"], "brier": paired["brier"]},
                "gain_interval_95_for_added_breadth": paired.get("gain_interval_95"),
                "first_paired": days[samples[0][0]], "last_paired": days[samples[-1][0]],
                "active_analog_days": dict(zip(DESIGN["methods"], use, strict=True)),
                "fallback_days": dict(zip(DESIGN["methods"], fallbacks, strict=True)),
            }
        result[symbol] = {"paired": paired, "folds": folds}
    if not all(item["paired"]["rows"] for item in result.values()):
        raise ValueError("T1 breadth evaluation has no paired folds for each market")
    return result


def _reference(project, base):
    if not re.fullmatch("[a-f0-9]{64}", base):
        raise ValueError("Select the full completed T1 market run ID")
    source = project.path("analysis", "development", "t1", t1_market.VARIANT, base)
    manifest = storage.read(safe_child(source, "manifest.json"))
    report = safe_child(source, "report.json")
    if manifest["run"] != base or storage.file_hash(report) != manifest["report_sha256"]:
        raise ValueError("The base T1 market report has changed")
    original = storage.read(report)
    database = pipeline._study_scope("development") / "research_trials.sqlite3"
    with closing(sqlite3.connect(database.as_uri()+"?mode=ro", uri=True)) as db:
        row = db.execute("""SELECT d.spec FROM designs AS d JOIN attempts AS a ON a.design_id = d.id
            WHERE d.stage='fit' AND a.status='completed' AND json_extract(a.result,'$.run')=?
            AND json_extract(d.spec,'$.protocol.variant')=? ORDER BY a.id DESC LIMIT 1""",
                         (base,t1_market.VARIANT)).fetchone()
    if not row or original["run"] != base:
        raise ValueError("The supplied T1 market run is not recorded as a completed fit")
    return report, original, json.loads(row[0])


def run(project, config, meter, base):
    report, original, protocol = _reference(project, base)
    state = t1_market_data.preflight(project, config, original["inputs"]["breadth_snapshot"])
    if not state["ready"]:
        return state, 2
    if state["delivery_id"] != protocol["delivery_id"] or state["cutoff"] != protocol["cutoff"]:
        raise ValueError("Admitted input differs from the completed T1 market fit")
    current = t1_market._implementation()
    if any(current[k] != protocol["implementation"][k] for k in
           ("t1_market", "t1_market_data", "t2_etf", "t2_etf_data", "t1_history_panel")):
        raise ValueError("Shared feature or analog code differs from the frozen T1 market fit")
    spec = {"target": "T1", "variant": VARIANT, "protocol": DESIGN,
            "protocol_id": storage.digest(DESIGN), "fit_identity": {"run": base},
            "delivery_id": state["delivery_id"], "cutoff": state["cutoff"], "implementation": {
                **current, **pipeline._implementation("t1_breadth_check")}}
    key = storage.digest(spec)
    folder = project.path("analysis", "development", "t1", VARIANT, key)
    receipt_dir = project.path("training", "development", "t1", VARIANT, "attempts")

    def build(staging):
        with threadpool_limits(limits=1):
            loaded = t1_market_data.load(project, state)
            if loaded["audit"] != original["inputs"]:
                raise ValueError("T1 market input provenance changed after the base fit")
            markets = evaluate(loaded, state["cutoff"])
        output = {"run": key, "base_run": base, "base_report": str(report), "design": DESIGN,
                  "delivery_id": state["delivery_id"], "snapshot": state["breadth_snapshot"],
                  "cutoff": state["cutoff"], "fit_artifacts_published": 0,
                  "markets": markets, "evidence": "exploratory historical development"}
        result = safe_child(staging, "report.json")
        storage.write(result, output)
        storage.write(safe_child(staging, "manifest.json"),
                      {"run": key, "report_sha256": storage.file_hash(result)})

    with study.track(pipeline._study_scope("development"), "evaluation", spec) as attempt:
        created = storage.publish(folder, build)
        report = safe_child(folder, "report.json")
        manifest = storage.read(safe_child(folder, "manifest.json"))
        if manifest != {"run": key, "report_sha256": storage.file_hash(report)}:
            raise ValueError("T1 matched breadth comparison report failed verification")
        attempt.result = {"target": "T1", "variant": VARIANT, "run": key, "report": str(report),
                          "reused": not created, "base_run": base}
        receipt = safe_child(receipt_dir, f"{attempt.attempt}.json")
        outcome = {**attempt.result, "receipt": str(receipt), "study_id": attempt.key, "resources": meter.snapshot()}
        storage.atomic_write(receipt, outcome)
    return outcome, 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", required=True)
    args = parser.parse_args()
    result, code = run(pipeline.LAYOUT, pipeline.CONFIG, JobMeter(), args.base_run)
    print(storage.encode(result).decode())
    raise SystemExit(code)
