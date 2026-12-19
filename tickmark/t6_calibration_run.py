"""Forward development training for the T6 historical quantile calibration."""
from datetime import date, datetime, time, timedelta, timezone
import math
import re
import sys

from . import methods, pipeline, registry, storage, study, t6_calibration, t6_vintage, t6_vintage_delivery
from .layout import safe_child
from .resources import JobMeter
from .t6_calibration_scores import summarize


TAILS = (("downside", .10), ("upside", .90))
RULE = "day_equal_residual_quantile_additive_v1"


def _protocol():
    return {
        "target": "T6", "design": RULE, "label_version": t6_vintage.LABEL_VERSION,
        "baseline": registry.describe("T6")["rolling_baseline"],
        "calibration": t6_calibration.plan(), "first_train_dates": pipeline.CONFIG["first_train_dates"],
        "fold_dates": pipeline.CONFIG["fold_dates"], "workers": 1,
        "selection_evidence": "exploratory_development_2025_exposed",
        "evaluation": {
            "primary": "downside calibrated_vs_A on all scoreable decision dates, including warmup",
            "secondary": ["upper_tail_separately", "calibrated_active_vs_A", "fixed_R1_vs_A",
                          "existing_C_full_vs_A", "daily_spearman", "pressure_and_unknown"],
            "bootstrap_blocks": [10, 5, 20], "bootstrap_draws": 3000, "seed": 47,
        },
        "input": {"development_cutoff": pipeline.CUTOFF, "daily_only": True,
                  "known_label_volume": "per-tail, strictly mature before every fit",
                  "history_requested": ["2021", "2022", "2023", "2024", "2025"]},
        "code": pipeline._implementation("t6_calibration_run", "t6_calibration", "t6_calibration_scores",
                                         "t6_vintage_delivery", "t6_vintage", "t6_samples", "t6_roster",
                                         "t6_study_scores", "t6_fit", "labels", "data"),
    }


def _history(rows, cutoff):
    by_tail = {tail: [] for tail, _ in TAILS}
    limit = methods._utc(cutoff, cutoff=True)
    seen = set()
    for row in rows:
        if row["sample_id"] in seen:
            raise ValueError("Duplicate T6 calibration sample")
        seen.add(row["sample_id"])
        decision = methods._utc(row["decision_at"])
        if decision >= limit:
            raise ValueError("T6 calibration decision is outside development")
        for tail, q in TAILS:
            actual, baseline = row[tail], row["baselines"][tail]
            valid = lambda value: value is None or (math.isfinite(value) and
                                                     (-1 <= value <= 0 if q < .5 else value >= 0))
            if not valid(actual) or not valid(baseline):
                raise ValueError("Incompatible T6 tail values")
            if actual is None:
                continue
            maturity = row["label_available_by_output"][tail]
            if not decision < methods._utc(maturity) < limit:
                raise ValueError("T6 calibration label outside its maturity boundary")
            if baseline is not None:
                by_tail[tail].append((row["decision_at"], maturity, baseline, actual))
    return by_tail


def _tree_prior(root, run_id, state, panel):
    if not run_id:
        return {}
    base = safe_child(root, "t6", "optimization", run_id)
    old = storage.read(safe_child(base, "completed", "receipt.json"))
    if (old["status"] != "development_five_round_fit_complete" or old["scope"] != "development"
            or old["registered_fit"] != run_id or old["cutoff"] != state["cutoff"]
            or old["delivery_id"] != state.get("comparison_delivery_id", state["delivery_id"])):
        raise ValueError("Existing T6 tree predictions do not share this admitted source identity")
    tree = {}
    for i, receipt in enumerate(old["folds"]):
        path = safe_child(base, f"fold-{i:03d}", "predictions.jsonl")
        if str(path) != receipt["predictions"] or storage.file_hash(path) != receipt["prediction_sha256"]:
            raise ValueError("T6 tree prediction reference failed integrity verification")
        for row in storage.read_lines(path):
            sample = row["sample_id"]
            source = panel[sample]
            if sample in tree or row["decision_at"] != source["decision_at"]:
                raise ValueError("T6 tree sample mismatch")
            if any(row["tails"][tail]["y"] != source[tail]
                   or row["tails"][tail]["native"]["A"] != source["baselines"][tail] for tail, _ in TAILS):
                raise ValueError("T6 tree reference baseline or target mismatch")
            tree[sample] = {tail: row["tails"][tail]["native"]["C_full"] for tail, _ in TAILS}
    return tree


def _fit(history, anchor, previous_anchors):
    tails = {}
    for tail, q in TAILS:
        selected = t6_calibration.select(history[tail], anchor, q, anchors=previous_anchors)
        fixed = t6_calibration.fit(history[tail], anchor, q, "R1")
        fitted = fixed if selected["policy"] == "R1" else t6_calibration.fit(history[tail], anchor, q,
                                                                           selected["policy"])
        tails[tail] = {"selection": selected, "fixed": fixed, "model": fitted}
    return tails


def _forecast(row, forecasts):
    output = {}
    for tail, q in TAILS:
        rule, baseline = forecasts[tail], row["baselines"][tail]
        output[tail] = {
            "fixed": t6_calibration.predict(baseline, rule["fixed"]["offset"], q),
            "calibrated": t6_calibration.predict(baseline, rule["model"]["offset"], q),
            "active": bool(baseline is not None and rule["model"]["active"]),
            "fixed_active": bool(baseline is not None and rule["fixed"]["active"]),
            "reason": ("A_unavailable" if baseline is None else "A_warmup" if not rule["model"]["active"] else None),
        }
    return {
        **{key: row[key] for key in ("sample_id", "asset", "decision_at", "available_at", "end_at")},
        "target": "T6", "unit": "return", "method_version": RULE, "tails": output,
    }


def _fold(fit_path, result_dir, rows, history, anchor, previous, meter):
    fit_path_existed = fit_path.is_file()
    if fit_path_existed:
        fit = storage.read(fit_path)
        if fit["anchor"] != anchor:
            raise ValueError("T6 stored calibration anchor differs")
    else:
        before = meter.snapshot()
        tails = _fit(history, anchor, previous)
        after = meter.snapshot()
        fit = {"anchor": anchor, "tails": tails, "resources_before": before, "resources_after": after,
               "seconds": round(after["elapsed_s"] - before["elapsed_s"], 6)}
        storage.atomic_write(fit_path, fit)

    def publish(temp):
        predictions = temp / "predictions.jsonl"
        storage.write_lines(predictions, (_forecast(row, fit["tails"]) for row in rows))
        storage.write(temp / "receipt.json", {
            "anchor": anchor, "rows": len(rows), "sha256": storage.file_hash(predictions),
            "fit": str(fit_path), "fit_sha256": storage.file_hash(fit_path),
        })

    created = storage.publish(result_dir, publish)
    path = safe_child(result_dir, "predictions.jsonl")
    receipt = storage.read(safe_child(result_dir, "receipt.json"))
    if (receipt["rows"] != len(rows) or receipt["anchor"] != anchor or receipt["sha256"] != storage.file_hash(path)
            or receipt["fit_sha256"] != storage.file_hash(fit_path)):
        raise ValueError("T6 calibration fold receipt failed integrity verification")
    return fit, path, int(not fit_path_existed), storage.tree_bytes(result_dir) if created else 0


def _evaluation_rows(paths, panel, tree):
    for path in paths:
        for prediction in storage.read_lines(path):
            row = panel[prediction["sample_id"]]
            tails = {}
            for tail, _ in TAILS:
                tails[tail] = {
                    **prediction["tails"][tail], "actual": row[tail], "A": row["baselines"][tail],
                    "C_full": tree.get(row["sample_id"], {}).get(tail),
                }
            yield {**prediction, "stress_at_decision": row["stress_at_decision"], "tails": tails}


def _periods(state):
    periods = {str(year): (f"{year}-01-01", f"{year}-12-31") for year in range(2021, 2026)}
    return {
        **periods, "2021-2024": ("2021-01-01", "2024-12-31"),
        "2025_previous_window": (state["first_decision"], state["last_decision"]),
    }


def _admission(state, scope):
    return {
        "scope": scope,
        "delivery_id": state["delivery_id"], "cutoff": state["cutoff"],
        "daily_training_first_decision": state.get("daily_training_first_decision", state["first_decision"]),
        "last_decision": state["last_decision"],
        "years": {
            **{str(year): {"status": "no_admitted_T6_daily_price_vintages"} for year in range(2021, 2025)},
            "2025": {"status": "admitted_daily_vintage" if scope == "development" else "synthetic"},
        },
        "earlier_year_evidence": {
            "calendar_and_roster": "partitioned calendar and native 13F roster metadata exist; first full disclosure must be checked for each quarter",
            "individual_five_session_labels": "no approved T6 security OHLC history with row-level release and as-traded basis",
        },
    }


def _run(rows, state, tree_reference, scope, protocol, trial, meter):
    project = pipeline.LAYOUT
    training = project.path("training", scope, "t6", "calibration", trial.key)
    result = project.path("results", scope, "t6", "calibration", trial.key)
    rows = sorted(rows, key=lambda r: (r["decision_at"], r["sample_id"]))
    if not rows:
        raise ValueError("T6 calibration delivery produced no rows")
    history = _history(rows, state["cutoff"])
    panel = {row["sample_id"]: row for row in rows}
    by_date = {}
    for row in rows:
        by_date.setdefault(row["decision_at"][:10], []).append(row)
    days = list(by_date)
    minimum, width = protocol["first_train_dates"], protocol["fold_dates"]
    starts = [0, *range(minimum, len(days), width)]
    previous, paths, folds = [], [], []
    fit_units = result_bytes = 0
    representative = None
    for i, (start, end) in enumerate(zip(starts, [*starts[1:], len(days)])):
        block = [row for day in days[start:end] for row in by_date[day]]
        anchor = block[0]["decision_at"]
        folder = f"fold-{i:03d}"
        fit_path = safe_child(training, folder, "fit.json")
        fit, path, fitted, written = _fold(fit_path, safe_child(result, folder), block, history, anchor, previous, meter)
        fit_units += fitted
        result_bytes += written
        paths.append(path)
        previous.append(anchor)
        active = any(entry["model"]["active"] for entry in fit["tails"].values())
        if active and representative is None:
            representative = {"fold": folder, "seconds": fit["seconds"], "before": fit["resources_before"],
                              "after": fit["resources_after"], "new_fold_result_bytes": storage.tree_bytes(path.parent)}
        folds.append({"anchor": anchor, "rows": len(block), "dates": end - start,
                      "fit": str(fit_path), "predictions": str(path)})
        print(f"T6 calibration {folder}: {len(block)} rows; active={active}", file=sys.stderr, flush=True)

    output = safe_child(result, "evaluation")

    def report(temp):
        tree = _tree_prior(project.scope("results", scope), tree_reference, state, panel)
        scores, coverage = summarize(_evaluation_rows(paths, panel, tree), comparison_periods=_periods(state))
        storage.write(temp / "paired-scores.json", scores)
        storage.write(temp / "coverage.json", coverage)
        storage.write(temp / "admission.json", {**_admission(state, scope), "coverage": "coverage.json"})

    if storage.publish(output, report):
        result_bytes += storage.tree_bytes(output)
    final_path = safe_child(training, "final.json")
    final_anchor = methods._utc(state["cutoff"], cutoff=True).isoformat()
    if final_path.is_file():
        final = storage.read(final_path)
        if final["anchor"] != final_anchor:
            raise ValueError("T6 cached final calibration anchor differs")
    else:
        final = {"anchor": final_anchor, "rule": RULE,
                 "tails": _fit(history, final_anchor, previous)}
        storage.atomic_write(final_path, final)
        fit_units += 1
    if any(len(entry["selection"]["rounds"]) != 5 for entry in final["tails"].values()):
        raise ValueError("T6 did not record all five calibration optimization rounds")
    details = {tail: {"fit_rows": entry["model"]["rows"], "fit_dates": entry["model"]["dates"],
                      "policy": entry["selection"]["policy"], "offset": entry["model"]["offset"],
                      "scored_rounds": entry["selection"]["scored_rounds"]}
               for tail, entry in final["tails"].items()}
    receipt = {
        "status": "T6_calibration_complete" if scope == "development" else "synthetic_acceptance_passed",
        "scope": scope, "delivery_id": state["delivery_id"], "cutoff": state["cutoff"],
        "registered_fit": trial.key, "classification": trial.classification, "method_version": RULE,
        "tree_reference": tree_reference, "candidate_rows": len(rows), "decision_dates": len(days),
        "final_fit": str(final_path), "tails": details, "folds": folds, "representative": representative,
        "scores": str(safe_child(output, "paired-scores.json")), "coverage": str(safe_child(output, "coverage.json")),
        "admission": str(safe_child(output, "admission.json")), "independent_test_evidence": False,
    }
    completed = safe_child(result, "completed")
    if storage.publish(completed, lambda temp: storage.write(temp / "receipt.json", receipt)):
        result_bytes += storage.tree_bytes(completed)
    receipt_path = str(safe_child(completed, "receipt.json"))
    if storage.read(receipt_path) != receipt:
        raise ValueError("T6 calibration published receipt differs")
    trial.result = {"receipt": receipt_path, "new_fit_units": fit_units,
                    "new_result_bytes": result_bytes, "resources": meter.snapshot()}
    return {**receipt, **trial.result}


def _synthetic():
    rows = []
    first = date(2025, 5, 1)
    for i in range(166):
        day = first + timedelta(days=i)
        if day.weekday() >= 5:
            continue
        clock = datetime.combine(day, time(20, 5), timezone.utc)
        available, end = clock + timedelta(days=1), clock + timedelta(days=7)
        for n in range(1 + i % 3):
            asset = f"synthetic-{n}"
            low, high = -.03 - n * .01, .03 + n * .01
            rows.append({
                "sample_id": f"{asset}|{day}", "asset": asset, "decision_at": clock.isoformat(),
                "available_at": available.isoformat(), "end_at": end.isoformat(),
                "baselines": {"downside": low, "upside": high},
                "downside": low - .005 - (i % 7) / 2000, "upside": high + .005 + (i % 7) / 2000,
                "label_available_by_output": {tail: end.isoformat() for tail, _ in TAILS},
                "stress_at_decision": i % 7 in (1, 2),
            })
    return rows


def command(action, *, tree_reference=None):
    if tree_reference is not None and not re.fullmatch(r"[0-9a-f]{64}", tree_reference):
        raise ValueError("T6 tree reference must be a registered development study identity")
    project = pipeline.LAYOUT
    synthetic = action == "acceptance"
    scope = "engineering" if synthetic else "development"
    if synthetic:
        state = {"ready": True, "cutoff": pipeline.CUTOFF, "kind": "synthetic", "delivery_id": "t6-calibration-synthetic-v1",
                 "first_decision": "2025-05-01", "last_decision": "2025-10-13"}
    else:
        state = t6_vintage_delivery.preflight(project.data, cutoff=pipeline.CUTOFF, expanded=True,
                                             earlier_roster=True)
    if action == "status" or not state["ready"]:
        return {**state, "calibration_admission": _admission(state, scope) if state["ready"] else None}, 0 if action == "status" else 2
    if not synthetic and (state["kind"] != "real" or state["cutoff"] > pipeline.CUTOFF):
        raise ValueError("T6 calibration requires admitted development daily input")
    if synthetic and tree_reference:
        raise ValueError("T6 engineering calibration accepts only synthetic input")
    protocol = _protocol()
    spec = {"protocol": protocol, "delivery_id": state["delivery_id"], "cutoff": state["cutoff"],
            "upstream_tree": tree_reference}
    project.path("training", scope, "research_trials.sqlite3")

    def run(rows=None):
        with study.track(project.scope("training", scope), "fit", spec) as trial:
            registration = project.path("training", scope, "t6", "calibration", trial.key, "registration.json")
            if not registration.is_file():
                storage.atomic_write(registration, spec)
            meter = JobMeter()
            if rows is None:
                rows = t6_vintage_delivery.prepare_t6(project.data, cutoff=state["cutoff"], expanded=True,
                                                      expected_delivery_id=state["delivery_id"], include_minutes=False,
                                                      earlier_roster=True)
                if any(row["delivery_id"] != state["delivery_id"] for row in rows):
                    raise ValueError("T6 reconstructed an input identity outside the registration")
            return _run(rows, state, tree_reference, scope, protocol, trial, meter)

    if not synthetic:
        return run(), 0
    rows = _synthetic()
    first, repeat = run(rows), run(rows)
    if (min(entry["scored_rounds"] for entry in first["tails"].values()) != 5
            or repeat["new_fit_units"] or repeat["new_result_bytes"]):
        raise ValueError("T6 synthetic five-round fit or zero-increment rerun failed")
    future = {**rows[0], "label_available_by_output": {"downside": "2026-01-01T00:00:00+00:00",
                                                     "upside": rows[0]["label_available_by_output"]["upside"]}}
    try:
        _history([future], state["cutoff"])
    except ValueError:
        pass
    else:
        raise ValueError("T6 calibration accepted a label at the protected cutoff")
    return {**first, "repeat_fit_units": repeat["new_fit_units"], "repeat_result_bytes": repeat["new_result_bytes"]}, 0
