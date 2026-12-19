"""Train and evaluate T4 strategies that can wait until the daily deadline."""
from argparse import ArgumentParser
from collections import defaultdict, deque
from datetime import date
from importlib.metadata import version
from pathlib import Path
import json
import shutil

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import methods, pipeline, storage, study, t4_data
from .layout import safe_child
from .resources import JobMeter

PILOT = ("2025-07-01", "2025-10-31")
ROUND1_DAYS = 30
TEACHER_DAYS = 20
FOLD_DAYS = 20
FIT_STEP = 15
QUANTITY_MULTIPLE = 100
GBDT = dict(loss="squared_error", max_depth=2, max_iter=48, learning_rate=0.05,
            max_leaf_nodes=4, early_stopping=False, random_state=47)


def teacher_paths(trigger, schedule, available=None):
    """For each minute, wait at least one minute before applying the frozen teacher."""
    if trigger is None:
        return schedule[np.minimum(np.arange(len(schedule)) + 1, len(schedule) - 1)]
    n = len(trigger)
    result = np.empty(n, dtype=np.int32)
    start = n - 1
    for i in range(n - 1, -1, -1):
        result[i] = start
        if available is not None and not available[i]:
            start = schedule[i]
        elif trigger[i]:
            start = i
    return result


def choose(scores, schedule):
    """Choose one start; if a prediction is unavailable use the static schedule."""
    for i, score in enumerate(scores[:-1]):
        if not np.isfinite(score):
            return int(schedule[i])
        if score >= 0:
            return i
    return len(scores) - 1


def _predict(models, plans, feature, *, eligible=None):
    scores = {}
    for side, plan_model in models.items():
        selected = [(i, getattr(plan, feature)) for i, plan in enumerate(plans)
                    if plan.side == side and (eligible is None or i in eligible)]
        if not selected:
            continue
        data = np.concatenate([part for _, part in selected])
        valid = np.isfinite(data).all(axis=1)
        values = np.full(len(data), np.nan)
        if valid.any():
            current = data[valid]
            left, right = plan_model
            values[valid] = 0.5 * (left.predict(current) + right.predict(current))
        offset = 0
        for i, part in selected:
            end = offset + len(part)
            scores[i] = values[offset:end]
            offset = end
    return scores


def _samples(day, plans, teachers=None, *, step=1, training_only_counts=None):
    offset = date.fromisoformat(day).toordinal() % step
    rows = defaultdict(lambda: ([], [], []))
    for i, plan in enumerate(plans):
        if plan.maturity is None or plan.maturity.date().isoformat() != day:
            continue
        values = plan.realtime
        candidates = np.arange(offset, len(values) - 1, step)
        candidates = candidates[np.isfinite(values[candidates]).all(axis=1)]
        if not len(candidates):
            continue
        schedule = plan.schedule
        wait1 = teacher_paths(None, schedule)[candidates]
        wait2 = None
        if teachers is not None:
            scores = teachers[i]
            wait2 = teacher_paths(scores >= 0, schedule, np.isfinite(scores))[candidates]
        indices = np.unique(np.concatenate((candidates, wait1) if wait2 is None else
                                           (candidates, wait1, wait2)))
        net = np.full(len(values), np.nan)
        net[indices] = plan.outcomes(indices)[:, 0]
        y1 = net[candidates] - net[wait1]
        y2 = np.full(len(candidates), np.nan) if wait2 is None else net[candidates] - net[wait2]
        keep = np.isfinite(y1) | np.isfinite(y2)
        if keep.any():
            features, round1, round2 = rows[plan.side]
            features.append(values[candidates[keep]].astype(np.float32))
            round1.append(y1[keep])
            round2.append(y2[keep])
            if training_only_counts is not None and not plan.trade_eligible:
                training_only_counts[plan.side][0] += int(np.isfinite(y1).sum())
                training_only_counts[plan.side][1] += int(np.isfinite(y2).sum())
    return {side: tuple(np.concatenate(parts) for parts in columns)
            for side, columns in rows.items()}


def _fit_rows(rows, round_number):
    fit = {}
    for side, columns in rows.items():
        x, y = columns[0], columns[round_number]
        valid = np.isfinite(y)
        if valid.any():
            fit[side] = x[valid], y[valid]
    return fit


def _estimators(data, target, split):
    from sklearn.ensemble import HistGradientBoostingRegressor

    policies = {}
    for name, x in (("historical", data[:, :split]), ("realtime", data)):
        ridge = methods._model("ridge").fit(x, target)
        gbdt = HistGradientBoostingRegressor(**GBDT).fit(x, target)
        policies[name] = ridge, gbdt
    return policies


def _resource_guard(protocol, meter):
    resources = meter.snapshot()
    if (resources.get("process_peak_working_set_bytes", 0) > protocol["max_job_commit_bytes"]
            or resources.get("job_peak_commit_bytes", 0) > protocol["max_job_commit_bytes"]
            or resources.get("system_available_physical_bytes", 2**63)
            < protocol["min_free_physical_bytes"]):
        raise MemoryError("T4 training exceeded the registered resource guard")
    return resources


def _fit_fold(root, key, history, next_day, split, meter, enabled):
    expected = {"train_sessions": [day for day, _ in history], "predict_from": next_day}
    chunks = {side: [rows[side] for _, rows in history if side in rows] for side in ("buy", "sell")}
    if not all(chunks.values()):
        if enabled:
            print(json.dumps({"event": "fold_unavailable", "fold": key,
                              "fit_rows": {side: sum(len(y) for _, y in parts)
                                           for side, parts in chunks.items()}}), flush=True)
        return None, False
    folder = safe_child(root, key)

    def build(stage):
        fitted = {"historical": {}, "realtime": {}}
        counts = {}
        for side, parts in chunks.items():
            data = np.concatenate([x for x, _ in parts])
            target = np.concatenate([y for _, y in parts])
            counts[side] = len(target)
            for name, pair in _estimators(data, target, split).items():
                fitted[name][side] = pair
        joblib.dump(fitted, stage / "models.joblib", compress=3)
        storage.write(stage / "manifest.json", {**expected, "fit_rows": counts,
                      "sha256": storage.file_hash(stage / "models.joblib")})

    created = storage.publish(folder, build)
    meta = storage.read(folder / "manifest.json")
    if (any(meta[name] != value for name, value in expected.items())
            or storage.file_hash(folder / "models.joblib") != meta["sha256"]):
        raise ValueError(f"T4 {key} cache fails identity or checksum")
    if enabled:
        print(json.dumps({"event": "fit_complete" if created else "fit_reused", "fold": key,
                          "fit_rows": meta["fit_rows"], "resources": meter.snapshot()}, ensure_ascii=False),
              flush=True)
    return joblib.load(folder / "models.joblib"), created


def _read_projection(path, expected):
    state = storage.read(path / "manifest.json")
    if (any(state[name] != value for name, value in expected.items())
            or state["sha256"] != storage.file_hash(path / "rows.npz")):
        raise ValueError(f"T4 training projection verification failed: {path.name}")
    return state


def _daily_projection(root, day, plans, teacher, scores, step):
    folder = safe_child(root, "samples", day)
    expected = {"session": day, "teacher": teacher, "candidate_step": step}

    def build(stage):
        training_only = {side: [0, 0] for side in ("buy", "sell")}
        rows = _samples(day, plans, scores, step=step, training_only_counts=training_only)
        fields = {}
        counts = {side: [0, 0] for side in ("buy", "sell")}
        for side, (x, y1, y2) in rows.items():
            fields.update({side + "_x": x, side + "_y1": y1, side + "_y2": y2})
            counts[side] = [int(np.isfinite(y1).sum()), int(np.isfinite(y2).sum())]
        np.savez(stage / "rows.npz", **fields)
        storage.write(stage / "manifest.json", {**expected, "rows": counts,
                      "training_only_rows": training_only,
                      "sha256": storage.file_hash(stage / "rows.npz")})

    storage.publish(folder, build)
    state = _read_projection(folder, expected)
    with np.load(folder / "rows.npz") as payload:
        rows = {side: tuple(payload[side + col] for col in ("_x", "_y1", "_y2"))
                for side in ("buy", "sell") if side + "_x" in payload}
    return rows, (folder, state)


def _final_round(root, entries, round_number, width, split, protocol, meter, verbose):
    import tempfile

    position = round_number - 1
    counts = {side: sum(state["rows"][side][position] for _, state in entries)
              for side in ("buy", "sell")}
    if not all(counts.values()):
        raise ValueError(f"T4 final round {round_number} has no eligible rows for a side")
    expected = {"round": round_number, "fit_rows": counts, "cutoff_exclusive": protocol["cutoff_exclusive"],
                "training_only_rows": {
                    side: sum(state["training_only_rows"][side][position] for _, state in entries)
                    for side in counts
                },
                "sample_identity": storage.digest([(path.name, state["sha256"], state["teacher"])
                                                   for path, state in entries if any(
                                                       value[position] for value in state["rows"].values())]),
                "side_fit_sessions": {
                    side: {"count": len(days), "first": days[0], "last": days[-1]}
                    for side in counts
                    for days in [[path.name for path, state in entries if state["rows"][side][position]]]
                }}
    folder = safe_child(root, f"final-r{round_number}")

    def build(stage):
        guard = _resource_guard(protocol, meter)
        bytes_on_disk = max(counts.values()) * (4 * width + 8)
        if shutil.disk_usage(stage).free < bytes_on_disk + 256 * 1024**2:
            raise OSError("Insufficient free disk for bounded T4 final fitting arrays")
        if guard.get("system_available_physical_bytes", 2**63) < max(512 * 1024**2, bytes_on_disk):
            raise MemoryError("Insufficient headroom for the registered T4 final fit")
        fitted = {"historical": {}, "realtime": {}}
        for side, count in counts.items():
            _resource_guard(protocol, meter)
            if verbose:
                print(json.dumps({"event": "final_side_start", "round": round_number, "side": side,
                                  "fit_rows": count}), flush=True)
            with tempfile.TemporaryDirectory(prefix=".arrays-", dir=stage) as scratch:
                xfile = Path(scratch) / "x.npy"
                yfile = Path(scratch) / "y.npy"
                data = np.lib.format.open_memmap(xfile, mode="w+", dtype=np.float32, shape=(count, width))
                target = np.lib.format.open_memmap(yfile, mode="w+", dtype=np.float64, shape=(count,))
                offset = 0
                for path, state in entries:
                    size = state["rows"][side][position]
                    if not size:
                        continue
                    if storage.file_hash(path / "rows.npz") != state["sha256"]:
                        raise ValueError(f"T4 fitting input changed: {path.name}")
                    with np.load(path / "rows.npz") as payload:
                        y = payload[f"{side}_y{round_number}"]
                        valid = np.isfinite(y)
                        if int(valid.sum()) != size:
                            raise ValueError(f"T4 fitting row count changed: {path.name}")
                        data[offset:offset + size] = payload[side + "_x"][valid]
                        target[offset:offset + size] = y[valid]
                    offset += size
                if offset != count:
                    raise ValueError("T4 final model did not receive all registered rows")
                for name, pair in _estimators(data, target, split).items():
                    fitted[name][side] = pair
                del data, target
            _resource_guard(protocol, meter)
        joblib.dump(fitted, stage / "models.joblib", compress=3)
        storage.write(stage / "manifest.json", {**expected, "sha256": storage.file_hash(stage / "models.joblib")})

    created = storage.publish(folder, build)
    checkpoint = storage.read(folder / "manifest.json")
    if (any(checkpoint[name] != value for name, value in expected.items())
            or checkpoint["sha256"] != storage.file_hash(folder / "models.joblib")):
        raise ValueError("T4 final model checksum or fitting scope mismatch")
    return {**checkpoint, "model": str(folder / "models.joblib")}, created


def _decisions(plans, first, second):
    forecasts = {}
    for tag, fitted in (("r1", first), ("r2", second)):
        for feature in ("historical", "realtime"):
            forecasts[f"{tag}_{feature}"] = _predict(fitted[feature], plans, feature)
    for i, plan in enumerate(plans):
        policy = {"immediate": 0, "wait_10m": min(10, len(plan.schedule) - 1),
                  "capacity_schedule": int(plan.schedule[0])}
        policy.update({k: choose(v[i], plan.schedule) for k, v in forecasts.items()})
        yield plan, policy


def _evaluate(plans, first, second, *, full=False):
    admitted = [plan for plan in plans if not full or plan.maturity is not None]
    for plan, chosen in _decisions(admitted, first, second):
        yield {
            "asset": plan.asset, "side": plan.side, "quantity": str(plan.quantity),
            "capacity_group": plan.capacity_group, "chosen_minute_offset": chosen,
            "outcome": {scenario: {name: plan.outcome(index, stress=scenario == "stress")
                                   for name, index in chosen.items()}
                        for scenario in ("base", "stress")},
        }
    if full:
        for plan in plans:
            if plan.maturity is None:
                yield {"asset": plan.asset, "side": plan.side, "quantity": str(plan.quantity),
                       "capacity_group": plan.capacity_group, "outcome": None,
                       "coverage_reason": "missing_admitted_reference_or_terminal"}


def _report_add(daily, day, rows):
    for row in rows:
        outcomes_by_scenario = row["outcome"] or {"base": {}, "stress": {}}
        for scenario, outcomes in outcomes_by_scenario.items():
            for challenger, baseline in (("r1_realtime", "r1_historical"),
                                         ("r2_realtime", "r2_historical"),
                                         ("r2_realtime", "r1_realtime"),
                                         ("r2_realtime", "immediate"),
                                         ("r2_realtime", "wait_10m"),
                                         ("r2_realtime", "capacity_schedule")):
                group = (scenario, row["side"], row["capacity_group"], challenger, baseline)
                stat = daily[group].setdefault(day, [0, 0, 0, 0, 0, 0])
                stat[0] += 1
                x, y = outcomes.get(challenger), outcomes.get(baseline)
                if x is not None and y is not None:
                    stat[1] += 1
                    stat[2] += x[0] - y[0]
                    stat[3] += x[1] - y[1]
                    stat[4] += (x[1] == 0) - (y[1] == 0)
                    stat[5] += x[2] - y[2]


def _summarize(daily):
    results = []
    for key, dates in sorted(daily.items()):
        scenario, side, capacity, challenger, baseline = key
        total = np.sum(list(dates.values()), axis=0)
        values = np.asarray([v[2:] for v in dates.values() if v[1]], dtype=float)
        measured = [v[1] for v in dates.values() if v[1]]
        averages = (values / np.asarray(measured)[:, None]).mean(axis=0).tolist() if measured else [None] * 4
        results.append(dict(scenario=scenario, side=side, capacity_group=capacity,
                            challenger=challenger, baseline=baseline, eligible_plans=int(total[0]),
                            paired_plans=int(total[1]), paired_sessions=len(measured),
                            net_advantage_bps=averages[0], fill_fraction_change=averages[1],
                            zero_fill_rate_change=averages[2], unfilled_opportunity_bps_change=averages[3]))
    return results


def _protocol(gate, *, synthetic, full, first, last, quantities, first_minute):
    from . import t4_intraday_data as inputs

    return dict(target="T4", version="intraday-policy-full-v1" if full else "intraday-policy-pilot-v1",
                source=gate.get("source"),
                delivery=gate["delivery_id"], evidence_mode=gate["evidence_mode"],
                cutoff_exclusive=gate["cutoff"], dates=[first, last], quantities=quantities,
                development_exposure="prior_legacy_t4_evaluation" if not synthetic else "engineering_only",
                independent_test=False, first_minute=first_minute, execution=gate["execution"],
                capacity_history_sessions=inputs.HISTORY_SESSIONS,
                capacity_wide_expected_fill=inputs.WIDE_FILL_THRESHOLD,
                delays_minutes=[inputs.NORMAL_DELAY, inputs.STRESS_DELAY],
                min_free_physical_bytes=512 * 1024**2, max_job_commit_bytes=(5 if full else 3) * 1024**3,
                features={"A": inputs.HISTORICAL_FEATURES,
                          "B": inputs.REALTIME_FEATURES},
                rows="paired A/B fit on common available features; only mature, evidenced outcomes",
                fit_step_minutes=1 if full else FIT_STEP,
                training_pool="all admitted point-in-time members" if full else "trade-eligible members",
                evaluation_pool="trade-eligible point-in-time members",
                replay_step_minutes=1,
                expansion_purpose="all admitted development sessions and candidate minutes" if full else None,
                label_calculation="bulk isolated-order projection; Account fallback for binding cash",
                final_models="all eligible rows per round and side after fold scoring" if full else None,
                target_label="net bps now minus wait on same original order and terminal",
                teacher_round_1="remaining historical capacity schedule after waiting at least one minute",
                teacher_round_2="shared R1 B fitted only on earlier sessions; requires an earlier R1 fold",
                rounds={"round_1_dates": ROUND1_DAYS, "teacher_dates": TEACHER_DAYS, "fold_dates": FOLD_DAYS},
                models={"ridge": methods.PARAMS["ridge"], "hist_gbdt": GBDT, "ridge_weight": 0.5},
                comparisons={"primary": "paired R2 B vs R2 A, by side and ex-ante capacity, date equal",
                             "also": ["R1 B vs R1 A", "R2 B vs R1 B", "immediate", "wait_10m",
                                      "historical capacity schedule"],
                             "min_useful_bps": 1, "max_fill_fraction_loss": 0.005},
                stress={"participation_scale": 0.5, "additional_slippage_bps": 5,
                        "additional_delay_minutes": 1},
                implementation=pipeline._implementation("t4_intraday", "t4_intraday_data", "t4_data",
                                                        "t4_samples", "minutes", "account", "methods"),
                versions={name: version(name) for name in ("numpy", "scikit-learn", "pyarrow", "joblib")})


def _run(root, gate, scope, *, first, last, first_minute, verbose, full=False):
    from . import t4_intraday_data as inputs

    if not gate["ready"] or gate["kind"] != ("synthetic" if scope == "engineering" else "real"):
        raise ValueError("T4 training requires a ready delivery in the selected domain")
    if not gate["first_decision"] <= first <= last <= gate["last_decision"] or last >= gate["cutoff"]:
        raise ValueError("T4 training lies outside the frozen development delivery")
    quantity = gate["execution"]["quantity"]
    quantities = (quantity, quantity * QUANTITY_MULTIPLE)
    meter = JobMeter()
    protocol = _protocol(gate, synthetic=scope == "engineering", full=full, first=first, last=last,
                         quantities=quantities, first_minute=first_minute)
    with study.track(pipeline._study_scope(scope), "fit", {"protocol": protocol}) as trial:
        models = pipeline.LAYOUT.path("training", scope, "t4", "intraday", trial.key)
        results = pipeline.LAYOUT.path("results", scope, "t4", "intraday", trial.key)
        analysis = pipeline.LAYOUT.path("analysis", scope, "t4", "intraday", trial.key)
        if verbose:
            print(json.dumps({"event": "registered", "trial": trial.key, "attempt": trial.attempt,
                              "dates": protocol["dates"], "delivery": gate["delivery_id"],
                              "fit_step_minutes": protocol["fit_step_minutes"]}), flush=True)
        r1 = r2 = None
        teacher = None
        prior = deque(maxlen=ROUND1_DAYS)
        teacher_rows = deque(maxlen=TEACHER_DAYS)
        daily = defaultdict(dict)
        projections = []
        new_fits = evaluated = 0
        no_earlier_teacher = 0
        split = len(inputs.HISTORICAL_FEATURES)
        checked_days = []
        data = inputs.iter_days(root, gate, first, last, quantities, first_minute=first_minute,
                                include_training_only=full)
        with threadpool_limits(limits=2):
            for n, (day, plans) in enumerate(data):
                if n % 5 == 0:
                    _resource_guard(protocol, meter)
                checked_days.append(day)
                if n >= ROUND1_DAYS and (n - ROUND1_DAYS) % FOLD_DAYS == 0:
                    key = "r1-" + day
                    trained, created = _fit_fold(models, key, prior, day, split, meter, verbose)
                    if trained is not None:
                        r1, teacher = trained, key
                    new_fits += 8 * created
                if n >= ROUND1_DAYS + TEACHER_DAYS and (n - ROUND1_DAYS - TEACHER_DAYS) % FOLD_DAYS == 0:
                    trained, created = _fit_fold(models, "r2-" + day, teacher_rows, day, split, meter, verbose)
                    if trained is not None:
                        r2 = trained
                    new_fits += 8 * created
                if r2 is not None:
                    scoreable = [plan for plan in plans if plan.trade_eligible]
                    folder = safe_child(results, day)

                    def save(stage):
                        storage.write_lines(stage / "paths.jsonl", _evaluate(scoreable, r1, r2, full=full))
                        storage.write(stage / "manifest.json", {"rows": len(scoreable),
                                      "sha256": storage.file_hash(stage / "paths.jsonl")})

                    storage.publish(folder, save)
                    path = folder / "paths.jsonl"
                    state = storage.read(folder / "manifest.json")
                    if state["rows"] != len(scoreable) or state["sha256"] != storage.file_hash(path):
                        raise ValueError(f"T4 plan ledger fails verification on {day}")
                    _report_add(daily, day, storage.read_lines(path))
                    evaluated += 1
                if r1 is None:
                    no_earlier_teacher += 1
                prediction = None
                if r1 is not None:
                    qualifies = {i for i, plan in enumerate(plans)
                                 if plan.maturity is not None and plan.maturity.date().isoformat() == day}
                    prediction = _predict(r1["realtime"], plans, "realtime", eligible=qualifies)
                step = protocol["fit_step_minutes"]
                if full:
                    rows, entry = _daily_projection(models, day, plans, teacher, prediction, step)
                    projections.append(entry)
                else:
                    rows = _samples(day, plans, prediction, step=step)
                teacher_rows.append((day, _fit_rows(rows, 2)))
                prior.append((day, _fit_rows(rows, 1)))
            final = {}
            if full:
                for round_number in (1, 2):
                    receipt, created = _final_round(models, projections, round_number, len(inputs.REALTIME_FEATURES),
                                                    split, protocol, meter, verbose)
                    final[f"r{round_number}"] = receipt
                    new_fits += 8 * created
        if not full and (not evaluated or not any(stat[1] for dates in daily.values() for stat in dates.values())):
            raise ValueError("No eligible paired T4 pilot results")
        status = "development_full_fit_complete" if full else "development_pilot_complete"
        report = {"identity": trial.key, "protocol": protocol, "status": status,
                  "first_session": checked_days[0], "last_session": checked_days[-1],
                  "source_sessions": len(checked_days), "sessions_before_earlier_teacher": no_earlier_teacher,
                  "evaluation_sessions": evaluated, "comparisons": _summarize(daily), "ledger": str(results),
                  "final_models": final}
        created = storage.publish(analysis, lambda stage: storage.write(stage / "report.json", report))
        path = analysis / "report.json"
        if storage.read(path) != json.loads(storage.encode(report)):
            raise ValueError("T4 report does not match the registered run")
        trial.result = {"trial": trial.key, "attempt": trial.attempt, "new_fits": new_fits,
                        "new_report": created, "evaluation_sessions": evaluated,
                        "report": str(path), "resources": meter.snapshot(), "final_models": final,
                        "status": "synthetic_acceptance_fit" if scope == "engineering" else status}
    return trial.result


def main():
    from . import t4_fixture

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "acceptance", "train"))
    parser.add_argument("--full", action="store_true", help="use every admitted date and eligible candidate")
    args = parser.parse_args()
    action = args.action
    full = args.full
    if action == "acceptance":
        scope = "engineering"
        root = pipeline.LAYOUT.path("training", scope, "fixtures",
                                    "t4-" + storage.file_hash(t4_fixture.__file__)[:16])
        t4_fixture.write_fixture(root)
        gate = t4_data.preflight(root, pipeline.CUTOFF)
        args = dict(first=gate["first_decision"], last=gate["last_decision"], first_minute=30, verbose=False, full=full)
        receipt = _run(root, gate, scope, **args)
        repeat = _run(root, gate, scope, **args)
        if repeat["new_fits"] or repeat["new_report"] or repeat["report"] != receipt["report"]:
            raise ValueError("Identical T4 engineering run refitted or republished")
        receipt.update(status="synthetic_acceptance_passed", repeat_new_fits=0)
    else:
        gate = t4_data.preflight(pipeline.LAYOUT.data, pipeline.CUTOFF, historical_replay=True)
        if action == "status":
            print(json.dumps({**gate, "pilot": PILOT,
                              "full_dates": [gate["first_decision"], gate["last_decision"]]},
                             ensure_ascii=False, indent=2))
            return 0 if gate["ready"] else 2
        first, last = (gate["first_decision"], gate["last_decision"]) if full else PILOT
        receipt = _run(pipeline.LAYOUT.data, gate, "development",
                       first=first, last=last, first_minute=60, verbose=True, full=full)
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
