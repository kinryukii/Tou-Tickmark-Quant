"""T4 development research on order start times and as-of price/volume."""
from argparse import ArgumentParser
from contextlib import closing
from datetime import datetime, timezone
import gzip
from importlib.metadata import version
import shutil
import json
import os
import sqlite3
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import pipeline, storage, study, t4_data, t4_fixture, t4_samples
from . import t4_research as archived
from . import t4_research_replay as replay
from . import t4_sector as prior
from . import t4_sector_data as inputs
from .layout import safe_child
from .resources import JobMeter
from .t4_intraday_data import STEP as MINUTE
from .t4_research_fast_settle import settle_many

DESIGN = "execution-timing-live-information-v1"
HISTORY = prior.WARMUP
STEP = prior.STEP
SHARES = prior.SHARES
PLAN = "codex://threads/01a23cae-de5d-70a1-acbf-01807df086de"
FIELDS = ("x", "schedule", "side", "outcomes", "maturity_ns")
MEMBERS = tuple(name + ".npy" for name in FIELDS)
LAYOUT = pipeline.LAYOUT
MIN_FREE_DISK = prior.BUDGET["min_free_disk_bytes"]


def notify(event, **fields):
    prior.notify(event, pid=os.getpid(), **fields)


def protocol(gate, engineering):
    if not gate["ready"] or gate["kind"] != ("synthetic" if engineering else "real"):
        raise ValueError("T4 needs an admitted delivery in the requested scope")
    dates = gate["first_decision"], gate["last_decision"]
    if not (dates[0] <= dates[1] < gate["cutoff"] <= pipeline.CUTOFF):
        raise ValueError("T4 development dates breach the delivery cutoff")
    if not engineering:
        if (dates != prior.DATES or gate["delivery_id"] != archived.DELIVERY
                or gate["evidence_mode"] != "historical_bar_proxy"):
            raise ValueError("T4 is registered on the existing admitted historical delivery")
        execution = gate["execution"]
        expected = {"window_minutes": 5, "fixed_delay_minutes": 10, "participation": .01,
                    "slippage_bps": 5., "fee_bps": 1.}
        if any(float(execution[field]) != value for field, value in expected.items()):
            raise ValueError("T4 historical execution settings differ from the registered plan")
    from . import t4_timing_baselines as baselines
    from . import t4_timing_models as models
    from . import t4_timing_report as report

    return {
        "target": "T4", "version": DESIGN, "plan": PLAN,
        "scope": "engineering" if engineering else "development",
        "dates": dates, "delivery_id": gate["delivery_id"], "cutoff": gate["cutoff"],
        "exposure": "synthetic" if engineering else "previously_exposed",
        "source_clock": gate["evidence_mode"], "independent_test": False,
        "first_minute": 30 if engineering else 60, "shares": SHARES,
        "execution": gate["execution"], "delays": [1, 2],
        "stress_participation_scale": .5, "stress_extra_slippage_bps": 5,
        "pool": "all eligible point-in-time training members; original trade pool for scoring",
        "fold": {"minimum_train_sessions": HISTORY, "refit_every_sessions": STEP,
                 "primary_history": "expanding; all earlier admitted sessions",
                 "control_history": "rolling 30 sessions",
                 "maturity": "strictly before first decision time in the forward fold"},
        "weight": "one actually paired mature outcome per order, head, and separate minutes-left fit",
        "arms": {
            "primary": ["a_mars", "b_mars"], "linear": ["a_ridge", "b_ridge"],
            "price_and_volume_ablation": ["b_price_mars", "b_volume_mars"],
            "original_wait_target": ["a_mars_capacity", "b_mars_capacity"],
            "dual_trigger": ["a_mars_dual", "b_mars_dual"],
            "rolling_control": ["a_mars_rolling", "b_mars_rolling"],
        },
        "baseline_archives": {"job_127": baselines.PRIOR_127,
                              "legacy_ten_minute": archived.OLD_RUNS["legacy_two_action"],
                              "frozen_108": archived.OLD_RUNS["108"]},
        "model": models.MODEL_SPEC,
        "wait_match": report.WAIT_MATCH_SPEC, "frozen_simple": report.FROZEN_SIMPLE_SPEC,
        "evaluation": {"primary": ["b_mars", "a_mars"], "market_day_block": 5,
                       "confidence": .95, "min_cost_saving_bps": 1.,
                       "min_fill_difference_percentage_points": -.5},
        "resources": {
            "threads": prior.BUDGET["threads"],
            "max_job_commit_bytes": prior.BUDGET["max_job_commit_bytes"],
            "min_free_physical_bytes": prior.BUDGET["min_free_physical_bytes"],
            "min_free_disk_bytes": MIN_FREE_DISK,
            "projection": "one checkpointed minute-major date projection; mmap within fitting",
        },
        "implementation": pipeline._implementation(
            "t4_timing", "t4_timing_models", "t4_timing_report", "t4_timing_baselines",
            "t4_timing_acceptance", "t4_sector", "t4_sector_data", "t4_sector_models",
            "t4_intraday_data", "t4_research_replay", "t4_research_fast_settle",
            "t4_research_score", "t4_sector_report"),
        "runtime": {dep: version(dep) for dep in ("numpy", "scikit-learn", "pyarrow", "joblib")},
    }


def paths(spec, identity):
    return {role: LAYOUT.path(role, spec["scope"], "t4", DESIGN, identity)
            for role in ("training", "results", "analysis")}


def registered_retry(current, identity):
    """Load the original experiment before attaching an equivalent implementation."""
    if len(identity) != 64 or any(char not in "0123456789abcdef" for char in identity):
        raise ValueError("Invalid T4 registered design identity")
    db = safe_child(pipeline._study_scope("development"), "research_trials.sqlite3")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
        row = connection.execute("SELECT spec FROM designs WHERE id=? AND stage='fit'", (identity,)).fetchone()
    if row is None:
        raise ValueError("T4 retry needs a previously registered fit")
    registration = json.loads(row[0])
    if storage.digest({"stage": "fit", "spec": registration}) != identity:
        raise ValueError("T4 registered protocol does not match its identity")
    old = registration["protocol"]
    if storage.encode({**current, "implementation": old["implementation"]}) != storage.encode(old):
        raise ValueError("T4 retry would change the registered research protocol")
    old_code, new_code = old["implementation"], current["implementation"]
    if old_code.keys() != new_code.keys():
        raise ValueError("T4 retry changes the registered implementation dependencies")
    changed = {name for name in old_code if old_code[name] != new_code[name]}
    if not changed or not changed <= {"t4_timing", "t4_timing_models", "t4_timing_acceptance", "t4_sector_models"}:
        raise ValueError("T4 retry may only replace the accepted timing fit implementation")
    return registration


def fit_guard(meter, training):
    try:
        return prior.guard(meter, training)
    except MemoryError:
        notify("memory_guard", **meter.snapshot())
        raise


def project(day, plans, cutoff):
    """Project only the columns needed for the new tabular fits."""
    if day >= cutoff:
        raise ValueError("T4 projection must precede the development cutoff")
    if not plans:
        return {
            "x": np.empty((0, len(inputs.FEATURES)), np.float32),
            "schedule": np.empty((0, 0), np.int16),
            "side": np.empty(0, np.int8),
            "outcomes": np.empty((0, 0, 4), np.float64),
            "maturity_ns": np.empty((0, 0, 2), np.int64),
            "trade": np.empty(0, bool),
        }
    count, width = len(plans), len(plans[0].schedule)
    first_at = plans[0].first_at
    x = np.empty((count, width, len(inputs.FEATURES)), np.float32)
    schedule = np.empty((count, width), np.int16)
    side = np.empty(count, np.int8)
    outcomes = np.empty((count, width, 4), np.float64)
    maturity = np.empty((count, width, 2), np.int64)
    starts = np.arange(width)
    for i, plan in enumerate(plans):
        if (plan.day, plan.first_at, len(plan.schedule)) != (day, first_at, width):
            raise ValueError("T4 plans must share the registered date and decision clock")
        x[i] = inputs._features(plan)
        schedule[i] = plan.schedule
        side[i] = archived.SIDES.index(plan.side)
        outcomes[i], maturity[i] = inputs._outcomes(plan, starts, cutoff)
    return {
        "x": x.reshape(-1, len(inputs.FEATURES)),
        "schedule": schedule, "side": side, "outcomes": outcomes, "maturity_ns": maturity,
        "trade": np.fromiter((plan.trade_eligible for plan in plans), dtype=bool, count=count),
    }


def checkpoint(path, block):
    count, width = block["schedule"].shape
    def build(stage):
        for key in FIELDS:
            data = block[key]
            if key == "x":
                data = np.ascontiguousarray(data.reshape(count, width, len(inputs.FEATURES)).transpose(1, 0, 2))
            np.save(safe_child(stage, key + ".npy"), data, allow_pickle=False)
        archived._manifest(stage, MEMBERS, {"day": path.name, "orders": count, "minutes": width})

    storage.publish(path, build)
    return verify_day(path)


def verify_day(path):
    state = archived._verify(path, MEMBERS)
    if state["day"] != path.name:
        raise ValueError("T4 training projection day and receipt differ")
    return sum((path / name).stat().st_size for name in MEMBERS)


def load_fit(path, history, clock, meter, training, *, implementation_id, rolling=False):
    from . import t4_timing_models as models

    ranged = [p.name for p in history]
    fit_scope = {"first_session": ranged[0], "last_session": ranged[-1],
                 "training_sessions": len(ranged), "predict_from": clock.isoformat()}
    bundle = []

    def build(stage):
        started = perf_counter()
        options = {"guard": lambda: fit_guard(meter, training)}
        if rolling:
            options["primary_only"] = True
        value = models.fit(history, clock, **options)
        bundle.append(value)
        joblib.dump(value, safe_child(stage, "models.joblib"), compress=3)
        details = models.fit_receipt(value)
        archived._manifest(stage, ("models.joblib",), {
            **fit_scope, "implementation_id": implementation_id,
            "seconds": round(perf_counter() - started, 3), "fit": details,
        })

    created = storage.publish(path, build)
    receipt = archived._verify(path, ("models.joblib",))
    if any(receipt[key] != value for key, value in fit_scope.items()):
        raise ValueError("T4 fitted policy uses a different registered history or fold")
    return bundle[0] if created else joblib.load(safe_child(path, "models.joblib")), receipt, created


def arrival_size(plan):
    capacity = float(plan.expected_capacity[0])
    return (float(plan.quantity) / capacity if capacity > 0 else None, capacity == 0)


def _component_cost(plan, start, outcome):
    cost = outcome["cost_bps"]
    opp = outcome["unfilled_opportunity_bps"]
    fill = outcome["known_fill_fraction"]
    if cost is None or opp is None or fill is None or plan.reference is None:
        return {"pre_start_bps": None, "post_start_bps": None}
    now = plan.first_at + start * MINUTE
    known = plan._minutes.latest_known[(now - plan._minutes.opened) // MINUTE]
    price = 0.
    if fill:
        if known < 0:
            return {"pre_start_bps": None, "post_start_bps": None}
        try:
            price, _ = t4_samples._mark(plan._minutes, plan._minutes.opened + (known + 1) * MINUTE, asof=now)
        except LookupError:
            return {"pre_start_bps": None, "post_start_bps": None}
    sign = 1 if plan.side == "buy" else -1
    pre = sign * float(fill) * (float(price / plan.reference) - 1.) * 10000. if fill else 0.
    return {"pre_start_bps": pre, "post_start_bps": float(cost) - float(opp) - pre}


def _end_mark(plan):
    try:
        t4_samples._mark(plan._minutes, plan._minutes.closed)
    except LookupError:
        return False
    return True


def ledger(path, day, plans, predictions, matcher, fold, engineering, audit):
    from . import t4_timing_baselines as baselines

    names = ("paths.jsonl.gz", "coverage.json")
    expected = {"day": day, "fold": fold}

    def build(stage):
        baseline = baselines.for_day(day, engineering)
        prior_audit = baselines.reference_127(day, engineering) if audit else None
        count = {"admitted_plans": len(plans), "trade_plans": 0, "scalar_checks": 0}
        with gzip.open(safe_child(stage, names[0]), "wb", compresslevel=3) as output:
            for i, plan in enumerate(plans):
                if not plan.trade_eligible:
                    continue
                count["trade_plans"] += 1
                cap_ratio, zero_cap = arrival_size(plan)
                match_size = float("inf") if zero_cap else cap_ratio
                deadline = len(plan.schedule) - 1
                choices = baseline.choices(plan)
                choices.update({name: orders[i] for name, orders in predictions.items()})
                if "b_mars" in choices:
                    choices["wait_matched"] = matcher.choose(
                        day, plan.asset, plan.side, match_size, deadline, int(plan.schedule[0]), quantity=str(plan.quantity))
                starts = sorted({action["start"] for action in choices.values()})
                base = settle_many(plan, starts)
                stress = settle_many(plan, starts, stress=True)
                base_original = {start: outcome.copy() for start, outcome in base.items()} if prior_audit else {}
                stress_original = {start: outcome.copy() for start, outcome in stress.items()} if prior_audit else {}
                for start in starts:
                    if audit:
                        if base[start] != replay.settle(plan, start) or stress[start] != replay.settle(plan, start, True):
                            raise ValueError("T4 batch execution differs from the scalar execution contract")
                        count["scalar_checks"] += 1
                    base[start].update(_component_cost(plan, start, base[start]))
                    stress[start].update(_component_cost(plan, start, stress[start]))
                row = {
                    "asset": plan.asset, "side": plan.side, "quantity": str(plan.quantity),
                    "sector": "unknown", "capacity_group": plan.capacity_group, "deadline": deadline,
                    "arrival_relative_size": cap_ratio, "arrival_capacity_zero": zero_cap,
                    "reference_evidence": plan.reference is not None, "terminal_evidence": _end_mark(plan),
                    "baseline_availability": baseline.availability(plan),
                    "policies": {name: {"action": action, "base": base[action["start"]],
                                        "stress": stress[action["start"]]}
                                 for name, action in choices.items()},
                }
                if prior_audit:
                    prior_audit.compare({**row, "policies": {
                        name: {"action": action, "base": base_original[action["start"]],
                               "stress": stress_original[action["start"]]}
                        for name, action in choices.items() if name in prior.BASELINES}})
                output.write(storage.encode(row) + b"\n")
        if prior_audit:
            count["job_127_check"] = prior_audit.finish(count["trade_plans"])
        storage.write(safe_child(stage, names[1]), count)
        archived._manifest(stage, names, expected)

    storage.publish(path, build)
    state = archived._verify(path, names)
    if any(state[key] != value for key, value in expected.items()):
        raise ValueError("T4 result checkpoint does not match the registered day or fold")
    return storage.read(safe_child(path, names[1]))


def observe(matcher, day, path):
    """Rebuild the historical matched-wait law on resume from saved OOF decisions."""
    with gzip.open(safe_child(path, "paths.jsonl.gz"), "rb") as rows:
        for line in rows:
            row = json.loads(line)
            dynamic = row["policies"].get("b_mars")
            if dynamic is None:
                continue
            ratio = float("inf") if row["arrival_capacity_zero"] else row["arrival_relative_size"]
            matcher.observe(day, row["side"], ratio, row["deadline"], dynamic["action"]["start"])


def verify_retry(training, projection, days, prefix, meter):
    """Re-fit one archived fold and compare its parameters and OOF actions."""
    from . import t4_timing_models as models

    if prefix < HISTORY + STEP:
        raise ValueError("T4 retry needs an intact representative forward fold")
    folder = safe_child(training, "folds", days[HISTORY], "expanding")
    previous = archived._verify(folder, ("models.joblib",))
    clock = datetime.fromisoformat(previous["predict_from"])
    if (previous["first_session"], previous["last_session"], previous["training_sessions"]) != (
            days[0], days[HISTORY - 1], HISTORY):
        raise ValueError("T4 retry representative training window differs from the original")
    reference = joblib.load(safe_child(folder, "models.joblib"))
    started = perf_counter()
    notify("retry_equivalence_started", forward_fold=days[HISTORY], training_sessions=HISTORY)
    with threadpool_limits(limits=prior.BUDGET["threads"]):
        candidate = models.fit(projection[:HISTORY], clock, guard=lambda: fit_guard(meter, training))
    models.assert_same_fit(reference, candidate)
    for i in range(HISTORY, HISTORY + STEP):
        block = {name: np.load(safe_child(projection[i], name + ".npy"), allow_pickle=False)
                 for name in ("x", "schedule", "side")}
        if models.actions(block, reference) != models.actions(block, candidate):
            raise ValueError(f"T4 retry changed representative OOF actions on {days[i]}")
    return {"fold": days[HISTORY], "model_parameters_equal": True, "action_sessions_equal": STEP,
            "elapsed_seconds": round(perf_counter() - started, 2), "resources": fit_guard(meter, training)}


def run(root, gate, engineering, pilot, *, retry=None, acceptance_receipt=None):
    from . import t4_timing_models as models
    from . import t4_timing_report as report

    spec = protocol(gate, engineering)
    implementation = spec["implementation"]
    implementation_id = storage.digest(implementation)
    registration = {"protocol": spec} if retry is None else registered_retry(spec, retry)
    identity = storage.digest({"stage": "fit", "spec": registration})
    dirs = paths(spec, identity)
    training, results, analysis = (dirs[name] for name in ("training", "results", "analysis"))
    receipt = safe_child(analysis, "report.json")
    pilot_receipt = safe_child(training, "representative-fold.json")
    if receipt.is_file():
        state = storage.read(receipt)
        if state["identity"] != identity or not state["acceptance_passed"]:
            raise ValueError("T4 report does not match the requested fit")
        notify("reused", identity=identity, report=receipt.as_posix())
        return
    if pilot and pilot_receipt.is_file():
        state = storage.read(pilot_receipt)
        if state["identity"] != identity:
            raise ValueError("T4 representative-fold receipt does not match the requested fit")
        notify("pilot_reused", **state)
        return
    if not (engineering or pilot):
        if not pilot_receipt.is_file() or storage.read(pilot_receipt)["identity"] != identity:
            raise ValueError("T4 expanding development requires a measured representative forward fold")
    meter = JobMeter()
    with prior.single_writer(training), study.track(pipeline._study_scope(spec["scope"]), "fit", registration) as trial:
        notify("registered", identity=identity, scope=spec["scope"], dates=spec["dates"],
               attempt=trial.attempt, training=training.as_posix(), results=results.as_posix(),
               analysis=analysis.as_posix())
        fit_guard(meter, training)
        provenance = None
        if retry is not None:
            provenance = {
                "identity": identity, "attempt": trial.attempt, "implementation": implementation,
                "implementation_id": implementation_id, "engineering_receipt": acceptance_receipt.as_posix(),
                "engineering_receipt_hash": storage.file_hash(acceptance_receipt),
                "status": "registered",
            }
            retry_receipt = safe_child(training, "retries", f"{trial.attempt}.json")
            storage.atomic_write(retry_receipt, provenance)
        opt = None
        if engineering:
            from . import t4_timing_acceptance

            opt = t4_timing_acceptance.verify(root, gate)
        full_days = inputs.admitted_days(root, gate, *spec["dates"])
        days = full_days[:HISTORY + STEP] if pilot else full_days
        if len(days) < HISTORY + STEP:
            raise ValueError("T4 requires one complete forward fold")
        ledger_paths = [safe_child(results, "days", day) for day in days]
        projection_paths = [safe_child(training, "projection", day) for day in days]
        prefix = next((i for i, loc in enumerate(ledger_paths) if not (loc / "manifest.json").is_file()), len(days))
        if any((loc / "manifest.json").is_file() for loc in ledger_paths[prefix + 1:]):
            raise ValueError("T4 completed ledger dates are not contiguous; matched-wait history cannot be resumed")
        matcher = report.WaitMatch()
        cache_bytes = 0
        for i in range(prefix):
            archived._verify(ledger_paths[i], ("paths.jsonl.gz", "coverage.json"))
            cache_bytes += verify_day(projection_paths[i])
            if i >= HISTORY:
                observe(matcher, days[i], ledger_paths[i])
        expansion = rolling = None
        timing = {}
        for n in range(HISTORY, prefix, STEP):
            location = safe_child(training, "folds", days[n], "expanding")
            timing[days[n]] = archived._verify(location, ("models.joblib",))
        begin = perf_counter()
        audited_day = {days[0], days[HISTORY], days[-1]}
        projection = projection_paths[:prefix]
        if provenance is not None:
            provenance.update(status="checkpoint_verified", days_before_retry=prefix)
            storage.atomic_write(retry_receipt, provenance)
            equivalence = verify_retry(training, projection, days, prefix, meter)
            provenance.update(status="equivalence_verified", equivalence=equivalence)
            storage.atomic_write(retry_receipt, provenance)
            notify("retry_equivalence_completed", **equivalence)
        with threadpool_limits(limits=prior.BUDGET["threads"]):
            if prefix < len(days):
                stream = inputs.iter_days(root, gate, days[prefix], days[-1], SHARES, first_minute=spec["first_minute"],
                                         include_training_only=True)
                for i, (actual_day, plans) in enumerate(stream, prefix):
                    day = days[i]
                    if actual_day != day:
                        raise ValueError("T4 plan loader diverged from the admitted exchange calendar")
                    block = project(day, plans, gate["cutoff"])
                    if i >= HISTORY and (expansion is None or (i - HISTORY) % STEP == 0):
                        fold_index = i - (i - HISTORY) % STEP
                        fold = days[fold_index]
                        current = min((p.first_at for p in plans), default=None)
                        midnight = datetime.fromisoformat(fold).replace(tzinfo=timezone.utc)
                        clock = current if i == fold_index and current is not None else midnight
                        train_history = projection[:fold_index]
                        folder = safe_child(training, "folds", fold)
                        if i != fold_index:
                            stored = storage.read(safe_child(folder, "expanding", "manifest.json"))
                            clock = datetime.fromisoformat(stored["predict_from"])
                        notify("fold_fitting", fold=fold, sessions=len(train_history), cache_bytes=cache_bytes)
                        expansion, stats, created = load_fit(
                            safe_child(folder, "expanding"), train_history, clock, meter, training,
                            implementation_id=implementation_id)
                        if len(train_history) == HISTORY:
                            rolling = expansion
                        else:
                            rolling, _, _ = load_fit(
                                safe_child(folder, "rolling-30"), train_history[-HISTORY:], clock, meter, training,
                                implementation_id=implementation_id, rolling=True)
                        timing[fold] = stats
                        notify("fold_fitted" if created else "fold_reused", fold=fold, fit_seconds=stats["seconds"],
                               resources=prior.guard(meter, training))
                    active = {} if i < HISTORY else models.actions(block, expansion)
                    if i >= HISTORY:
                        other = active if rolling is expansion else models.actions(block, rolling)
                        active.update({name + "_rolling": other[name] for name in ("a_mars", "b_mars")})
                    projection_size = sum(block[name].nbytes for name in FIELDS)
                    if not projection_paths[i].is_dir() and shutil.disk_usage(training).free < MIN_FREE_DISK + projection_size:
                        raise OSError("T4 next date projection would exceed the disk reserve")
                    cache_bytes += checkpoint(projection_paths[i], block)
                    projection.append(projection_paths[i])
                    counts = ledger(ledger_paths[i], day, plans, active, matcher,
                                    None if i < HISTORY else fold, engineering, day in audited_day)
                    if active:
                        observe(matcher, day, ledger_paths[i])
                    if (i + 1) % 10 == 0 or i + 1 == len(days):
                        notify("progress", done_sessions=i + 1, total_sessions=len(days),
                               eligible_plans=counts["admitted_plans"], cache_bytes=cache_bytes,
                               elapsed_seconds=round(perf_counter() - begin, 2), resources=prior.guard(meter, training))
        if not all((p / "manifest.json").is_file() for p in ledger_paths):
            raise ValueError("T4 cannot publish an incomplete evaluation")
        if pilot:
            sample_audits = {days[i]: storage.read(safe_child(path, "coverage.json"))
                             for i, path in enumerate(ledger_paths) if days[i] in audited_day}
            state = {"identity": identity, "done_sessions": len(days), "total_sessions": len(full_days),
                     "projection_bytes": cache_bytes, "baseline_audits": sample_audits, "fit_seconds": timing[days[HISTORY]]["seconds"],
                     "elapsed_seconds": round(perf_counter() - begin, 2), "resources": prior.guard(meter, training),
                     "fit": timing[days[HISTORY]]["fit"], "results": results.as_posix()}
            storage.atomic_write(pilot_receipt, state)
            trial.result = {"status": "representative_fold_completed", "receipt": pilot_receipt.as_posix(), **state}
            notify("pilot_completed", **state)
            return
        evaluation = report.evaluate(days, ledger_paths, HISTORY)
        if engineering and not timing:
            raise ValueError("T4 engineering must exercise at least one complete fitted fold")
        state = {"identity": identity, "protocol": registration["protocol"], "acceptance_passed": True,
                 "optimization_checks": opt, "role": spec["scope"], "resources": prior.guard(meter, training),
                 "projection_bytes": cache_bytes, "folds": timing, "evaluation": evaluation,
                 "results": results.as_posix()}
        if provenance is not None:
            state["retry_receipt"] = retry_receipt.as_posix()
            state["retry_implementation"] = implementation
        storage.publish(analysis, lambda stage: storage.write(safe_child(stage, "report.json"), state))
        trial.result = {"identity": identity, "report": receipt.as_posix(), "resources": state["resources"]}
        notify("completed", **trial.result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "acceptance", "pilot", "train"))
    parser.add_argument("--retry-design", help="Resume a registered study after an equivalent engineering fix")
    args = parser.parse_args()
    action = args.action
    if args.retry_design is not None and action != "train":
        parser.error("--retry-design applies to train")
    fixture = LAYOUT.path("training", "engineering", "fixtures",
                          "t4-live-information-" + storage.file_hash(t4_fixture.__file__)[:16])
    if action == "status":
        gate = t4_data.preflight(LAYOUT.data, pipeline.CUTOFF, historical_replay=True)
        spec = protocol(gate, False)
        identity = storage.digest({"stage": "fit", "spec": {"protocol": spec}})
        out = paths(spec, identity)
        notify("delivery_ready", identity=identity, dates=spec["dates"], cutoff=gate["cutoff"],
               **{role: str(location) for role, location in out.items()})
        return
    if action == "acceptance":
        t4_fixture.write_fixture(fixture)
        gate = t4_data.preflight(fixture, pipeline.CUTOFF)
        run(fixture, gate, True, False)
        return
    fixture_gate = t4_data.preflight(fixture, pipeline.CUTOFF)
    engineering_spec = protocol(fixture_gate, True)
    engineering_id = storage.digest({"stage": "fit", "spec": {"protocol": engineering_spec}})
    acceptance_path = safe_child(paths(engineering_spec, engineering_id)["analysis"], "report.json")
    accepted = storage.read(acceptance_path) if acceptance_path.is_file() else {}
    if (accepted.get("identity") != engineering_id or accepted.get("role") != "engineering"
            or not accepted.get("acceptance_passed")
            or [row["round"] for row in accepted.get("optimization_checks", ())] != list(range(1, 6))):
        raise ValueError("T4 development needs all five current-version synthetic checks")
    root = LAYOUT.data
    gate = t4_data.preflight(root, pipeline.CUTOFF, historical_replay=True)
    run(root, gate, False, action == "pilot", retry=args.retry_design, acceptance_receipt=acceptance_path)


if __name__ == "__main__":
    main()

