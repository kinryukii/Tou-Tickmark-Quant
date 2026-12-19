"""Continue a frozen T4 run with a verified execution-only acceleration."""
from argparse import ArgumentParser
from contextlib import closing, contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import sqlite3

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import pipeline, storage, study, t4_data
from . import t4_research as research
from . import t4_research_batch_cache as batch_cache
from . import t4_research_fast_predict as fast_predict
from .layout import safe_child
from .resources import JobMeter

CACHE_BYTES = 12 * 1024**3
CACHE_RAM = 128 * 1024**2
RUN_ID = "26cd52d7502f0da816cd556ffe7c9aa0476740ccca68046d3f56250246c1a0e9"
ORIGINAL = 116


def _db(scope, mode="ro"):
    db = pipeline._study_scope(scope) / "research_trials.sqlite3"
    return closing(sqlite3.connect(db.resolve().as_uri() + "?mode=" + mode, uri=True, timeout=30))


def _frozen(gate, *, mode="full"):
    protocol = research._protocol(gate, mode)
    design = {"protocol": protocol}
    identity = storage.digest({"stage": "fit", "spec": design})
    scope = "engineering" if mode == "engineering" else "development"
    with _db(scope) as db:
        state = db.execute("SELECT spec FROM designs WHERE id=? AND stage='fit'", (identity,)).fetchone()
    if state is None or json.loads(state[0]) != json.loads(storage.encode(design)):
        raise ValueError("Resume must match an existing frozen T4 design and implementation")
    if mode == "full" and (identity != RUN_ID or gate["delivery_id"] != research.DELIVERY):
        raise ValueError("This handoff is scoped to T4 full run 116")
    return identity, design


def _revision():
    names = ("t4_research_resume", "t4_research_fast_predict", "t4_research_batch_cache")
    return {"code": pipeline._implementation(*names),
            "cache": {"max_scratch_bytes": CACHE_BYTES, "max_ram_bytes": CACHE_RAM,
                      "unchanged_chronological_batches": True},
            "prediction": "same native kernels, ordered reduction, reuse exact round-one fusion components",
            "threads_per_fit": 2, "max_independent_tabular_workers": 2,
            "parallel_fit_requires_free_bytes": 1024**3}


def _admitted_dates(data, gate, protocol):
    historical = gate["evidence_mode"] == "historical_bar_proxy"
    manifest, parts, limit, spec, *_ = t4_data._delivery(data, gate["cutoff"], historical_replay=historical)
    if t4_data._delivery_id(manifest) != gate["delivery_id"] or limit != gate["cutoff"]:
        raise ValueError("T4 resume delivery differs from the frozen identity")
    sessions, _, _ = t4_data._tables(parts, spec, include_prices=False)
    first, last = protocol["dates"]
    days = sorted(day for day in sessions if first <= day <= last)
    if not days or (days[0], days[-1]) != (first, last):
        raise ValueError("T4 resume calendar differs from its registered boundaries")
    return days


def _load_fit(path, day, arm, round_number, expected_dates):
    if not (path / "manifest.json").is_file():
        return None
    files = ("components.json",) if round_number == 1 and arm == "fusion" else ("models.joblib",)
    meta = research._verify(path, files)
    if (meta["arm"] != arm or meta["round"] != round_number or meta["predict_from"] != day
            or meta["train_sessions"] != expected_dates):
        raise ValueError(f"Cached T4 fold scope mismatch: {day}/r{round_number}/{arm}")
    if files[0] == "components.json":
        return storage.read(path / files[0]), meta
    return joblib.load(path / files[0]), meta


def _load_prior_models(training, days, prefix):
    # Resolve just the most recent successful fit per arm. A fold that had no
    # eligible rows retains its last usable model exactly as in the primary runner.
    fits = {1: {}, 2: {}}
    scheduled = list(range(30, prefix, 20))
    for rnd in (1, 2):
        count = 30 if rnd == 1 else 20
        allowed = [i for i in scheduled if rnd == 1 or i >= 50]
        for arm in research.ARMS:
            for i in reversed(allowed):
                path = safe_child(training, "folds", days[i], f"r{rnd}", arm)
                if not (path / "manifest.json").is_file():
                    continue
                fit = _load_fit(path, days[i], arm, rnd, days[i - count:i])
                if rnd == 1 and arm == "fusion":
                    alias, meta = fit
                    names = ("ridge", "hist_gbdt")
                    components = []
                    for name in names:
                        part = safe_child(training, "folds", days[i], "r1", name)
                        member = _load_fit(part, days[i], name, 1, days[i - count:i])
                        if member is None or research._model_fingerprint(member[1]) != alias[name]:
                            raise ValueError("Cached T4 fusion has a different dated base model")
                        components.append(member[0])
                    fit = tuple(zip(*components)), meta
                fits[rnd][arm] = fit
                break
    return fits


def _restore(training, results, days):
    paths, ledgers = [], []
    replayed = 0
    seen = {1: set(), 2: set()}
    # Once a fitted first-round policy exists, the original runner produced a
    # daily ledger even if market evidence was missing for every eligible order.
    first_ledger = next((day for day in days if (results / "ledger" / day / "manifest.json").is_file()), None)
    first_active = None
    for i in range(30, len(days), 20):
        day = days[i]
        if any((training / "folds" / day / "r1" / arm / "manifest.json").is_file()
               for arm in research.ARMS):
            first_active = day
            break
    if first_ledger != first_active and first_ledger is not None:
        raise ValueError("T4 saved first scored day disagrees with its first active model")
    for day in days:
        date_path = safe_child(training, "dates", day)
        if not (date_path / "manifest.json").is_file():
            break
        projected = storage.read(date_path / "manifest.json")
        if projected["day"] != day or set(projected["sha256"]) != {"block.npz", "plans.json"}:
            raise ValueError("T4 saved projection date or files differ from their manifest")
        if first_active is not None and day >= first_active:
            target = safe_child(results, "ledger", day)
            teacher = safe_child(date_path, "teachers")
            if not (target / "manifest.json").is_file() or not (teacher / "manifest.json").is_file():
                break
            score = storage.read(target / "manifest.json")
            teacher_meta = storage.read(teacher / "manifest.json")
            r1 = {name[3:] for name in score["forecasts"] if name.startswith("r1_")}
            if (score["day"] != day or teacher_meta["day"] != day
                    or r1 != set(teacher_meta["fits"]) or not r1
                    or set(score["sha256"]) != {"paths.jsonl.gz", "tail.json"}
                    or set(teacher_meta["sha256"]) != {"teachers.npz"}):
                raise ValueError("T4 saved complete-day lineage is inconsistent")
            if score["trade_plans"]:
                for rnd in (1, 2):
                    seen[rnd].update(name[3:] for name in score["forecasts"] if name.startswith(f"r{rnd}_"))
            replayed += score["trade_plans"]
            ledgers.append(target)
        paths.append(date_path)
    if any((results/"ledger"/day/"manifest.json").is_file() for day in days[len(paths) + 1:]):
        raise ValueError("T4 result ledgers contain a gap inside the resumed prefix")
    return paths, ledgers, seen, replayed


def _grid(block, prediction):
    values = np.full(block["schedule"].shape, np.nan)
    if len(prediction):
        values[block["plan"], block["minute"]] = research._trigger(prediction)
    return values, prediction[:, 4] if prediction.shape[1] == 5 else None


def _scores(block, fits):
    predictions = {}
    output = {}
    for arm, (model, receipt) in fits.items():
        if arm == "fusion" and receipt["round"] == 1 and all(
            member in predictions and fits[member][1]["predict_from"] == receipt["predict_from"]
            for member in ("ridge", "hist_gbdt")
        ):
            prediction = 0.5 * (predictions["ridge"] + predictions["hist_gbdt"])
        else:
            prediction = research._score_arm(arm, model, block)
        if arm in ("ridge", "hist_gbdt"):
            predictions[arm] = prediction
        output[arm] = _grid(block, prediction)
    return output


@contextmanager
def _use_batch_cache(cache):
    # The unchanged scientific runner still creates, fits and loads the model.
    # Only its repeatable batch reader is replaced in this isolated interpreter.
    original = research._batches
    research._batches = cache.batches
    try:
        yield
    finally:
        research._batches = original


def _fit_one(path, history, arm, rnd, day, meter, budget, base, verbose=True):
    if rnd == 1 and arm == "fusion":
        return research._fusion_from_pair(path, base, history, day, verbose=verbose)
    return research._fit(path, history, arm, rnd, day, meter, budget, verbose=verbose)


def _worker(location, history, arm, rnd, day, meter, budget, verbose):
    # OpenMP thread settings are inherited by neither Python pool workers nor
    # their tasks. Keep the original native thread count inside every fit.
    with threadpool_limits(limits=budget["threads"], user_api="openmp"):
        return research._fit(location, history, arm, rnd, day, meter, budget, verbose=verbose)


def _fit_stage(location, history, rnd, day, meter, budget, active, *, arms=research.ARMS,
               verbose=True, verify_parallel=False):
    snapshot = meter.snapshot()
    parallel = (snapshot.get("system_available_physical_bytes", 0) >= 1024**3
                and snapshot.get("job_peak_commit_bytes", 0) < 4 * 1024**3)
    if not (parallel or verify_parallel):
        for arm in arms:
            fit = _fit_one(location(arm), history, arm, rnd, day, meter, budget, active, verbose=verbose)
            if fit is not None:
                active[arm] = fit
        return
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="t4-tabular") as workers:
        pending = {
            arm: workers.submit(_worker, location(arm), history, arm, rnd, day, meter, budget, verbose)
            for arm in arms if arm not in research.SEQUENCE_ARMS and not (rnd == 1 and arm == "fusion")
        }
        for arm in arms:
            if arm in pending:
                fit = pending[arm].result()
            else:
                # Sequence fitting touches process-global PyTorch RNG/thread
                # settings. Wait for independent tabular work before it starts.
                if arm in research.SEQUENCE_ARMS:
                    for task in pending.values():
                        task.result()
                fit = _fit_one(location(arm), history, arm, rnd, day, meter, budget, active, verbose=verbose)
            if fit is not None:
                active[arm] = fit


@contextmanager
def _working_cache(parent):
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cache-", dir=parent) as scratch:
        with batch_cache.BatchCache(Path(scratch), CACHE_BYTES, ram_bytes=CACHE_RAM) as cache, _use_batch_cache(cache):
            yield


def _continue(data, gate):
    identity, design = _frozen(gate)
    p = design["protocol"]
    scope = "development"
    training = pipeline.LAYOUT.path("training", scope, "t4", "research", identity)
    results = pipeline.LAYOUT.path("results", scope, "t4", "research", identity)
    analysis = pipeline.LAYOUT.path("analysis", scope, "t4", "research", identity)
    with _db(scope) as db:
        active = db.execute("SELECT id FROM attempts WHERE design_id=? AND status='started'", (identity,)).fetchall()
        previous = db.execute("SELECT id,status FROM attempts WHERE design_id=? ORDER BY id DESC LIMIT 1",
                              (identity,)).fetchone()
    if active or previous is None or previous[1] not in ("interrupted", "failed"):
        raise ValueError("T4 has no single-writer handoff from an interrupted or failed attempt")
    if (analysis / "report.json").is_file():
        raise ValueError("T4 already has a final report; verify it without refitting")
    revision = _revision()
    compatibility = _read_acceptance(revision)
    days = _admitted_dates(data, gate, p)
    history, ledgers, seen, plans_replayed = _restore(training, results, days)
    resume_index = len(history)
    meter = JobMeter()
    budget = p["resource"]
    cache_root = safe_child(training, "execution-cache")
    fast_predict.install()
    with study.track(pipeline._study_scope(scope), "fit", design) as trial:
        execution = {"revision": revision, "study": identity, "attempt": trial.attempt,
                     "previous_attempt": previous[0], "reused_completed_sessions": resume_index,
                     "resume_from": days[resume_index] if resume_index < len(days) else None,
                     "parity": compatibility}
        execution_path = safe_child(training, "executions", str(trial.attempt), "receipt.json")
        storage.atomic_write(execution_path, execution)
        print(json.dumps({"event": "resumed", **execution}), flush=True)
        with threadpool_limits(limits=budget["threads"]):
            fits = _load_prior_models(training, days, resume_index)
            if resume_index < len(days):
                cursor = research.inputs.iter_days(
                    data, gate, days[resume_index], days[-1], tuple(p["orders"]["quantities"]),
                    first_minute=p["orders"]["earliest_minute"], include_training_only=True)
                for i, (day, plans) in enumerate(cursor, resume_index):
                    if day != days[i]:
                        raise ValueError("T4 resumed iterator skipped a registered decision date")
                    if i % 5 == 0:
                        research.previous._resource_guard(budget, meter)
                    if i >= 30 and (i - 30) % 20 == 0:
                        with _working_cache(cache_root):
                            for rnd, count in ((1, 30), (2, 20)):
                                if rnd == 2 and i < 50:
                                    continue
                                def location(arm):
                                    return safe_child(training, "folds", day, f"r{rnd}", arm)

                                _fit_stage(location, history[-count:], rnd, day, meter, budget, fits[rnd])
                    path = safe_child(training, "dates", day)
                    block = research._projection(path, day, plans)
                    scores = {rnd: _scores(block, fits[rnd]) for rnd in (1, 2)}
                    research._write_teachers(path, day, block, scores[1], fits[1])
                    if scores[1]:
                        calibration = {**research._calibration(block, scores[1], 1),
                                       **research._calibration(block, scores[2], 2, path)}
                        target = safe_child(results, "ledger", day)
                        forecasts = {f"r{rnd}_{arm}": value[0] for rnd in (1, 2)
                                     for arm, value in scores[rnd].items()}
                        state = research._record_day(target, day, plans, forecasts, "full", calibration)
                        plans_replayed += state["trade_plans"]
                        if state["trade_plans"]:
                            for rnd in (1, 2):
                                seen[rnd].update(scores[rnd])
                        ledgers.append(target)
                    history.append(path)
                    if (i + 1) % 20 == 0:
                        print(json.dumps({"event": "projected", "mode": "full", "day": day, "sessions": i + 1,
                                          "resources": meter.snapshot()}), flush=True)
            if len(history) != len(days) or any(seen[rnd] != set(research.ARMS) for rnd in (1, 2)):
                raise ValueError("T4 continuation has missing dates or registered OOF policies")
            fits.clear()
            final = {}
            with _working_cache(cache_root):
                for rnd in (1, 2):
                    final[f"r{rnd}"], base = {}, {}
                    for arm in research.ARMS:
                        path = safe_child(training, "final", f"r{rnd}", arm)
                        fit = _fit_one(path, history, arm, rnd, None, meter, budget, base)
                        if fit is None:
                            raise ValueError(f"No T4 final result for r{rnd}/{arm}")
                        final[f"r{rnd}"][arm] = fit[1]
                        if arm in ("ridge", "hist_gbdt"):
                            base[arm] = fit
        for target in ledgers:
            research._verify(target, ("paths.jsonl.gz", "tail.json"))
        assessment = research._report(ledgers, [day for day in days if day >= ledgers[0].name])
        report = {"identity": identity, "protocol": p, "acceptance_passed": True,
                  "source_sessions": len(history), "oof_sessions": len(ledgers),
                  "plans_replayed": plans_replayed, "final_models": final,
                  "ledger": str(results), "assessment": assessment,
                  "execution_handoff": execution}
        destination = analysis / "report.json"
        storage.publish(analysis, lambda stage: storage.write(stage / "report.json", report))
        if storage.read(destination) != json.loads(storage.encode(report)):
            raise ValueError("T4 resumed report disagrees with its published receipt")
        trial.result = {"report": str(destination), "identity": identity, "attempt": trial.attempt,
                        "mode": "full", "status": "completed", "oof_sessions": len(ledgers),
                        "plans_replayed": plans_replayed, "arms": list(research.ARMS), "resources": meter.snapshot(),
                        "execution_receipt": str(execution_path)}
    return trial.result


def _acceptance_root(revision):
    key = storage.digest(revision)
    return pipeline.LAYOUT.path("analysis", "engineering", "t4", "research-execution", key)


def _read_acceptance(revision):
    path = _acceptance_root(revision) / "receipt.json"
    result = storage.read(path)
    if result["revision"] != revision or result["status"] != "verified_equivalence":
        raise ValueError("The exact T4 execution revision has not passed engineering equivalence")
    return result


def _same(left, right):
    if len(left) != len(right):
        raise ValueError("T4 optimized stream changed its parts")
    for a, b in zip(left, right):
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise ValueError("T4 optimized stream must preserve bit values, dtype, and row order")


def _verify_engineering():
    from itertools import zip_longest

    fixture = pipeline.LAYOUT.path("training", "engineering", "fixtures",
                                  "t4-" + storage.file_hash(research.t4_fixture.__file__)[:16])
    gate = t4_data.preflight(fixture, pipeline.CUTOFF)
    identity, design = _frozen(gate, mode="engineering")
    research._require_phase(gate, "engineering")
    rev = _revision()
    training = pipeline.LAYOUT.path("training", "engineering", "t4", "research", identity)
    results = pipeline.LAYOUT.path("results", "engineering", "t4", "research", identity)
    days = _admitted_dates(fixture, gate, design["protocol"])
    paths, ledgers, seen, _ = _restore(training, results, days)
    if len(paths) != len(days) or any(seen[r] != set(research.ARMS) for r in (1, 2)):
        raise ValueError("The original engineering fold history is incomplete")
    indices = [50, 52]
    if len(days) <= max(indices):
        raise ValueError("Need original synthetic R1/R2 forecast data")
    predictions, forecasts, stream_checks, teacher_checks, action_checks = {}, {}, 0, 0, 0
    parallel_fit_checks = 0
    budget = design["protocol"]["resource"]
    with threadpool_limits(limits=budget["threads"]):
        baseline = research._batches
        target = safe_child(training, "execution-cache")
        target.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".parity-", dir=target) as scratch, \
                batch_cache.BatchCache(Path(scratch), 64 * 1024**2, ram_bytes=16 * 1024**2) as cache:
            for rnd in (1, 2):
                for arm in ("ridge", "quantile", "tcn"):
                    for side in (0, 1):
                        for feature_data in (False, True):
                            args = (paths[30:53], arm, side, rnd)
                            opts = {"feature_data": feature_data}
                            for old, new in zip_longest(baseline(*args, **opts), cache.batches(*args, **opts)):
                                if old is None or new is None:
                                    raise ValueError("T4 acceleration changed the count of batches")
                                _same(old, new)
                                stream_checks += 1
            paired = ("hist_gbdt", "extra_trees")
            engineering_meter = JobMeter()
            with _use_batch_cache(cache):
                fitted = {}
                _fit_stage(lambda arm: safe_child(Path(scratch), "parallel", arm),
                           paths[20:50], 1, days[50], engineering_meter, budget, fitted,
                           arms=paired, verbose=False, verify_parallel=True)
            with np.load(paths[50] / "block.npz", allow_pickle=False) as payload:
                probe = {name: payload[name] for name in payload.files}
            existing = _load_prior_models(training, days, 51)[1]
            for arm in paired:
                assert fitted[arm][1]["fit_heads"] == existing[arm][1]["fit_heads"]
                expected = research._score_arm(arm, existing[arm][0], probe)
                actual = research._score_arm(arm, fitted[arm][0], probe)
                _same((expected,), (actual,))
                parallel_fit_checks += 1
        for i in indices:
            fits = _load_prior_models(training, days, i + 1)
            with np.load(paths[i] / "block.npz", allow_pickle=False) as data:
                block = {name: data[name] for name in data.files}
            predictions[i] = {r: {arm: research._score_arm(arm, m, block) for arm, (m, _) in fits[r].items()}
                              for r in (1, 2)}
            forecasts[i] = fits, block
        fast_predict.install()
        for i in indices:
            fits, block = forecasts[i]
            projected_plans = storage.read(paths[i] / "plans.json")
            import gzip
            with gzip.open(results / "ledger" / days[i] / "paths.jsonl.gz", "rt", encoding="utf-8") as f:
                actions = {(row["asset"], row["side"], row["quantity"]): row["policies"]
                           for row in map(json.loads, f)}
            for rnd in (1, 2):
                optimized = _scores(block, fits[rnd])
                for arm, (model, _) in fits[rnd].items():
                    old = predictions[i][rnd][arm]
                    actual = research._score_arm(arm, model, block)
                    _same((old,), (actual,))
                    expected_grid, expected_quantiles = _grid(block, old)
                    grid, quantiles = optimized[arm]
                    _same((expected_grid,), (grid,))
                    if expected_quantiles is not None:
                        _same((expected_quantiles,), (quantiles,))
                    if rnd == 1:
                        with np.load(paths[i]/"teachers"/"teachers.npz", allow_pickle=False) as teachers:
                            _same((teachers[arm],), (research._teacher_wait(block, grid),))
                        teacher_checks += 1
                    for j, plan in enumerate(projected_plans):
                        order_id = plan["asset"], plan["side"], plan["quantity"]
                        if order_id in actions:
                            decision = research.replay.trace(
                                SimpleNamespace(schedule=block["schedule"][j]), grid[j])
                            if decision != actions[order_id][f"r{rnd}_{arm}"]["action"]:
                                raise ValueError("T4 acceleration changed an engineering order action")
                            action_checks += 1
    if min(stream_checks, teacher_checks, action_checks) <= 0:
        raise ValueError("T4 execution parity requires actual streamed rows, teachers and order actions")
    acceptance = {"status": "verified_equivalence", "revision": rev,
                  "checked_batches": stream_checks, "checked_teachers": teacher_checks,
                  "checked_order_actions": action_checks, "checked_tabular_fits": parallel_fit_checks,
                  "checked_synthetic_dates": [days[i] for i in indices]}
    path = _acceptance_root(rev)
    storage.publish(path, lambda stage: storage.write(stage / "receipt.json", acceptance))
    if _read_acceptance(rev) != acceptance:
        raise ValueError("T4 execution equivalence receipt changed")
    return {**acceptance, "receipt": str(path / "receipt.json")}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acceptance", "check", "resume"))
    action = parser.parse_args().action
    if action == "acceptance":
        result = _verify_engineering()
    else:
        data = pipeline.LAYOUT.data
        gate = t4_data.preflight(data, pipeline.CUTOFF, historical_replay=True)
        if not gate["ready"]:
            raise ValueError("Admitted T4 data is not ready")
        if action == "check":
            identity, design = _frozen(gate)
            _read_acceptance(_revision())
            training = pipeline.LAYOUT.path("training", "development", "t4", "research", identity)
            results = pipeline.LAYOUT.path("results", "development", "t4", "research", identity)
            days = _admitted_dates(data, gate, design["protocol"])
            history, ledgers, _, _ = _restore(training, results, days)
            result = {"safe_prefix": len(history), "complete_ledgers": len(ledgers),
                      "first_unfinished": days[len(history)] if len(history) < len(days) else None}
        else:
            result = _continue(data, gate)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
