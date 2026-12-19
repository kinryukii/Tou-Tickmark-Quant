"""Registered development runner for T4 execution timing with historical sector effects."""
from argparse import ArgumentParser
from collections import deque
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import gzip
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import pipeline, storage, study, t4_data, t4_fixture, t4_intraday
from . import t4_research as previous
from . import t4_research_replay as replay
from . import t4_research_score as scoring
from . import t4_sector_data as inputs
from . import t4_sector_models as models
from . import t4_sector_report as report
from . import t4_sector_sequence as sequence
from .layout import safe_child
from .resources import JobMeter
from .t4_research_fast_settle import settle_many

DESIGN = "execution-timing-sector-v1"
REFERENCE = "26cd52d7502f0da816cd556ffe7c9aa0476740ccca68046d3f56250246c1a0e9"
DATES = ("2020-02-19", "2025-11-14")
WARMUP = 30
STEP = 20
SHARES = (10, 1_000)
TABULAR = ("ridge_paths", "ridge_delta", "mars", "mars_sector_bias", "mars_sector")
CHALLENGERS = ("sequence_linear", "tcn")
BASELINES = ("immediate", "wait_10m", "capacity", "frozen_108")
MiB = 1024**2
GiB = 1024**3
BUDGET = {"threads": 2, "max_job_commit_bytes": 3 * GiB,
          "min_free_physical_bytes": 512 * MiB, "max_rolling_cache_bytes": 6 * GiB,
          "min_free_disk_bytes": 20 * GiB}
OPTIMIZATIONS = (
    "one daily projection shared across models",
    "bounded uncompressed rolling projection, expired dates evicted",
    "precompute paired labels and share tabular streaming statistics",
    "share sequence expansion between paired linear and TCN branches",
    "evaluate each distinct start once per plan and scenario",
)


def notify(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False), flush=True)


def guard(meter, training):
    state = t4_intraday._resource_guard(BUDGET, meter)
    if "job_peak_commit_bytes" not in state:
        raise RuntimeError("T4 sector training needs measured process-tree memory")
    import shutil

    if shutil.disk_usage(training).free < BUDGET["min_free_disk_bytes"]:
        raise OSError("T4 sector run lacks its registered disk reserve")
    return state


@contextmanager
def single_writer(root):
    root.mkdir(parents=True, exist_ok=True)
    with safe_child(root, "writer.lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            from msvcrt import LK_NBLCK, LK_UNLCK, locking

            locking(lock.fileno(), LK_NBLCK, 1)
            try:
                yield
            finally:
                locking(lock.fileno(), LK_UNLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock

            flock(lock.fileno(), LOCK_EX | LOCK_NB)
            try:
                yield
            finally:
                flock(lock.fileno(), LOCK_UN)


def protocol(gate, sector_gate, engineering):
    dates = (gate["first_decision"], gate["last_decision"]) if engineering else DATES
    if not gate["ready"] or gate["kind"] != ("synthetic" if engineering else "real"):
        raise ValueError("T4 sector research needs the delivery of its registered scope")
    if not (gate["first_decision"] <= dates[0] <= dates[1] <= gate["last_decision"] < gate["cutoff"]):
        raise ValueError("T4 sector dates breach the frozen delivery")
    if not engineering and (gate["delivery_id"] != previous.DELIVERY or
                            gate["evidence_mode"] != "historical_bar_proxy"):
        raise ValueError("T4 sector study is registered on the admitted job 121 delivery")
    return {
        "target": "T4", "version": DESIGN, "phases": [0, 1, 2],
        "plan": "codex://threads/01a23cae-de5d-70a1-acbf-01807df086de",
        "scope": "engineering" if engineering else "development",
        "dates": dates, "cutoff_exclusive": gate["cutoff"], "delivery_id": gate["delivery_id"],
        "sector_membership": sector_gate, "sectors": inputs.SECTORS,
        "independent_test": False, "evidence_mode": gate["evidence_mode"],
        "exposure": "synthetic" if engineering else "previously_exposed_development_job_121",
        "shares": SHARES, "first_minute": 30 if engineering else 60,
        "features": inputs.FEATURES, "clock": "released full minutes only",
        "fold": {"train_sessions": WARMUP, "forward_sessions": STEP,
                 "maturity": "label strictly earlier than first decision in the forward fold"},
        "weight": "per side and head, each order's usable decisions have total weight one",
        "pool": "all point-in-time training members; score the original trade-eligible pool",
        "scores": {"cost": "wait cost minus now cost", "fill": "now fill fraction minus wait fill fraction",
                   "wait": "next minute or deadline, then frozen capacity rule",
                   "trigger": "both expected advantages nonnegative",
                   "missing": "frozen capacity from first missing score"},
        "execution": {"delays": [1, 2], "terminal": "same close", **gate["execution"],
                      "stress_participation_scale": "0.5", "stress_extra_slippage_bps": "5"},
        "baselines": BASELINES, "reference_job": REFERENCE, "tabular": models.MODEL_SPEC,
        "sequence": {**previous.sequence.SEQUENCE_SPEC, "static_scales": sequence.STATIC_SCALE.tolist(),
                     "outputs": ["paired_cost_advantage", "paired_fill_advantage"],
                     "target_scales": sequence.TARGET_SCALE.tolist(), "matched_asof_inputs": True},
        "comparisons": report.COMPARISONS,
        "scoring": scoring.SCORE_PROTOCOL, "resources": BUDGET, "optimizations": OPTIMIZATIONS,
        "source": pipeline._implementation("t4_sector", "t4_sector_data", "t4_sector_models",
                                           "t4_sector_sequence", "t4_sector_report", "t4_intraday_data",
                                           "t4_research_replay", "t4_research_fast_settle", "t4_research_score"),
        "runtime": {p: version(p) for p in ("numpy", "scikit-learn", "pyarrow", "joblib", "torch")},
    }


def _phase_gate(root, gate):
    identity = storage.digest({"stage": "fit", "spec": {"protocol": protocol(gate, None, True)}})
    path = pipeline.LAYOUT.path("analysis", "engineering", "t4", DESIGN, identity, "report.json")
    if not path.is_file():
        raise ValueError("T4 sector production requires engineering acceptance for the current source")
    state = storage.read(path)
    if state["identity"] != identity or not state["acceptance_passed"]:
        raise ValueError("T4 sector engineering acceptance failed")


def _predict(block, bundle):
    plan_ids = block["plan"]
    width = block["schedule"].shape[-1]
    grids = {name: np.full((len(block["asset"]), width), np.nan, dtype=np.float32)
             for name in (*TABULAR, *CHALLENGERS)}
    if not bundle or not len(plan_ids):
        return grids
    sides = block["side"][plan_ids]
    trades = block["trade"][plan_ids]
    for side, pair in enumerate(bundle):
        candidates = np.flatnonzero((sides == side) & trades & (block["minute"] < width - 1))
        for offset in range(0, len(candidates), inputs.CHUNK):
            part = candidates[offset:offset + inputs.CHUNK]
            owners = plan_ids[part]
            x = block["x"][part]
            sectors = block["sector"][owners]
            for name, method in pair["tabular"].items():
                pred = method.predict(x, sectors)
                grids[name][owners, block["minute"][part]] = _flags(pred)
            seq_rows = part[block["anchor"][part] >= 0]
            if len(seq_rows):
                expanded = previous._sequences(block, seq_rows)
                for name, method in pair["sequence"].items():
                    if method is not None:
                        pred = method.predict(block["x"][seq_rows], expanded)
                        grids[name][plan_ids[seq_rows], block["minute"][seq_rows]] = _flags(pred)
    return grids


def _flags(pred):
    pred = np.asarray(pred)
    return np.where(np.isfinite(pred).all(axis=1), np.where((pred >= 0).all(axis=1), 1., -1.), np.nan)


def _fit(folder, history, predict_from, meter, training):
    identity = {"trained_dates": [p.stem for p in history], "predict_from": predict_from.isoformat()}
    payload = []

    def build(stage):
        elapsed = {}
        for side in range(2):
            guard(meter, training)

            def tabular_batches():
                for x, y, w, sector, *_ in inputs.batches(history, side, predict_from=predict_from):
                    yield x, y, w, sector

            def sequence_batches():
                return inputs.batches(history, side, sequence=True, predict_from=predict_from)

            started = perf_counter()
            try:
                tab = models.fit_tabular(tabular_batches, capacity_column=5, remaining_column=2)
            except models.MissingTargets as exc:
                tab = {}
                notify("tabular_unavailable", fold=folder.name, side=side, reason=str(exc))
            elapsed[f"side_{side}_tabular_seconds"] = round(perf_counter() - started, 3)
            guard(meter, training)
            started = perf_counter()
            seq = sequence.fit_pair(sequence_batches)
            elapsed[f"side_{side}_sequence_seconds"] = round(perf_counter() - started, 3)
            payload.append(dict(tabular=tab, sequence=seq))
        joblib.dump(payload, stage / "models.joblib", compress=3)
        previous._manifest(stage, ("models.joblib",), {**identity, "timing": elapsed})

    created = storage.publish(folder, build)
    state = previous._verify(folder, ("models.joblib",))
    if any(state[k] != v for k, v in identity.items()):
        raise ValueError("T4 sector fold receipt does not match the admitted history and clock")
    return (payload if created else joblib.load(folder / "models.joblib")), state, created


def _reference(day):
    path = pipeline.LAYOUT.path("results", "development", "t4", "research", REFERENCE, "ledger", day)
    if not (path / "manifest.json").is_file():
        return {}
    previous._verify(path, ("paths.jsonl.gz", "tail.json"))
    with gzip.open(path / "paths.jsonl.gz", "rb") as rows:
        return {(r["asset"], r["side"], r["quantity"]): r["policies"]
                for r in map(json.loads, rows)}


def _ledger(path, day, plans, block, grids, protocol, fold, *, audit):
    engineering = protocol["scope"] == "engineering"
    old = {} if engineering else previous._frozen_starts(day, "full")
    reference = _reference(day) if audit and not engineering else {}
    eligible_rows = (block["minute"] < block["schedule"].shape[-1] - 1) & (
        np.isfinite(block["labels"][:, :2]) & np.isfinite(block["labels"][:, 2:])).any(axis=1)
    eligible_orders = np.unique(block["plan"][eligible_rows])
    counts = {"trade_plans": 0, "phase_0_baseline_pairs_checked": 0,
              "engine_settlement_pairs_checked": 0, "admitted_plans": len(plans),
              "fit_eligible_plans_at_development_cutoff": len(eligible_orders),
              "fit_eligible_training_only_plans": int((~block["trade"][eligible_orders]).sum()),
              "fit_eligible_unknown_sector_plans": int((block["sector"][eligible_orders] == 0).sum()),
              "paired_label_rows_at_development_cutoff": int(eligible_rows.sum())}
    expected = {"day": day, "fold": fold}
    names = ("paths.jsonl.gz", "coverage.json")

    def build(stage):
        with gzip.open(stage / names[0], "wb", compresslevel=3) as output:
            for i, plan in enumerate(plans):
                if not plan.trade_eligible:
                    continue
                counts["trade_plans"] += 1
                key = plan.asset, plan.side, str(plan.quantity)
                choices = {"immediate": replay.trace(plan, fixed=0),
                           "wait_10m": replay.trace(plan, fixed=min(10, len(plan.schedule) - 1)),
                           "capacity": replay.trace(plan)}
                if key in old:
                    choices["frozen_108"] = replay.trace(plan, fixed=old[key])
                choices.update({name: replay.trace(plan, scores[i]) for name, scores in grids.items()})
                starts = sorted({action["start"] for action in choices.values()})
                # Each economic result is reused by every strategy choosing this instant.
                base = settle_many(plan, starts)
                stress = settle_many(plan, starts, stress=True)
                if audit:
                    for start in starts:
                        if base[start] != replay.settle(plan, start) or stress[start] != replay.settle(plan, start, True):
                            raise ValueError("T4 batched settlement does not match the scalar replay")
                        counts["engine_settlement_pairs_checked"] += 1
                row = {"asset": plan.asset, "side": plan.side, "quantity": str(plan.quantity),
                       "sector": inputs.SECTORS[int(block["sector"][i])], "capacity_group": plan.capacity_group,
                       "policies": {name: {"action": action, "base": base[action["start"]],
                                           "stress": stress[action["start"]]}
                                    for name, action in choices.items()}}
                if key in reference:
                    for name in BASELINES:
                        if name in reference[key]:
                            if row["policies"].get(name) != reference[key][name]:
                                raise ValueError(f"T4 phase 0 replay differs from job 121 on {day}/{name}")
                            counts["phase_0_baseline_pairs_checked"] += 1
                output.write(storage.encode(row) + b"\n")
        storage.write(stage / names[1], counts)
        previous._manifest(stage, names, expected)

    storage.publish(path, build)
    state = previous._verify(path, names)
    if any(state[k] != v for k, v in expected.items()):
        raise ValueError("T4 sector ledger identity mismatch")
    return storage.read(path / names[1])


def _eta(times, sessions, fit_count, done, meter):
    if len(times["project"]) < STEP or not times["fit"]:
        return
    projection_s = float(np.median(np.add(times["project"], times["settle_and_write"])))
    fold_s = float(np.median(times["fit"]))
    # Reporting is a separate one-pass job, estimated conservatively as 15% here.
    remaining = (max(sessions - done, 0) * projection_s + fit_count * fold_s) * 1.15
    notify("eta", done_sessions=done, total_sessions=sessions, remaining_fits=fit_count,
           projection_and_scoring_seconds_per_session=round(projection_s, 3),
           seconds_per_fit=round(fold_s, 3), remaining_hours=round(remaining / 3600, 2),
           resources=meter.snapshot())


def _run(root, gate, sector_gate, engineering):
    spec = protocol(gate, sector_gate, engineering)
    scope = spec["scope"]
    design = {"protocol": spec}
    identity = storage.digest({"stage": "fit", "spec": design})
    training = pipeline.LAYOUT.path("training", scope, "t4", DESIGN, identity)
    results = pipeline.LAYOUT.path("results", scope, "t4", DESIGN, identity)
    analysis = pipeline.LAYOUT.path("analysis", scope, "t4", DESIGN, identity)
    receipt = safe_child(analysis, "report.json")
    meter = JobMeter()
    if receipt.is_file():
        prior = storage.read(receipt)
        if prior["identity"] != identity or not prior["acceptance_passed"]:
            raise ValueError("T4 sector complete report identity mismatch")
        notify("reused", identity=identity, report=receipt.as_posix())
        return
    with single_writer(training), study.track(pipeline._study_scope(scope), "fit", design) as trial:
        notify("registered", identity=identity, attempt=trial.attempt, scope=scope, dates=spec["dates"],
               training=training.as_posix(), results=results.as_posix(), analysis=analysis.as_posix())
        guard(meter, training)
        import torch

        torch.set_num_threads(BUDGET["threads"])
        first, last = spec["dates"]
        days = inputs.admitted_days(root, gate, first, last)
        ledgers = [safe_child(results, "days", d) for d in days]
        prefix = next((i for i, p in enumerate(ledgers) if not (p / "manifest.json").is_file()), len(days))
        start = max(0, prefix - WARMUP - STEP)
        dates = {day: i for i, day in enumerate(days)}
        times = {"project": [], "fit": [], "settle_and_write": []}
        history = deque()
        bundle = None
        active = None
        peak_cache = 0
        timings = {}
        audit_days = set(days[WARMUP:WARMUP + 1]) | {days[-1]}
        lookup = nullcontext(lambda name, _: 1 if name == "SYNA" else 2) if engineering else inputs.SectorLookup(
            root, sector_gate)
        if start < len(days) and prefix < len(days):
            with lookup as lookup_sector, TemporaryDirectory(prefix=".rolling-", dir=training) as cache, \
                    threadpool_limits(limits=BUDGET["threads"]):
                plans_by_day = inputs.iter_days(root, gate, days[start], last, SHARES,
                                                first_minute=spec["first_minute"], include_training_only=True)
                cache = Path(cache)
                projected = 0
                next_read_started = perf_counter()
                for day, plans in plans_by_day:
                    parsed = dates[day]
                    began = next_read_started
                    block = inputs.pack(day, plans, lookup_sector, cutoff=gate["cutoff"])
                    projection_s = perf_counter() - began
                    if parsed >= WARMUP and (parsed - WARMUP) % STEP == 0 and len(history) == WARMUP:
                        location = safe_child(training, "folds", day)
                        clock = str(block["first_at"])
                        stamp = datetime.fromisoformat(clock) if clock else datetime.fromisoformat(day).replace(
                            tzinfo=timezone.utc)
                        before = perf_counter()
                        bundle, state, created = _fit(location, list(history), stamp, meter, training)
                        active = day
                        timings[day] = state["timing"]
                        if created:
                            times["fit"].append(perf_counter() - before)
                        notify("fold_fit" if created else "fold_reused", fold=day,
                               timings=state["timing"], resources=guard(meter, training))
                    if parsed >= prefix:
                        if parsed >= WARMUP and not bundle:
                            raise ValueError("T4 sector resume cannot reconstruct the active fold")
                        before = perf_counter()
                        grids = _predict(block, bundle) if bundle else {}
                        counts = _ledger(ledgers[parsed], day, plans, block, grids, spec, active, audit=day in audit_days)
                        if day in audit_days:
                            notify("replay_audit", day=day, **counts)
                        times["project"].append(projection_s)
                        times["settle_and_write"].append(perf_counter() - before)
                    stash = safe_child(cache, day + ".npz")
                    if len(history) == WARMUP:
                        old = history.popleft()
                        projected -= old.stat().st_size
                        old.unlink()
                    np.savez(stash, **{name: block[name] for name in (
                        "x", "plan", "minute", "side", "sector", "asset_id", "anchor", "seq",
                        "plan_seq", "schedule", "labels", "label_maturity_ns")})
                    history.append(stash)
                    projected += stash.stat().st_size
                    peak_cache = max(projected, peak_cache)
                    if peak_cache > BUDGET["max_rolling_cache_bytes"]:
                        raise OSError("T4 sector rolling projection exceeded its disk budget")
                    if (parsed + 1) % STEP == 0 or parsed + 1 == len(days):
                        state = guard(meter, training)
                        notify("progress", done_sessions=parsed + 1, total_sessions=len(days),
                               rolling_cache_bytes=projected, resources=state)
                    if parsed + 1 == WARMUP + STEP or ((parsed + 1 - WARMUP) % (STEP * 5) == 0 and parsed + 1 > WARMUP):
                        future_folds = sum(i >= parsed + 1 for i in range(WARMUP, len(days), STEP))
                        _eta(times, len(days), future_folds, parsed + 1, meter)
                    del block, plans
                    next_read_started = perf_counter()
        if not all((p / "manifest.json").is_file() for p in ledgers):
            raise ValueError("T4 sector cannot publish a report with missing sessions")
        evaluation = report.evaluate(days, ledgers, WARMUP)
        state = guard(meter, training)
        if engineering and (evaluation["weighted_oof_sessions"] < STEP or not timings):
            raise ValueError("T4 sector engineering did not exercise a complete forward fold")
        body = {"identity": identity, "protocol": spec, "acceptance_passed": True,
                "role": scope, "resources": state, "fold_timings": timings,
                "peak_rolling_cache_bytes": peak_cache,
                "results": results.as_posix(), "evaluation": evaluation}
        storage.publish(analysis, lambda stage: storage.write(stage / "report.json", body))
        trial.result = {"report": receipt.as_posix(), "identity": identity, "resources": state}
        notify("completed", **trial.result)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("acceptance", "train"))
    args = p.parse_args()
    fixture = pipeline.LAYOUT.path("training", "engineering", "fixtures",
                                   "t4-sector-" + storage.file_hash(t4_fixture.__file__)[:16])
    if args.action == "acceptance":
        t4_fixture.write_fixture(fixture)
        gate = t4_data.preflight(fixture, pipeline.CUTOFF)
        _run(fixture, gate, None, True)
    else:
        _phase_gate(fixture, t4_data.preflight(fixture, pipeline.CUTOFF))
        root = pipeline.LAYOUT.data
        gate = t4_data.preflight(root, pipeline.CUTOFF, historical_replay=True)
        sectors = inputs.sector_gate(root, gate["cutoff"], *DATES)
        _run(root, gate, sectors, False)


if __name__ == "__main__":
    main()
