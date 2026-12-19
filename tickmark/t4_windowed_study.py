"""Coverage-prioritized development study of T4 windowed stopping policies."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
from importlib.metadata import version
import json
import shutil
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import pipeline, storage, study, t4_data, t4_fixture, t4_sector, t4_sector_data
from . import t4_research as archived
from . import t4_research_replay as replay
from . import t4_timing as timing
from . import t4_timing_report as evaluation
from . import t4_windowed_coverage as coverage
from . import t4_windowed_data as inputs
from . import t4_windowed_models as policies
from .layout import safe_child
from .resources import JobMeter
from .t4_research_fast_settle import settle_many

DESIGN = "execution-timing-windowed-stopping-v2"
PLAN = "codex://threads/01a24abf-de7d-74b0-b6b3-19e51bfbf810"
HISTORY, STEP, SHARES = t4_sector.WARMUP, t4_sector.STEP, t4_sector.SHARES
LAYOUT = pipeline.LAYOUT
PRIMARY = ("v_mars", "a_mars")
DECISIONS = (("p_mars", "a_mars"), ("v_mars", "p_mars"),
             ("v_mars", "simple_frozen"), ("v_mars", "wait_matched"))
COMPARISONS = (
    *evaluation.FIXED_COMPARISONS, PRIMARY, *DECISIONS, ("v_mars", "v_ridge"),
    *(("v_mars", rule) for rule in evaluation.SIMPLE_RULES),
    *((arm, "v_mars") for arm in policies.ARMS[4:]),
    *((arm, "simple_frozen") for arm in policies.ARMS[4:]),
)
PROJECTION = (*timing.FIELDS, "continuation")
PROJECTION_MEMBERS = tuple(field + ".npy" for field in PROJECTION)
RESULT_MEMBERS = ("paths.jsonl.gz", "coverage.json", "window-coverage.json")
PRICE_SLOT = t4_sector_data.FEATURES.index("side_signed_return_5m_missing")
VOLUME_SLOT = t4_sector_data.FEATURES.index("relative_log_volume_5m_missing")


def protocol(gate, mode):
    first, last, cutoff = gate["first_decision"], gate["last_decision"], gate["cutoff"]
    engineering = mode == "acceptance"
    if not gate["ready"] or gate["kind"] != ("synthetic" if engineering else "real"):
        raise ValueError("T4 needs an admitted delivery for this scope")
    if not first <= last < cutoff <= pipeline.CUTOFF:
        raise ValueError("T4 decision range breaches the frozen delivery")
    if not engineering:
        if gate["delivery_id"] != archived.DELIVERY or gate["evidence_mode"] != "historical_bar_proxy":
            raise ValueError("T4 windowed study requires the existing frozen replay delivery")
        expected = dict(window_minutes=5, fixed_delay_minutes=10, participation=.01,
                        slippage_bps=5, fee_bps=1)
        if any(float(gate["execution"][key]) != value for key, value in expected.items()):
            raise ValueError("T4 replay execution settings differ from the registered baseline")
    return {
        "target": "T4", "design": DESIGN, "plan": PLAN,
        "mode": mode, "scope": "engineering" if engineering else "development",
        "dates": (first, last), "cutoff": cutoff, "delivery_id": gate["delivery_id"],
        "source_clock": gate["evidence_mode"], "independent_test": False,
        "exposed_legacy_development_oof": ("2020-04-01", "2023-08-30"),
        "first_minute": 30 if engineering else 60, "shares": SHARES,
        "execution": gate["execution"], "scenarios": {"base": [1, 1., 0.], "stress": [2, .5, 5.]},
        "selection": {
            "representative": "highest declared asset-session presence over 50 consecutive sessions",
            "full": "every admitted chronological session; rank months by coverage without dropping weak months",
            "observed_rank": "mature cost pair, then five-minute price and volume coverage on trade plans",
        },
        "fold": {
            "warmup_sessions": HISTORY, "refit_sessions": STEP,
            "history": "expanding; same-date orders stay together",
            "scale": "first eligible training fold per direction and layer; freeze for incremental statistics",
            "maturity": "strictly earlier than the first decision in the prediction fold",
            "initial_wait": "as-of historical capacity schedule; later folds use their own frozen continuation",
            "state": "pooled in minutes-to-deadline rather than separately fitted for each minute",
        },
        "arms": policies.ARMS, "optimization_rounds": policies.ROUND_SPECS,
        "comparisons": COMPARISONS, "decision_pairs": DECISIONS,
        "registered_promotion": {"lower_cost_saving_bps": 1., "lower_fill_fraction_delta": -.005},
        "wait_match": evaluation.WAIT_MATCH_SPEC, "simple_control": evaluation.FROZEN_SIMPLE_SPEC,
        "bootstrap": {"sessions_per_block": 5, "replicates": 400, "confidence": .95},
        "resources": t4_sector.BUDGET,
        "implementation": pipeline._implementation(
            "t4_windowed_study", "t4_windowed_models", "t4_windowed_data", "t4_windowed_coverage",
            "t4_timing", "t4_timing_report", "t4_sector_data", "t4_sector_models",
            "t4_intraday_data", "t4_research_replay", "t4_research_fast_settle", "t4_research_score",
        ),
        "runtime": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "pyarrow", "joblib")},
    }


def resolve(spec, identity):
    return tuple(LAYOUT.path(role, spec["scope"], "t4", DESIGN, identity)
                 for role in ("training", "results", "analysis"))


def _fold(path, history, clock, previous, guard):
    expected = {"first_session": history[0].name, "last_session": history[-1].name,
                "training_sessions": len(history), "predict_from": clock.isoformat()}
    built = []

    def write(stage):
        started = perf_counter()
        bundle = policies.fit(history, clock, guard=guard, previous=previous)
        built.append(bundle)
        joblib.dump(bundle, stage / "models.joblib", compress=3)
        archived._manifest(stage, ("models.joblib",), {
            **expected, "seconds": round(perf_counter() - started, 3),
            "fit": policies.fit_receipt(bundle),
        })

    storage.publish(path, write)
    state = archived._verify(path, ("models.joblib",))
    if any(state[key] != value for key, value in expected.items()):
        raise ValueError("T4 saved fold uses a different history or clock")
    return built[0] if built else joblib.load(safe_child(path, "models.joblib")), state


def _project(folder, block, continuation, training):
    order_count, width = block["schedule"].shape
    if continuation.shape != (order_count, width, len(policies.ARMS)):
        raise ValueError("T4 continuation paths do not align with the projected orders")
    rows = np.flatnonzero(np.isfinite(block["outcomes"][:, :, 0]).sum(axis=1) >= 2)

    def write(stage):
        shape = (order_count, width, len(t4_sector_data.FEATURES))
        values = np.ascontiguousarray(block["x"].reshape(shape)[rows].transpose(1, 0, 2))
        np.save(stage / "x.npy", values, allow_pickle=False)
        for field in (*PROJECTION[1:-1], "continuation"):
            source = continuation if field == "continuation" else block[field]
            np.save(stage / (field + ".npy"), source[rows], allow_pickle=False)
        archived._manifest(stage, PROJECTION_MEMBERS,
                           {"day": folder.name, "orders": len(rows), "minutes": width})

    estimated = len(rows) * (width * (4 * len(t4_sector_data.FEATURES) + 50 +
                                      2 * len(policies.ARMS)) + 1) + 16_384
    if not folder.is_dir() and shutil.disk_usage(training).free < timing.MIN_FREE_DISK + estimated:
        raise OSError("T4 next projection would exceed the registered disk reserve")
    storage.publish(folder, write)
    receipt = archived._verify(folder, PROJECTION_MEMBERS)
    if (receipt["day"], receipt["orders"], receipt["minutes"]) != (folder.name, len(rows), width):
        raise ValueError("T4 projection checkpoint does not match this decision date")
    return sum((folder / name).stat().st_size for name in PROJECTION_MEMBERS)


def _counts(day, plans, block, continuation):
    order_count, width = block["schedule"].shape
    shape = order_count, width, len(t4_sector_data.FEATURES)
    features = block["x"].reshape(shape)
    cost_known = np.isfinite(block["outcomes"][:, :, 0])
    waited = continuation[:, :, policies.ARMS.index("v_mars")]
    paired = cost_known & np.take_along_axis(cost_known, waited, axis=1)
    paired &= waited > np.arange(width)
    mature_rows = paired.sum(axis=1)
    price = (features[:, :, PRICE_SLOT] == 0).any(axis=1)
    volume = ((features[:, :, PRICE_SLOT] == 0) & (features[:, :, VOLUME_SLOT] == 0)).any(axis=1)
    totals, strata, missing = Counter(), defaultdict(Counter), Counter()
    totals["all_plans"] = order_count
    totals["fit_mature_pair_rows"] = int(mature_rows.sum())
    for i, plan in enumerate(plans):
        if not plan.trade_eligible:
            continue
        one = {
            "trade_plans": 1, "eligible_5m_price_plans": int(price[i]),
            "eligible_5m_volume_plans": int(volume[i]),
            "mature_pair_plans": int(mature_rows[i] > 0), "mature_pair_rows": int(mature_rows[i]),
        }
        totals.update(one)
        strata[f"{plan.side}_{plan.quantity}"].update(one)
        if not plan._valid.any():
            missing["no_admitted_minutes"] += 1
        if not price[i]:
            missing["no_causal_5m_price_window"] += 1
        if not volume[i]:
            missing["no_causal_5m_price_and_volume_reference"] += 1
        if not mature_rows[i]:
            missing["no_mature_cost_pair"] += 1
    return {"day": day, **totals, "strata": dict(strata), "missing": dict(missing)}


def _size(plan):
    ratio, zero = timing.arrival_size(plan)
    return float("inf") if zero else ratio


def _ledger(folder, day, plans, active, matcher, counts, fold, audit):
    def write(stage):
        checked = 0
        with gzip.open(stage / "paths.jsonl.gz", "wb", compresslevel=3) as output:
            for i, plan in enumerate(plans):
                if not plan.trade_eligible:
                    continue
                deadline = len(plan.schedule) - 1
                quantity = str(plan.quantity)
                choices = {
                    "immediate": replay.trace(plan, fixed=0),
                    "wait_10m": replay.trace(plan, fixed=min(10, deadline)),
                    "deadline": replay.trace(plan, fixed=deadline),
                    "capacity": replay.trace(plan),
                    **{name: values[i] for name, values in active.items()},
                }
                relative_size = _size(plan)
                if active:
                    choices["wait_matched"] = matcher.choose(
                        day, plan.asset, plan.side, relative_size, deadline, choices["capacity"]["start"],
                        quantity=quantity)
                    matcher.observe(day, plan.side, relative_size, deadline, choices["v_mars"]["start"])
                starts = sorted({action["start"] for action in choices.values()})
                base = settle_many(plan, starts)
                stress = settle_many(plan, starts, stress=True)
                for start in starts:
                    if audit:
                        if base[start] != replay.settle(plan, start) or stress[start] != replay.settle(plan, start, True):
                            raise ValueError("T4 windowed batched settlement differs from the scalar contract")
                        checked += 1
                    base[start].update(timing._component_cost(plan, start, base[start]))
                    stress[start].update(timing._component_cost(plan, start, stress[start]))
                row = {
                    "asset": plan.asset, "side": plan.side, "quantity": quantity, "deadline": deadline,
                    "arrival_relative_size": None if relative_size == float("inf") else relative_size,
                    "arrival_capacity_zero": relative_size == float("inf"),
                    "reference_evidence": plan.reference is not None, "terminal_evidence": timing._end_mark(plan),
                    "policies": {name: {"action": action, "base": base[action["start"]],
                                        "stress": stress[action["start"]]} for name, action in choices.items()},
                }
                if active and hasattr(plan, "legacy_realtime_ready"):
                    start = choices["v_mars"]["start"]
                    row["legacy_input_supported_at_v_start"] = bool(plan.legacy_realtime_ready[start])
                output.write(storage.encode(row) + b"\n")
        storage.write(stage / "coverage.json", {"trade_plans": counts.get("trade_plans", 0), "scalar_checks": checked})
        storage.write(stage / "window-coverage.json", counts)
        archived._manifest(stage, RESULT_MEMBERS, {"day": day, "fold": fold})

    if not storage.publish(folder, write):
        raise ValueError("T4 result session already exists outside the verified resume prefix")
    receipt = archived._verify(folder, RESULT_MEMBERS)
    if (receipt["day"], receipt["fold"]) != (day, fold):
        raise ValueError("T4 result checkpoint does not match this session")


def _restore_matcher(matcher, day, folder):
    with gzip.open(safe_child(folder, "paths.jsonl.gz"), "rb") as rows:
        for row in map(json.loads, rows):
            choice = row["policies"].get("v_mars")
            if choice is not None:
                ratio = float("inf") if row["arrival_capacity_zero"] else row["arrival_relative_size"]
                matcher.observe(day, row["side"], ratio, row["deadline"], choice["action"]["start"])


def _run_days(root, gate, spec, days, training, results, guard):
    folders = [safe_child(results, "days", day) for day in days]
    projection = [safe_child(training, "projection", day) for day in days]
    prefix = next((i for i, path in enumerate(folders) if not (path / "manifest.json").is_file()), len(days))
    if any((path / "manifest.json").is_file() for path in folders[prefix:]):
        raise ValueError("T4 cannot resume a noncontiguous chronological ledger")
    matcher = evaluation.WaitMatch()
    block_bytes = 0
    fitted = {}
    for i, day in enumerate(days[:prefix]):
        state = archived._verify(folders[i], RESULT_MEMBERS)
        if state["day"] != day:
            raise ValueError("T4 cannot resume a replay from a different decision session")
        stats = archived._verify(projection[i], PROJECTION_MEMBERS)
        if stats["day"] != day:
            raise ValueError("T4 cannot resume from a differently dated projection")
        block_bytes += sum((projection[i] / file).stat().st_size for file in PROJECTION_MEMBERS)
        if i >= HISTORY:
            _restore_matcher(matcher, day, folders[i])

    bundle = None
    fold = None
    for i in range(HISTORY, prefix, STEP):
        fold = days[i]
        path = safe_child(training, "folds", fold)
        fitted[fold] = archived._verify(path, ("models.joblib",))
    if fold is not None:
        bundle = joblib.load(safe_child(training, "folds", fold, "models.joblib"))

    if prefix < len(days):
        stream = inputs.iter_days(root, gate, days[prefix], days[-1], SHARES, first_minute=spec["first_minute"])
        seen = prefix
        for i, (day, plans) in enumerate(stream, prefix):
            if i >= len(days) or day != days[i]:
                raise ValueError("T4 loader diverged from the admitted trading calendar")
            block = timing.project(day, plans, gate["cutoff"])
            if i >= HISTORY and (i - HISTORY) % STEP == 0:
                fold = day
                clock = min((plan.first_at for plan in plans),
                            default=datetime.fromisoformat(day).replace(tzinfo=timezone.utc))
                timing.notify("windowed_fold_fitting", fold=fold, training_sessions=i)
                bundle, fitted[fold] = _fold(
                    safe_child(training, "folds", fold), projection[:i], clock, bundle, guard)
                timing.notify("windowed_fold_fitted", fold=fold, seconds=fitted[fold]["seconds"])
            active, continuation = policies.replay(block, bundle)
            if bundle is None:
                active = {}
            counts = _counts(day, plans, block, continuation)
            block_bytes += _project(projection[i], block, continuation, training)
            _ledger(folders[i], day, plans, active, matcher, counts, fold, i in (0, HISTORY, len(days) - 1))
            seen = i + 1
            if seen % 10 == 0 or seen == len(days):
                timing.notify("windowed_progress", done_sessions=seen, total_sessions=len(days), day=day,
                              projection_bytes=block_bytes, **guard())
        if seen != len(days):
            raise ValueError("T4 replay ended before its last admitted trading session")
    return folders, fitted, block_bytes


def run(root, gate, mode, prerequisite=None):
    spec = protocol(gate, mode)
    registration = {"protocol": spec}
    identity = storage.digest({"stage": "fit", "spec": registration})
    training, results, analysis = resolve(spec, identity)
    output = safe_child(analysis, "report.json")
    if output.is_file():
        state = storage.read(output)
        if state["identity"] != identity or state["mode"] != mode:
            raise ValueError("T4 completed receipt does not match this job")
        timing.notify("windowed_reused", identity=identity, mode=mode, report=output.as_posix())
        return output
    if mode in ("pilot", "train") and prerequisite is None:
        raise ValueError("T4 windowed study requires its current-version prerequisite")
    if prerequisite is not None:
        expected_mode = "acceptance" if mode == "pilot" else "pilot"
        last = storage.read(prerequisite)
        if (last["mode"] != expected_mode or
                last["protocol"]["implementation"] != spec["implementation"] or
                last["oof_sessions"] < STEP or not last["fitted_folds"]):
            raise ValueError("T4 prerequisite fails the current-version representative-fold check")
        if mode == "train" and last["protocol"]["delivery_id"] != gate["delivery_id"]:
            raise ValueError("T4 pilot did not measure the requested historical delivery")

    meter = JobMeter()
    with t4_sector.single_writer(training), study.track(pipeline._study_scope(spec["scope"]), "fit", registration) as trial:
        timing.notify("windowed_registered", mode=mode, identity=identity, attempt=trial.attempt,
                      dates=spec["dates"], training=training.as_posix(), results=results.as_posix(),
                      analysis=analysis.as_posix())
        guard = lambda: timing.fit_guard(meter, training)
        guard()
        start = perf_counter()
        all_days = t4_sector_data.admitted_days(root, gate, *spec["dates"])
        manifest, *_ = t4_data._delivery(root, gate["cutoff"], historical_replay=mode != "acceptance")
        ranked = coverage.rank_manifest_months(manifest, all_days)
        representative = None
        days = all_days
        if mode == "pilot":
            representative = coverage.rank_representative_window(manifest, all_days, sessions=HISTORY + STEP)
            days = tuple(day for day in all_days if representative["first"] <= day <= representative["last"])
        if len(days) < HISTORY + STEP:
            raise ValueError("T4 windowed study needs a complete forward fold")
        timing.notify("windowed_window_selected", mode=mode, first=days[0], last=days[-1],
                      sessions=len(days), representative=representative, highest_presence=ranked[:3])
        with threadpool_limits(limits=t4_sector.BUDGET["threads"]):
            folders, fitted, block_bytes = _run_days(root, gate, spec, days, training, results, guard)
        observed = coverage.summarize_daily_coverage(
            storage.read(safe_child(folder, "window-coverage.json")) for folder in folders)
        scores = evaluation.evaluate(
            days, folders, HISTORY, forward_sessions=STEP, comparisons=COMPARISONS,
            decision_pairs=DECISIONS, primary_pair=PRIMARY, audit_members=RESULT_MEMBERS)
        state = {
            "identity": identity, "attempt": trial.attempt, "mode": mode, "protocol": spec,
            "selected_dates": (days[0], days[-1]), "processed_sessions": len(days),
            "oof_sessions": len(days) - HISTORY, "fitted_folds": fitted,
            "ranked_manifest_months": ranked, "representative": representative, "observed_coverage": observed,
            "evaluation": scores, "projection_bytes": block_bytes, "resources": guard(),
            "seconds": round(perf_counter() - start, 3), "results": results.as_posix(),
        }
        storage.publish(analysis, lambda stage: storage.write(safe_child(stage, "report.json"), state))
        trial.result = {"identity": identity, "mode": mode, "report": output.as_posix(),
                        "folds": len(fitted), "elapsed_seconds": state["seconds"]}
        timing.notify("windowed_completed", **trial.result)
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acceptance", "pilot", "train"))
    action = parser.parse_args().action
    fixture = LAYOUT.path("training", "engineering", "fixtures",
                          "t4-windowed-" + storage.file_hash(t4_fixture.__file__)[:16])
    t4_fixture.write_fixture(fixture)
    gate = t4_data.preflight(fixture, pipeline.CUTOFF)
    engineering = run(fixture, gate, "acceptance")
    if action == "acceptance":
        return
    root = LAYOUT.data
    gate = t4_data.preflight(root, pipeline.CUTOFF, historical_replay=True)
    pilot = run(root, gate, "pilot", prerequisite=engineering)
    if action == "train":
        run(root, gate, "train", prerequisite=pilot)


if __name__ == "__main__":
    main()
