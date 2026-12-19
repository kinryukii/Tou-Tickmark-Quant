"""Versioned T4 execution timing research with causal, method-specific continuation."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import json

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import pipeline, storage, study, t4_data, t4_fixture, t4_intraday as previous
from . import t4_intraday_data as inputs
from . import t4_research_replay as replay
from . import t4_research_models as tabular
from . import t4_research_sequence as sequence
from . import t4_research_score
from .layout import safe_child
from .resources import JobMeter

DELIVERY = "14d9ac892f98231bb106c8b278ed541814a986b5946f06606f293a2041229339"
PILOT = ("2025-07-01", "2025-10-31")
OLD_RUNS = {
    "legacy_two_action": "775d40f4ed1fafc3a5ee25b6c82d01137cb8d7fc943e9e8e35fdd72d57e1d12a",
    "104": "1110d234710510afef5dad59e8c94899b07327e0c62d9294dc76f5eb3b6c12f0",
    "108": "61b9b898f0f1bc1ef9916b50632a3790163d5035b8a2b51bfc39bc3280e9f81d",
}
ARMS = ("ridge", "hist_gbdt", "fusion", "gam", "str", "str_ablation", "extra_trees",
        "mixed_ridge", "quantile", "tail_history", "tcn", "sequence_linear")
SEQUENCE_ARMS = frozenset(("tcn", "sequence_linear"))
PAIRED = {"str": "str_ablation", "extra_trees": "hist_gbdt", "mixed_ridge": "ridge",
          "quantile": "tail_history", "tcn": "sequence_linear"}
BASELINES = ("immediate", "wait_10m", "capacity", "frozen_108")
SIDES = ("buy", "sell")
CHUNK = 8192
QUANTILE_THRESHOLD = 1.0


def _protocol(gate, mode):
    first, last = PILOT if mode == "pilot" else (gate["first_decision"], gate["last_decision"])
    return {
        "target": "T4", "version": "execution-timing-plan-v1", "mode": mode,
        "design": "codex://threads/01a23cae-de5d-70a1-acbf-01807df086de",
        "delivery_id": gate["delivery_id"], "cutoff_exclusive": gate["cutoff"],
        "dates": [first, last], "evidence_mode": gate["evidence_mode"],
        "independent_test": False, "exposure": "prior_104_108_development",
        "orders": {"quantities": [10, 1000], "earliest_minute": 30 if mode == "engineering" else 60,
                   "deadline": "reserve fixed window and both execution-delay scenarios",
                   "sides": list(SIDES), "fit_pool": "all admitted PIT training members",
                   "score_pool": "trade eligible PIT plans", "fit_grid_minutes": 1,
                   "capacity": "wide, tight, unknown; wide buy subgroup already exposed"},
        "costs": {**gate["execution"], "common_terminal": "session_close",
                  "normal_delay_min": inputs.NORMAL_DELAY, "stress_delay_min": inputs.STRESS_DELAY,
                  "stress_participation_scale": str(inputs.STRESS_RATE_MULTIPLIER),
                  "stress_extra_slippage_bps": str(inputs.STRESS_EXTRA_SLIPPAGE_BPS)},
        "targets": ["now_cost_bps", "now_fill_fraction", "wait_cost_bps", "wait_fill_fraction"],
        "rounds": {"first": "wait at least one minute then use remaining capacity schedule",
                   "second": "wait at least one minute then use the same arm's earlier-date first-round policy",
                   "feature_or_forecast_gap": "first missing decision adopts remaining capacity schedule",
                   "deadline": "attempt execute", "mean_trigger": "now cost and fill weakly dominate waiting",
                   "tail_overlay": "q90 additional waiting cost >= 1 bp and expected fill no worse"},
        "fold": {"warmup_sessions": 30, "fit_sessions": 30, "teacher_fit_sessions": 20, "oof_sessions": 20},
        "arms": list(ARMS), "paired_candidates": PAIRED, "baseline_controls": list(BASELINES),
        "parameters": {"tabular": tabular.MODEL_PROTOCOL, "sequence": sequence.SEQUENCE_SPEC,
                       "fusion_fixed_weights": [0.5, 0.5]},
        "assessment": {"minimum_net_saving_bps": 1, "max_fill_fraction_drop": 0.005,
                       "block_sessions": 5, "bootstrap_draws": 400, "candidate_family": 5,
                       "tail_metric": "worst_decile_cost_bps", "score_spec": t4_research_score.SCORE_PROTOCOL},
        "resource": {"threads": 2, "sequence_chunk_rows": CHUNK, "min_free_physical_bytes": 512 * 1024**2,
                     "max_job_commit_bytes": 5 * 1024**3},
        "frozen_development_references": OLD_RUNS,
        "implementation": pipeline._implementation("t4_research", "t4_research_replay",
                                                    "t4_research_models", "t4_research_sequence",
                                                    "t4_research_score", "t4_intraday",
                                                    "t4_intraday_data", "t4_samples", "account", "minutes"),
        "runtime": {n: version(n) for n in ("numpy", "scikit-learn", "pyarrow", "joblib", "torch")},
    }


def _asset_id(name):
    return int.from_bytes(sha256(name.encode("ascii")).digest()[:8], "little") >> 1


def _pack(plans):
    features = []
    row_plan = []
    offsets = []
    anchors = []
    raw = []
    raw_index = {}
    meta = []
    schedules = []
    economic = []
    side_ids = []
    for i, plan in enumerate(plans):
        observed = np.flatnonzero(np.isfinite(plan.realtime).all(axis=1))
        x = plan.realtime[observed].astype(np.float32)
        features.append(x)
        row_plan.extend([i] * len(observed))
        offsets.extend(observed)
        if plan.asset not in raw_index:
            source, anchor = sequence.sequence_projection(plan)
            raw_index[plan.asset] = (len(raw), anchor)
            raw.append(source)
        pos, anchor = raw_index[plan.asset]
        anchors.extend(anchor[observed])
        schedules.append(plan.schedule)
        grid = replay.paths(plan, np.arange(len(plan.schedule)))
        if plan.maturity is not None and plan.maturity.date().isoformat() > plan.day:
            # Existing delivery's fixed release clocks mature within the same UTC day.
            # Keep decision history and prevent an older-date batch from accessing a later label.
            grid[:, 0:3] = np.nan
        economic.append(grid)
        side_ids.append(SIDES.index(plan.side))
        meta.append({"asset": plan.asset, "side": plan.side, "quantity": str(plan.quantity),
                     "capacity_group": plan.capacity_group, "trade_eligible": plan.trade_eligible,
                     "sequence_source": pos})
    n_features = len(inputs.REALTIME_FEATURES)
    return ({
        "x": np.concatenate(features) if features else np.empty((0, n_features), dtype=np.float32),
        "plan": np.asarray(row_plan, dtype=np.int32),
        "minute": np.asarray(offsets, dtype=np.int16),
        "anchor": np.asarray(anchors, dtype=np.int16),
        "seq": np.asarray(raw, dtype=np.float64),
        "plan_assets": np.asarray([_asset_id(p["asset"]) for p in meta], dtype=np.int64),
        "plan_seq": np.asarray([p["sequence_source"] for p in meta], dtype=np.int32),
        "side": np.asarray(side_ids, dtype=np.int8),
        "trade": np.asarray([p["trade_eligible"] for p in meta], dtype=bool),
        "schedule": np.asarray(schedules, dtype=np.int16),
        "outcomes": np.asarray(economic, dtype=np.float64),
    }, meta)


def _verify(path, filenames):
    state = storage.read(path / "manifest.json")
    for name in filenames:
        if storage.file_hash(path / name) != state["sha256"][name]:
            raise ValueError(f"T4 checksum mismatch in {path.name}/{name}")
    return state


def _manifest(stage, names, fields):
    storage.write(stage / "manifest.json", {**fields, "sha256": {name: storage.file_hash(stage / name)
                                                               for name in names}})


def _projection(path, day, plans):
    def build(stage):
        payload, meta = _pack(plans)
        np.savez_compressed(stage / "block.npz", **payload)
        storage.write(stage / "plans.json", meta)
        _manifest(stage, ("block.npz", "plans.json"), {"day": day})
    storage.publish(path, build)
    if _verify(path, ("block.npz", "plans.json"))["day"] != day:
        raise ValueError("T4 feature projection date mismatch")
    with np.load(path / "block.npz", allow_pickle=False) as payload:
        return {name: payload[name] for name in payload.files}


def _score_arm(arm, paired_models, block):
    n = len(block["x"])
    values = np.full((n, 5 if arm in ("quantile", "tail_history") else 4), np.nan)
    selected = block["side"][block["plan"]]
    for side_id, model in enumerate(paired_models):
        rows = np.flatnonzero(selected == side_id)
        if arm in SEQUENCE_ARMS:
            rows = rows[block["anchor"][rows] >= 0]
        for start in range(0, len(rows), CHUNK):
            part = rows[start:start + CHUNK]
            x = block["x"][part]
            owners = block["plan"][part]
            asset = block["plan_assets"][owners]
            if arm in SEQUENCE_ARMS:
                seq = _sequences(block, part)
                pred = model.predict(x, asset, seq)
            elif arm == "fusion":
                pred = 0.5 * (model[0].predict(x, asset) + model[1].predict(x, asset))
            else:
                pred = model.predict(x, asset)
            values[part] = pred
    return values


def _sequences(block, rows):
    owners = block["plan"][rows]
    sources = block["plan_seq"][owners]
    result = np.empty((len(rows), 30, 5), dtype=np.float32)
    for source in np.unique(sources):
        at = sources == source
        result[at] = sequence.expand_sequence(block["seq"][source], block["anchor"][rows[at]])
    return result


def _trigger(prediction):
    cost_now, fill_now, cost_wait, fill_wait = prediction[:, :4].T
    fill_diff = np.clip(fill_now, 0, 1) - np.clip(fill_wait, 0, 1)
    ready = np.isfinite(prediction).all(axis=1)
    start = (cost_now <= cost_wait) & (fill_diff >= -1e-12)
    if prediction.shape[1] == 5:
        start |= (prediction[:, 4] >= QUANTILE_THRESHOLD) & (fill_diff >= -1e-12)
    return np.where(ready, np.where(start, 1.0, -1.0), np.nan)


def _score_grid(arm, models, block):
    prediction = _score_arm(arm, models, block)
    grid = np.full(block["schedule"].shape, np.nan)
    if len(prediction):
        grid[block["plan"], block["minute"]] = _trigger(prediction)
    return grid, prediction[:, 4] if prediction.shape[1] == 5 else None


def _teacher_wait(block, grid):
    waits = np.empty(len(block["x"]), dtype=np.int16)
    start = 0
    for i, schedule in enumerate(block["schedule"]):
        stop = np.searchsorted(block["plan"], i + 1, side="left")
        if start < stop:
            values = grid[i]
            actions = previous.teacher_paths(values >= 0, schedule, np.isfinite(values))
            waits[start:stop] = actions[block["minute"][start:stop]]
        start = stop
    return waits


def _targets(block, rows, waits):
    plan, minute = block["plan"][rows], block["minute"][rows]
    now = block["outcomes"][plan, minute]
    later = block["outcomes"][plan, waits]
    return np.column_stack((now[:, 0], np.where(now[:, 2] == 1, now[:, 1], np.nan),
                            later[:, 0], np.where(later[:, 2] == 1, later[:, 1], np.nan)))


def _sample_rows(block, arm, side):
    valid = (block["side"][block["plan"]] == side)
    deadline = block["schedule"].shape[-1] - 1
    valid &= block["minute"] < deadline
    if arm in SEQUENCE_ARMS:
        valid &= block["anchor"] >= 0
    return np.flatnonzero(valid)


def _batches(paths, arm, side, round_number, *, feature_data=True):
    for path in paths:
        with np.load(path / "block.npz", allow_pickle=False) as payload:
            # Only the sequence arms decode the per-asset sequence representation.
            block = {name: payload[name] for name in payload.files if name != "seq" or (feature_data and arm in SEQUENCE_ARMS)}
        if not len(block["x"]):
            continue
        rows = _sample_rows(block, arm, side)
        which = block["plan"][rows]
        if round_number == 1:
            waits = block["schedule"][which, block["minute"][rows] + 1]
        else:
            if not (path / "teachers" / "teachers.npz").is_file():
                continue
            with np.load(path / "teachers" / "teachers.npz", allow_pickle=False) as teachers:
                if arm not in teachers:
                    continue
                waits = teachers[arm][rows]
        for offset in range(0, len(rows), CHUNK):
            part = rows[offset:offset + CHUNK]
            y = _targets(block, part, waits[offset:offset + CHUNK])
            keep = np.isfinite(y).any(axis=1)
            if not keep.any():
                continue
            part = part[keep]
            prefix = block["x"][part], y[keep], block["plan_assets"][block["plan"][part]]
            yield (*prefix, _sequences(block, part)) if feature_data and arm in SEQUENCE_ARMS else prefix


def _fit(folder, paths, arm, round_number, predict_from, meter, budget, *, verbose):
    identity = {"arm": arm, "round": round_number, "train_sessions": [path.name for path in paths],
                "predict_from": predict_from}
    if not paths:
        return None

    def build(stage):
        models, counts = [], {}
        for side, name in enumerate(SIDES):
            previous._resource_guard(budget, meter)
            def batches():
                return _batches(paths, arm, side, round_number)

            # Scan target support without decoding sequence windows.
            totals = np.zeros(4, dtype=np.int64)
            for batch in _batches(paths, arm, side, round_number, feature_data=False):
                totals += np.isfinite(batch[1]).sum(axis=0)
            if not totals.all():
                missing = [f"{name}:head_{i}" for i in np.flatnonzero(totals == 0)]
                raise tabular.MissingTargets(missing)
            if arm in SEQUENCE_ARMS:
                model = sequence.fit_sequence(arm, batches)
            elif arm == "fusion":
                model = tabular.fit_tabular("ridge", batches), tabular.fit_tabular("hist_gbdt", batches)
            else:
                model = tabular.fit_tabular(arm, batches)
            models.append(model)
            counts[name] = totals.tolist()
        joblib.dump(tuple(models), stage / "models.joblib", compress=3)
        _manifest(stage, ("models.joblib",), {**identity, "fit_heads": counts})
    try:
        created = storage.publish(folder, build)
    except tabular.MissingTargets as exc:
        if verbose:
            print(json.dumps({"event": "fold_unavailable", "arm": arm, "round": round_number,
                              "predict_from": predict_from, "detail": str(exc)}), flush=True)
        return None
    state = _verify(folder, ("models.joblib",))
    if any(state[k] != v for k, v in identity.items()):
        raise ValueError("T4 fold identity mismatch")
    if verbose:
        print(json.dumps({"event": "fit" if created else "reuse", "arm": arm, "round": round_number,
                          "predict_from": predict_from, "fit_heads": state["fit_heads"]}), flush=True)
    return joblib.load(folder / "models.joblib"), state


def _model_fingerprint(state):
    return next(iter(state["sha256"].values()))


def _fusion_from_pair(folder, pair, history, predict_from, *, verbose):
    if any(name not in pair for name in ("ridge", "hist_gbdt")):
        return None
    pairs = [pair[name] for name in ("ridge", "hist_gbdt")]
    dates = [path.name for path in history]
    if any(s["train_sessions"] != dates or s["predict_from"] != predict_from for _, s in pairs):
        return None
    counts = pairs[0][1]["fit_heads"]
    if counts != pairs[1][1]["fit_heads"]:
        raise ValueError("T4 fusion inputs must have identical fitting support")
    aliases = {name: _model_fingerprint(pair[name][1]) for name in ("ridge", "hist_gbdt")}
    identity = {"arm": "fusion", "round": 1, "train_sessions": dates, "predict_from": predict_from,
                "fit_heads": counts}

    def build(stage):
        storage.write(stage / "components.json", aliases)
        _manifest(stage, ("components.json",), identity)

    created = storage.publish(folder, build)
    meta = _verify(folder, ("components.json",))
    if any(meta[k] != v for k, v in identity.items()) or storage.read(folder / "components.json") != aliases:
        raise ValueError("T4 shared first-round fusion verifies different base fits")
    if verbose:
        print(json.dumps({"event": "fit_reference" if created else "reuse", "arm": "fusion",
                          "round": 1, "predict_from": predict_from, "fit_heads": counts}), flush=True)
    return tuple(zip(*(m for m, _ in pairs))), meta


def _frozen_starts(day, mode):
    if mode == "engineering":
        return {}
    folder = pipeline.LAYOUT.path("results", "development", "t4", "intraday", OLD_RUNS["108"], day)
    if not (folder / "manifest.json").is_file():
        return {}
    state = storage.read(folder / "manifest.json")
    if storage.file_hash(folder / "paths.jsonl") != state["sha256"]:
        raise ValueError("Frozen 108 plan ledger checksum mismatch")
    result = {}
    for row in storage.read_lines(folder / "paths.jsonl"):
        start = row.get("chosen_minute_offset", {}).get("r2_realtime")
        if start is not None:
            result[(row["asset"], row["side"], row["quantity"])] = int(start)
    return result


def _write_teachers(path, day, block, forecasts, methods):
    if not forecasts:
        return
    target = safe_child(path, "teachers")
    fits = {arm: _model_fingerprint(methods[arm][1]) for arm in forecasts}
    for arm in forecasts:
        state = methods[arm][1]
        if not max(state["train_sessions"]) < state["predict_from"] <= day:
            raise ValueError("T4 continuation teacher violates the earlier-session contract")

    def build(stage):
        np.savez_compressed(stage / "teachers.npz", **{
            arm: _teacher_wait(block, values[0]) for arm, values in forecasts.items()
        })
        _manifest(stage, ("teachers.npz",), {"day": day, "fits": fits})
    storage.publish(target, build)
    actual = _verify(target, ("teachers.npz",))
    if actual["day"] != day or actual["fits"] != fits:
        raise ValueError("T4 continuation cache points to a different teacher")


def _calibration(block, forecast, stage, path=None):
    res = {}
    for arm in ("quantile", "tail_history"):
        if arm not in forecast:
            continue
        quantile = forecast[arm][1]
        rows = np.flatnonzero(np.isfinite(quantile) & block["trade"][block["plan"]]
                              & (block["minute"] < block["schedule"].shape[-1] - 1))
        if not len(rows):
            continue
        if stage == 1:
            wait = block["schedule"][block["plan"][rows], block["minute"][rows] + 1]
        else:
            if not (path / "teachers" / "teachers.npz").is_file():
                continue
            with np.load(path / "teachers" / "teachers.npz", allow_pickle=False) as p:
                if arm not in p:
                    continue
                wait = p[arm][rows]
        values = _targets(block, rows, wait)
        err = values[:, 2] - values[:, 0] - quantile[rows]
        for side_id, side in enumerate(SIDES):
            error = err[np.isfinite(err) & (block["side"][block["plan"][rows]] == side_id)]
            if len(error):
                key = f"r{stage}_{arm}_{side}"
                res[key] = [len(error), int((error <= 0).sum()),
                            float(np.maximum(0.9 * error, -0.1 * error).sum())]
    return res


def _record_day(path, day, plans, forecasts, mode, calibration):
    import gzip

    def build(stage):
        frozen = _frozen_starts(day, mode)
        with gzip.open(stage / "paths.jsonl.gz", "wb", compresslevel=3) as output:
            for i, plan in enumerate(plans):
                if not plan.trade_eligible:
                    continue
                choices = {"immediate": replay.trace(plan, fixed=0),
                           "wait_10m": replay.trace(plan, fixed=min(10, len(plan.schedule) - 1)),
                           "capacity": replay.trace(plan)}
                key = plan.asset, plan.side, str(plan.quantity)
                if key in frozen:
                    choices["frozen_108"] = replay.trace(plan, fixed=frozen[key])
                choices.update({name: replay.trace(plan, scores[i]) for name, scores in forecasts.items()})
                starts = set(action["start"] for action in choices.values())
                settled = {start: {"base": replay.settle(plan, start),
                                   "stress": replay.settle(plan, start, stress=True)} for start in starts}
                row = {"asset": plan.asset, "side": plan.side,
                       "quantity": str(plan.quantity), "capacity_group": plan.capacity_group,
                       "policies": {name: {"action": action, **settled[action["start"]]}
                                    for name, action in choices.items()}}
                output.write(storage.encode(row) + b"\n")
        storage.write(stage / "tail.json", calibration)
        _manifest(stage, ("paths.jsonl.gz", "tail.json"),
                  {"day": day, "trade_plans": sum(plan.trade_eligible for plan in plans),
                   "forecasts": sorted(forecasts)})
    storage.publish(path, build)
    state = _verify(path, ("paths.jsonl.gz", "tail.json"))
    if (state["day"] != day or state["forecasts"] != sorted(forecasts)
            or state["trade_plans"] != sum(plan.trade_eligible for plan in plans)):
        raise ValueError("T4 plan ledger identity mismatch")
    return state


def _comparisons():
    hold = []
    for r in ("r1_", "r2_"):
        hold.extend((r + name, r + comparator) for name, comparator in PAIRED.items())
        hold.append((r + "hist_gbdt", r + "ridge"))
        hold.extend((r + name, baseline) for name in ARMS for baseline in BASELINES)
    hold.extend(("r2_" + name, "r1_" + name) for name in ARMS)
    return hold


def _report(ledgers, calendar):
    import gzip

    mixed = defaultdict(lambda: [0, 0.0])

    def rows():
        for path in ledgers:
            with gzip.open(path / "paths.jsonl.gz", "rb") as source:
                for line in source:
                    row = json.loads(line)
                    policies = row["policies"]
                    if "r2_mixed_ridge" in policies and "r2_ridge" in policies:
                        direct = policies["r2_ridge"]["base"]["cost_bps"]
                        adjusted = policies["r2_mixed_ridge"]["base"]["cost_bps"]
                        if direct is not None and adjusted is not None:
                            totals = mixed[(row["side"], row["asset"])]
                            totals[0] += 1
                            totals[1] += direct - adjusted
                    yield path.name, row

    calibration = defaultdict(lambda: np.zeros(3))
    for path in ledgers:
        for key, values in storage.read(path / "tail.json").items():
            calibration[key] += values
    family = [("r2_" + name, "r2_" + baseline) for name, baseline in PAIRED.items()]
    statistics = t4_research_score.summarize(rows, _comparisons(), exchange_days=calendar, family_five=family)
    for summary in statistics["paired"]:
        saving, fill = summary["joint_cost_saving_bps"], summary["joint_fill_fraction_change"]
        summary["meets_point_thresholds"] = (None if saving is None or fill is None
                                             else saving >= 1 and fill >= -0.005)
    concentration = {}
    for side in SIDES:
        per_asset = [(asset, n, bps) for (direction, asset), (n, bps) in mixed.items() if direction == side]
        strongest = sorted(per_asset, key=lambda row: abs(row[2]), reverse=True)[:10]
        score = sum(abs(row[2]) for row in per_asset)
        concentration[side] = {"covered_assets": len(per_asset), "top_ten": strongest,
                               "share_absolute_bps": sum(abs(row[2]) for row in strongest) / score if score else None}
    return {
        **statistics, "mixed_effect_concentration": concentration,
        "tail_calibration": {
            key: {"n": int(n), "coverage": float(covered / n), "pinball_bps": float(loss / n)}
            for key, (n, covered, loss) in calibration.items()
        },
    }


def _run(root, gate, mode):
    scope = "engineering" if mode == "engineering" else "development"
    if not gate["ready"] or gate["kind"] != ("synthetic" if scope == "engineering" else "real"):
        raise ValueError("T4 research needs an admitted delivery for its phase")
    if scope == "development" and gate["delivery_id"] != DELIVERY:
        raise ValueError("T4 study was registered against the frozen 108 development delivery")
    protocol = _protocol(gate, mode)
    first, last = protocol["dates"]
    if not gate["first_decision"] <= first <= last <= gate["last_decision"] < gate["cutoff"]:
        raise ValueError("T4 dates fall outside frozen development history")
    meter = JobMeter()
    with study.track(pipeline._study_scope(scope), "fit", {"protocol": protocol}) as trial:
        training = pipeline.LAYOUT.path("training", scope, "t4", "research", trial.key)
        results = pipeline.LAYOUT.path("results", scope, "t4", "research", trial.key)
        analysis = pipeline.LAYOUT.path("analysis", scope, "t4", "research", trial.key)
        receipt = analysis / "report.json"
        print(json.dumps({"event": "registered", "mode": mode, "trial": trial.key, "attempt": trial.attempt,
                          "dates": [first, last]}), flush=True)
        if receipt.is_file():
            prior = storage.read(receipt)
            if prior["identity"] != trial.key or not prior["acceptance_passed"]:
                raise ValueError("T4 completed report identity mismatch")
            for round_models in prior["final_models"].values():
                for item in round_models.values():
                    model_path = safe_child(training, "final", f"r{item['round']}", item["arm"])
                    if _verify(model_path, tuple(item["sha256"])) != item:
                        raise ValueError("T4 final model receipt mismatch")
            trial.result = {"report": str(receipt), "status": "reused", "attempt": trial.attempt,
                            "identity": trial.key, "mode": mode}
            return trial.result
        warmup, fold, r2_fit = 30, 20, 20
        history, ledgers = [], []
        fit_models = {1: {}, 2: {}}
        budget = protocol["resource"]
        profile = scope == "development"
        seen_oof = {1: set(), 2: set()}
        plans_replayed = 0
        starter = inputs.iter_days(root, gate, first, last, (10, 1000),
                                   first_minute=protocol["orders"]["earliest_minute"],
                                   include_training_only=True)
        with threadpool_limits(limits=budget["threads"]):
            for i, (day, plans) in enumerate(starter):
                if i % 5 == 0:
                    previous._resource_guard(budget, meter)
                if i >= warmup and (i - warmup) % fold == 0:
                    for r, count in ((1, warmup), (2, r2_fit)):
                        if r == 2 and i < warmup + fold:
                            continue
                        for arm in ARMS:
                            location = safe_child(training, "folds", day, f"r{r}", arm)
                            if r == 1 and arm == "fusion":
                                fit = _fusion_from_pair(location, fit_models[1], history[-count:], day,
                                                        verbose=profile)
                            else:
                                fit = _fit(location, history[-count:], arm, r, day, meter, budget, verbose=profile)
                            if fit is not None:
                                fit_models[r][arm] = fit
                path = safe_child(training, "dates", day)
                block = _projection(path, day, plans)
                scores = {r: {arm: _score_grid(arm, m, block) for arm, (m, _) in fit_models[r].items()}
                          for r in (1, 2)}
                _write_teachers(path, day, block, scores[1], fit_models[1])
                if scores[1]:
                    calibration = {**_calibration(block, scores[1], 1), **_calibration(block, scores[2], 2, path)}
                    target = safe_child(results, "ledger", day)
                    policy_scores = {f"r{r}_{arm}": value[0] for r in (1, 2) for arm, value in scores[r].items()}
                    state = _record_day(target, day, plans, policy_scores, mode, calibration)
                    plans_replayed += state["trade_plans"]
                    for r in (1, 2):
                        seen_oof[r].update(scores[r] if state["trade_plans"] else ())
                    ledgers.append(target)
                history.append(path)
                if profile and (i + 1) % 20 == 0:
                    print(json.dumps({"event": "projected", "mode": mode, "day": day, "sessions": i + 1,
                                      "resources": meter.snapshot()}), flush=True)
            if any(seen_oof[r] != set(ARMS) for r in (1, 2)):
                raise ValueError(f"Not every registered arm produced an OOF replay: {seen_oof}")
            fit_models.clear()
            final = {}
            for r in (1, 2):
                final[f"r{r}"] = {}
                pair = {}
                for arm in ARMS:
                    target = safe_child(training, "final", f"r{r}", arm)
                    if r == 1 and arm == "fusion":
                        fit = _fusion_from_pair(target, pair, history, None, verbose=profile)
                    else:
                        fit = _fit(target, history, arm, r, None, meter, budget, verbose=profile)
                    if fit is None:
                        raise ValueError(f"No final result for r{r}/{arm}")
                    final[f"r{r}"][arm] = fit[1]
                    if arm in ("ridge", "hist_gbdt"):
                        pair[arm] = fit
        calendar = [path.name for path in history if path.name >= ledgers[0].name]
        assessment = _report(ledgers, calendar)
        report = {
            "identity": trial.key, "protocol": protocol, "acceptance_passed": True,
            "source_sessions": len(history), "oof_sessions": len(ledgers), "plans_replayed": plans_replayed,
            "final_models": final, "ledger": str(results), "assessment": assessment,
        }
        storage.publish(analysis, lambda stage: storage.write(stage / "report.json", report))
        if storage.read(receipt) != json.loads(storage.encode(report)):
            raise ValueError("T4 report retry disagrees with published evidence")
        trial.result = {"report": str(receipt), "identity": trial.key, "attempt": trial.attempt, "mode": mode,
                        "status": "completed", "oof_sessions": len(ledgers), "plans_replayed": plans_replayed,
                        "arms": list(ARMS), "resources": meter.snapshot()}
    return trial.result


def _require_phase(gate, mode):
    identity = storage.digest({"stage": "fit", "spec": {"protocol": _protocol(gate, mode)}})
    scope = "engineering" if mode == "engineering" else "development"
    root = pipeline.LAYOUT.path("analysis", scope, "t4", "research", identity)
    path = safe_child(root, "report.json")
    if not path.is_file():
        raise ValueError(f"The registered {mode} T4 acceptance report is required")
    summary = storage.read(path)
    if summary["identity"] != identity or not summary["acceptance_passed"]:
        raise ValueError(f"The registered {mode} T4 acceptance report failed")
    return identity


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "acceptance", "pilot", "train"))
    args = parser.parse_args()
    action = args.action
    fixture = pipeline.LAYOUT.path("training", "engineering", "fixtures",
                                  "t4-" + storage.file_hash(t4_fixture.__file__)[:16])
    if action == "acceptance":
        t4_fixture.write_fixture(fixture)
        gate = t4_data.preflight(fixture, pipeline.CUTOFF)
        first = _run(fixture, gate, "engineering")
        again = _run(fixture, gate, "engineering")
        if again["identity"] != first["identity"] or again["status"] != "reused":
            raise ValueError("T4 engineering acceptance must reproduce frozen outputs without refitting")
        result = {**first, "repeat": again["status"]}
    else:
        gate = t4_data.preflight(pipeline.LAYOUT.data, pipeline.CUTOFF, historical_replay=True)
        if action == "status":
            print(json.dumps({"ready": gate["ready"], "delivery": gate["delivery_id"],
                              "dates": [gate["first_decision"], gate["last_decision"]], "arms": list(ARMS)},
                             ensure_ascii=False))
            return 0 if gate["ready"] else 2
        synth_gate = t4_data.preflight(fixture, pipeline.CUTOFF)
        _require_phase(synth_gate, "engineering")
        if action == "train":
            _require_phase(gate, "pilot")
        result = _run(pipeline.LAYOUT.data, gate, "pilot" if action == "pilot" else "full")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
