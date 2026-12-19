"""Replay the repaired T7 inputs while varying only the destination industry."""
from collections import defaultdict
from itertools import tee
from math import fsum

from . import data, storage, t7_defense, t7_gap_replay, t7_split, t7_split_risk, t7_valuation_repair


EQUAL = "equal_sectors"
CASH_FRACTION = 0.5
SCOPE = t7_split.SCOPE
ROLE = t7_split.ROLE


def _study_path(project, kind, identity, file):
    return project.path(kind, SCOPE, ROLE, "split_training", identity, file)


def _repair_metadata(project, cutoff, repair):
    original = repair["base_run_id"]
    march_path, march = t7_valuation_repair._metadata(project, cutoff, original, repair["march"]["repair_id"])
    april_path, april = t7_gap_replay._april_metadata(project, cutoff, original, repair["april"]["repair_id"])
    followup = repair["april_valuation"]
    april_value_path, april_value = t7_valuation_repair._metadata(
        project, cutoff, followup["base_run_id"], followup["repair_id"],
    )
    if (march, april, april_value) != (repair["march"], repair["april"], followup):
        raise ValueError("A prior T7 repair no longer matches the registered destination-study source")
    return march_path, april_path, april_value_path


def freeze(project, cutoff, base_run_id):
    """Verify prior registrations and receipt metadata before opening any outcome files."""
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("Destination study exceeds the development cutoff")
    base_run_id = t7_valuation_repair._identity(base_run_id)
    recipe = storage.read(_study_path(project, "training", base_run_id, "registration.json"))
    receipt_path = _study_path(project, "results", base_run_id, "receipt.json")
    receipt = storage.read(receipt_path)
    if (storage.digest(recipe) != base_run_id or recipe["cutoff"] != cutoff or recipe["scope"] != SCOPE
            or recipe["target"] != "T7" or recipe["mode"] != t7_split.MODE
            or receipt["run_id"] != base_run_id or receipt["cutoff"] != cutoff or receipt["scope"] != SCOPE
            or receipt["status"] != "split_validation_completed"
            or data._stamp(receipt["last_decision"])[:10] >= cutoff):
        raise ValueError("Destination study requires a completed repaired T7 split publication")
    repair = recipe["gap_repairs"]
    original = t7_split._recipe(project, cutoff)
    if (storage.digest(original) != repair["base_run_id"] or storage.digest(original | {"gap_repairs": repair}) != base_run_id
            or original["allocation"]["transfer_fraction"] != t7_defense.TRANSFER
            or receipt["gap_repairs"] != repair or storage.file_hash(t7_gap_replay.__file__) != repair["implementation"]):
        raise ValueError("The original T7 decision or repair implementation changed")
    _repair_metadata(project, cutoff, repair)
    controls = {name: t7_valuation_repair._identity(receipt["files"][name])
                for name in ("decisions.jsonl", "targets.jsonl")}
    return {
        "schema": "t7-destination-inputs-v1",
        "base_run_id": base_run_id,
        "cutoff": cutoff,
        "source_binding": recipe["source_binding"],
        "gap_repairs": repair,
        "costs": recipe["costs"],
        "transfer_fraction": recipe["allocation"]["transfer_fraction"],
        "cash_fraction": CASH_FRACTION,
        "prior_controls": controls,
        "prior_receipt_sha256": storage.file_hash(receipt_path),
        "decision_days": receipt["decisions"],
        "published_control_days": receipt["validation_dates"],
    }


def _source_days(project, cutoff, binding):
    repair = binding["gap_repairs"]
    march_path, april_path, april_value_path = _repair_metadata(project, cutoff, repair)
    patches = t7_valuation_repair._read_patches(march_path, repair["march"])
    followup = t7_valuation_repair._read_patches(april_value_path, repair["april_valuation"])
    if patches.keys() & followup.keys() or any(key[:10] not in repair["april"]["dates"] for key in followup):
        raise ValueError("Repaired T7 input contains duplicate or unexpected April valuation dates")
    patches.update(followup)
    forecasts = t7_gap_replay._read_forecasts(april_path, repair["april"], cutoff)
    days = t7_split_risk.read_sessions(project, cutoff, binding["source_binding"])
    days = t7_valuation_repair._overlay(days, patches)
    return t7_gap_replay._forecast_overlay(days, forecasts, repair["april"]["dates"])


def _published_controls(project, binding):
    identity = binding["base_run_id"]
    decision_path = _study_path(project, "results", identity, "decisions.jsonl")
    target_path = _study_path(project, "results", identity, "targets.jsonl")
    for path in (decision_path, target_path):
        if storage.file_hash(path) != binding["prior_controls"][path.name]:
            raise ValueError("A repaired T7 control payload changed after registration")
    actions = {}
    for row in storage.read_lines(decision_path):
        clock = data._stamp(row["decision_at"])
        if clock in actions or not clock[:10] < data._stamp(row["end_at"])[:10] < binding["cutoff"]:
            raise ValueError("Invalid date or duplicate in the repaired T7 decision payload")
        actions[clock] = {
            action["action_id"]: {field: action[field] for field in
                ("gross_path", "turnover", "equity_weight", "delta_weight", "donor", "recipient")}
            for action in row["actions"] if action["action_id"] in {"hold", "fixed_50"}
        }
    weights = {}
    for target in storage.read_lines(target_path):
        action = target["action_id"]
        if action not in {"hold", "fixed_50"}:
            continue
        clock = data._stamp(target["as_of"])
        if clock not in actions or action not in actions[clock] or (clock, action) in weights:
            raise ValueError("The repaired T7 allocation and decision receipts differ")
        weights[clock, action] = target["asset_weights"]
    if (len(actions) != binding["published_control_days"]
            or set(weights) != {(clock, action) for clock, arms in actions.items() for action in arms}):
        raise ValueError("Missing original T7 hold or fixed-50 controls")
    return {clock: {action: record | {"weights": weights[clock, action]} for action, record in arms.items()}
            for clock, arms in actions.items()}


def _risk(day, cash, rotate):
    remaining = cash["weights"]
    candidate = {asset: weight - remaining.get(asset, 0.0) for asset, weight in rotate["weights"].items()
                 if weight > remaining.get(asset, 0.0)}
    return t7_split_risk.compare(day, candidate, remaining)


def _arm(day, key, cash, rotate):
    if abs(cash["delta_weight"] - rotate["delta_weight"]) > t7_split.TOLERANCE:
        raise ValueError("Destination alternatives have different amounts sold")
    risk = _risk(day, cash, rotate)
    drawdown = day["market_features"].get("spy_drawdown_20")
    action = t7_split._mix(key, CASH_FRACTION, cash, rotate, risk, drawdown)
    return action | {"industry": key, "basket_risk": risk}


def _destinations(day, base, anchor):
    donor = anchor["donor"]
    cash = next(action for action in base["actions"] if action["kind"] == "cash" and action["donor"] == donor)
    rotations = {action["recipient"]: action for action in base["actions"]
                 if action["kind"] == "rotate" and action["donor"] == donor}
    arms = {sector: _arm(day, sector, cash, rotate) for sector, rotate in rotations.items()}
    if len(rotations) == 1:
        arms[EQUAL] = arms[anchor["recipient"]] | {"action_id": EQUAL, "industry": EQUAL}
        return arms
    weights = defaultdict(list)
    for rotate in rotations.values():
        for asset, weight in rotate["weights"].items():
            weights[asset].append(weight)
    equal_weights = {asset: fsum(parts) / len(rotations) for asset, parts in sorted(weights.items())}
    equal_rotate = t7_defense._make_action(day, "rotate", donor, EQUAL, anchor["delta_weight"],
                                           anchor["action_features"]["donor_weight"], equal_weights,
                                           anchor["initial_equity"])
    arms[EQUAL] = _arm(day, EQUAL, cash, equal_rotate)
    return arms


def _coverage(day, hold, arms, top):
    sectors = [key for key in arms if key != EQUAL]
    complete = sum(arms[key]["gross_path"] is not None for key in sectors)
    assessed = sum(arms[key]["basket_risk"]["status"] == "ok" for key in sectors)
    missing = sorted({asset for action in (hold, *arms.values()) for asset in action["missing_return_assets"]})
    flags = []
    if hold["initial_equity"] <= 0:
        flags.append("no_reference_book")
    if not day["sectors"]:
        flags.append("no_sector_forecast")
    if not sectors and hold["initial_equity"] > 0 and day["sectors"]:
        flags.append("no_t3_destination")
    if len(sectors) == 1:
        flags.append("single_eligible_destination")
    if missing:
        flags.append("missing_followup_price")
    if assessed < len(sectors):
        flags.append("insufficient_basket_history")
    return {
        "eligible_sectors": sectors,
        "eligible_sector_count": len(sectors),
        "scorable_sector_count": complete,
        "all_candidate_paths": bool(sectors) and complete == len(sectors),
        "t2_top_path": top is not None and arms[top]["gross_path"] is not None,
        "equal_path": EQUAL in arms and arms[EQUAL]["gross_path"] is not None,
        "missing_followup_assets": missing,
        "basket_risk_available_sectors": assessed,
        "joint_signal": day["joint_signal"],
        "flags": flags,
    }


def _one_session(day, base):
    hold = base["actions"][0] | {"cash_fraction": None, "industry": None, "net_path": base["actions"][0]["gross_path"]}
    anchor = t7_split._anchor(action for action in base["actions"] if action["kind"] == "rotate")
    arms = _destinations(day, base, anchor) if anchor is not None else {}
    top = anchor["recipient"] if anchor is not None else None
    retained = {k: v for k, v in base.items() if k != "actions"}
    return retained | {
        "hold": hold,
        "donor": anchor["donor"] if anchor else None,
        "transfer": anchor["delta_weight"] if anchor else 0.0,
        "actions": arms,
        "choices": {"t2_top": top, "equal_sectors": EQUAL if arms else None},
        "coverage": _coverage(day, hold, arms, top),
    }


def _verify_control(row, former):
    top = row["choices"]["t2_top"]
    current = {"hold": row["hold"]}
    if top is not None:
        current["fixed_50"] = row["actions"][top]
    if current.keys() != former.keys() or any(action[key] != value for name, action in current.items()
                                              for key, value in former[name].items()):
        raise ValueError(f"Destination source changed the original T7 hold or highest-T2 control at {row['decision_at']}")


def read_sessions(project, cutoff, binding):
    """Yield the original decision dates and fixed-source alternative destinations."""
    if freeze(project, cutoff, binding["base_run_id"]) != binding:
        raise ValueError("T7 destination source binding changed after registration")
    fixed = _published_controls(project, binding)
    audit_days, replay_days = tee(_source_days(project, cutoff, binding))
    count = verified = 0
    for day, original in zip(audit_days, t7_defense._samples(replay_days), strict=True):
        count += 1
        row = _one_session(day, original)
        published = fixed.get(data._stamp(row["decision_at"]))
        if published is not None:
            _verify_control(row, published)
            verified += 1
        row["coverage"]["published_controls_verified"] = published is not None
        yield row
    if count != binding["decision_days"] or verified != binding["published_control_days"]:
        raise ValueError("Destination reconstruction changed the scope of the repaired split study")
