"""Train T7 cash/industry splits at a fixed transfer and destination in development."""
from collections import Counter
from itertools import tee
from math import fsum
import sys

from . import account, data, layout, pipeline, storage, study, t7_defense, t7_position
from . import t7_split_eval, t7_split_fit, t7_split_risk
from .resources import JobMeter


MODE = "t7-fixed-transfer-split-v1"
SCOPE = "development"
ROLE = "t7_position"
SPLITS = {"rotate_all": 0.0, "cash_25": 0.25, "fixed_50": 0.5, "cash_75": 0.75, "cash_all": 1.0}
COST = sum(float(v) for v in account.COST_SCENARIOS["normal"].values()) / 10000
TOLERANCE = 1e-12


def _net(gross, turnover):
    return None if gross is None else [value - turnover * COST for value in gross]


def _anchor(rotations):
    # Pair choice uses known signals and weights. Forward paths are untouched.
    return min(rotations, key=lambda a: (-a["action_features"]["donor_weight"],
                                         -a["action_features"]["recipient_relative_return"],
                                         a["donor"], a["recipient"]), default=None)


def _mix(action_id, fraction, cash, rotate, risk, drawdown):
    cash_weights, rotate_weights = cash["weights"], rotate["weights"]
    weights = {asset: fraction * cash_weights.get(asset, 0.0) + (1.0 - fraction) * rotate_weights.get(asset, 0.0)
               for asset in sorted(cash_weights.keys() | rotate_weights.keys())}
    weights = {asset: weight for asset, weight in weights.items() if weight > 0}
    cash_path, rotate_path = cash["gross_path"], rotate["gross_path"]
    if fraction == 0:
        gross = rotate_path
        missing = rotate["missing_return_assets"]
    elif fraction == 1:
        gross = cash_path
        missing = cash["missing_return_assets"]
    else:
        gross = ([fraction * a + (1.0 - fraction) * b for a, b in zip(cash_path, rotate_path, strict=True)]
                 if cash_path is not None and rotate_path is not None else None)
        missing = sorted(set(cash["missing_return_assets"]) | set(rotate["missing_return_assets"]))
    notional = rotate["delta_weight"]
    turnover = notional * (2.0 - fraction)
    equity = fsum(weights.values())
    if abs(equity - (rotate["initial_equity"] - fraction * notional)) > TOLERANCE:
        raise ValueError("T7 split changed the common source or cash transfer")
    codown = risk["co_downside"]
    interaction = None if codown is None or drawdown is None else max(0.0, -drawdown) * codown
    features = rotate["action_features"] | {
        "cash_fraction": fraction, "basket_codown": codown, "stress_codown_interaction": interaction,
        "basket_history_days": float(risk["paired_days"]), "stock_turnover": turnover,
        "is_cash": float(fraction == 1), "is_rotation": float(fraction == 0),
    }
    return dict(action_id=action_id, kind="split", cash_fraction=fraction, donor=rotate["donor"],
                recipient=rotate["recipient"], delta_weight=notional, initial_equity=rotate["initial_equity"],
                equity_weight=equity, turnover=turnover, weights=weights, gross_path=gross,
                net_path=_net(gross, turnover), action_features=features, missing_return_assets=missing)


def _samples(days):
    audit_days, replay_days = tee(days)
    for day, base in zip(audit_days, t7_defense._samples(replay_days), strict=True):
        hold = base["actions"][0]
        hold.update(cash_fraction=None, net_path=hold["gross_path"])
        rotate = _anchor(a for a in base["actions"] if a["kind"] == "rotate")
        actions = [hold]
        risk = None
        if rotate is not None:
            cash = next(a for a in base["actions"] if a["kind"] == "cash" and a["donor"] == rotate["donor"])
            if abs(cash["delta_weight"] - rotate["delta_weight"]) > TOLERANCE:
                raise ValueError("T7 source amount changed between original endpoints")
            remaining = cash["weights"]
            invested = {asset: weight - remaining.get(asset, 0.0) for asset, weight in rotate["weights"].items()
                        if weight > remaining.get(asset, 0.0)}
            risk = t7_split_risk.compare(day, invested, remaining)
            actions.extend(_mix(action_id, fraction, cash, rotate, risk,
                                base["market_features"].get("spy_drawdown_20"))
                           for action_id, fraction in SPLITS.items())
        followup = sorted({asset for a in actions for asset in a["missing_return_assets"]})
        flags = []
        if hold["initial_equity"] <= 0:
            flags.append("no_reference_book")
        if not day["sectors"]:
            flags.append("no_sector_forecast")
        if rotate is None and hold["initial_equity"] > 0 and day["sectors"]:
            flags.append("no_t3_destination")
        if followup:
            flags.append("missing_followup_price")
        if risk is not None and risk["co_downside"] is None:
            flags.append("insufficient_basket_history")
        coverage = dict(primary=flags[0] if flags else "ready", flags=flags, actionable=rotate is not None,
                        basket_risk_available=risk is not None and risk["co_downside"] is not None,
                        followup_missing_assets=followup, joint_signal=day["joint_signal"])
        yield {**base, "actions": actions, "coverage": coverage, "basket_risk": risk}


def _recipe(project, cutoff):
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("T7 split training exceeds the development cutoff")
    return dict(
        target="T7", mode=MODE, cutoff=cutoff, scope=SCOPE, source_binding=t7_split_risk.freeze(project, cutoff),
        first_train_dates=pipeline.CONFIG["first_train_dates"], fold_dates=pipeline.CONFIG["fold_dates"],
        allocation=dict(
            reference="previous normal target; frozen T3 positive linear allocation and equal-sector normal budget",
            transfer_fraction=t7_defense.TRANSFER, decision_clock="10:30 ET; execute next session open",
            anchor="largest held eligible donor, best frozen T2 score among its available T3 destinations; "
                   "ties broken by deterministic ordered labels; no outcome use",
            maximum_industry_weight=None, cash_fraction=sorted(SPLITS.values()),
            label="form five-close portfolio path from identical source and amount, charge normal cost on traded "
                  "stock notional, score low point and fifth close on the path",
            cash="zero-yield USD proxy",
        ),
        optimization=t7_split_fit.protocol(), evaluation=t7_split_eval.protocol(),
        costs=account.COST_SCENARIOS,
        evidence="exploratory development; reused inputs and exposed 2025 April and May reported separately",
        implementation={key: storage.file_hash(module.__file__) for key, module in (
            ("study", sys.modules[__name__]), ("split_fit", t7_split_fit), ("risk", t7_split_risk),
            ("evaluation", t7_split_eval), ("prior_actions", t7_defense), ("weights", t7_position),
            ("prior_inputs", t7_split_risk.t7_defense_inputs), ("hierarchy", t7_defense.t7_hierarchy),
            ("ridge", t7_defense.t7_defense_fit),
        )},
    )


def _verify(output, run_id):
    layout.check_tree(output)
    receipt = storage.read(output / "receipt.json")
    expected = {"coverage.json", "comparison.json", "folds.jsonl", "decisions.jsonl", "targets.jsonl"}
    if (receipt["run_id"] != run_id or set(receipt["files"]) != expected
            or any(storage.file_hash(output / name) != checksum for name, checksum in receipt["files"].items())):
        raise ValueError("T7 split publication failed identity or integrity verification")
    return receipt


def _proposal(row, action, run_id):
    equity = min(action["equity_weight"], 1.0)
    target = dict(schema=t7_position.SCHEMA, account_id="t7-split-reference", as_of=row["decision_at"],
                  available_at=row["decision_at"], method=MODE, scope=SCOPE, run_id=run_id, fold=row["fold"],
                  asset_weights=action["weights"], equity_weight=equity, cash_weight=1.0 - equity,
                  action_id=action["action_id"], cash_fraction=action["cash_fraction"],
                  donor=action["donor"], recipient=action["recipient"], transfer=action["delta_weight"])
    return t7_position.validate_target(target, account_id=target["account_id"], decision_at=target["as_of"])


def _build(folder, run_id, recipe, rows, meter):
    if not rows:
        raise ValueError("T7 split study has no admitted development decisions")
    print(f"T7 split coverage audited: {len(rows)} decision dates", file=sys.stderr, flush=True)
    audit = t7_split_eval.coverage(rows)
    storage.write(folder / "coverage.json", audit)
    results = []
    round_count = scored_rounds = fold_count = target_count = 0
    with (folder / "folds.jsonl").open("wb") as folds, (folder / "targets.jsonl").open("wb") as targets:
        for fold, decisions in t7_split_fit.fit(rows, first_train_dates=recipe["first_train_dates"],
                                               fold_dates=recipe["fold_dates"]):
            folds.write(storage.encode(fold) + b"\n")
            fold_count += 1
            round_count += len(fold["rounds"])
            scored_rounds += sum(bool(r.get("paired_days")) for r in fold["rounds"])
            for row in decisions:
                actions = {a["action_id"]: a for a in row["actions"]}
                for identity in sorted(set(row["choices"].values()) & actions.keys()):
                    targets.write(storage.encode(_proposal(row, actions[identity], run_id)) + b"\n")
                    target_count += 1
                results.append(row)
            print(f"T7 split fold {fold_count}: {len(fold['rounds'])} rounds recorded", file=sys.stderr, flush=True)
    comparison = t7_split_eval.summarize(rows, results)["comparison"]
    storage.write(folder / "comparison.json", comparison)
    storage.write_lines(folder / "decisions.jsonl", (
        {**row, "actions": [{k: v for k, v in action.items() if k != "weights"} for action in row["actions"]]}
        for row in results
    ))
    counts = Counter(row["coverage"]["primary"] for row in rows)
    names = ("coverage.json", "comparison.json", "folds.jsonl", "decisions.jsonl", "targets.jsonl")
    storage.write(folder / "receipt.json", dict(
        run_id=run_id, target="T7", mode=MODE, scope=SCOPE, cutoff=recipe["cutoff"],
        status="split_validation_completed" if fold_count else "coverage_audit_only",
        decisions=len(rows), first_decision=rows[0]["decision_at"], last_decision=rows[-1]["decision_at"],
        coverage_reasons=dict(counts), actionable_dates=sum(r["coverage"]["actionable"] for r in rows),
        basket_risk_dates=sum(r["coverage"]["basket_risk_available"] for r in rows),
        folds=fold_count, validation_dates=len(results), rounds_completed=round_count,
        rounds_with_mature_scores=scored_rounds, targets=target_count, resources=meter.snapshot(),
        files={name: storage.file_hash(folder / name) for name in names},
    ))


def command(action):
    project, cutoff = pipeline.LAYOUT, pipeline.CUTOFF
    try:
        recipe = _recipe(project, cutoff)
    except (KeyError, OSError, ValueError) as exc:
        return dict(target="T7", mode=MODE, status="blocked_on_source_metadata",
                    observation_rows_read=0, reason=str(exc)), 2
    run_id = storage.digest(recipe)
    training = project.path("training", SCOPE, ROLE, "split_training", run_id)
    output = project.path("results", SCOPE, ROLE, "split_training", run_id)
    registration, path = training / "registration.json", output / "receipt.json"
    state = dict(target="T7", mode=MODE, run_id=run_id, cutoff=cutoff, registration=str(registration),
                 receipt=str(path))
    if action == "status":
        result = _verify(output, run_id) if path.is_file() else None
        status = "completed" if result else "registered" if registration.is_file() else "ready_to_register"
        return dict(state, status=status, observation_rows_read=0, publication=result), 0
    meter = JobMeter()
    with study.track(pipeline._study_scope(SCOPE), "fit", {"protocol": recipe, "cutoff": cutoff}) as trial:
        storage.publish(training, lambda p: storage.write(p / "registration.json", recipe))
        if storage.digest(storage.read(registration)) != run_id:
            raise ValueError("T7 split study registration differs from its frozen recipe")
        print(f"T7 split study registered: {run_id} (attempt {trial.attempt})", file=sys.stderr, flush=True)
        if not path.is_file():
            rows = tuple(_samples(t7_split_risk.read_sessions(project, cutoff, recipe["source_binding"])))
            storage.publish(output, lambda p: _build(p, run_id, recipe, rows, meter))
        result = _verify(output, run_id)
        trial.result = dict(run_id=run_id, receipt=str(path), folds=result["folds"], status=result["status"])
    return dict(state, status="completed", publication=result, attempt=trial.attempt), 0
