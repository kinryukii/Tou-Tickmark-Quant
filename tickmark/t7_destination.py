"""T7 development training for choosing the destination of a fixed industry sale."""
import argparse
from collections import Counter
from math import fsum
import sys

from . import account, data, layout, pipeline, storage, study, t7_defense_eval, t7_defense_fit, t7_position
from . import t7_destination_eval, t7_destination_fit, t7_destination_inputs
from .resources import JobMeter


MODE = "t7-fixed-50-destination-v1"
SCOPE = "development"
ROLE = ("t7_position", "destination_training")
ARMS = ("model", "ablated", "t2_top", "equal_sectors")
FROZEN = {"folds.jsonl", "predictions.jsonl", "targets.jsonl"}
EVALUATED = {"comparison.json"}


def _recipe(project, cutoff, base_run):
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("T7 destination training exceeds the project development cutoff")
    return dict(
        target="T7", mode=MODE, scope=SCOPE, cutoff=cutoff, base_run_id=base_run,
        sources=t7_destination_inputs.freeze(project, cutoff, base_run),
        first_train_dates=pipeline.CONFIG["first_train_dates"], fold_dates=pipeline.CONFIG["fold_dates"],
        allocation=dict(
            reference="registered sold industry, original starting weights and sale size from repaired T7 split study",
            donor_sale="25 percent of the donor sleeve",
            allocation="half the sale stays in cash; half purchases the destination's frozen positive-linear T3 basket",
            t2_control="prior repaired study choice reproduced by decision",
            equal_control="equal shares in all then-eligible different industries; fixed T3 weights within each",
            clock="10:30 ET decision; next-session open and next five closes",
            equity="identical actual stock equity and gross stock notional for each operating arm on a given decision",
        ),
        optimization=t7_destination_fit.protocol(), evaluation=t7_destination_eval.protocol(),
        costs=account.COST_SCENARIOS,
        evidence="exploratory development; March and April 2025 already exposed, April forecasts historically reconstructed",
        implementation={k: storage.file_hash(m.__file__) for k, m in (
            ("study", sys.modules[__name__]), ("sources", t7_destination_inputs), ("fit", t7_destination_fit),
            ("evaluation", t7_destination_eval), ("weights", t7_position),
            ("paired_metrics", t7_defense_eval), ("ridge", t7_defense_fit),
        )},
    )


def _check(folder, run_id, expected):
    layout.check_tree(folder)
    receipt = storage.read(folder / "receipt.json")
    if (receipt["run_id"] != run_id or set(receipt["files"]) != expected
            or any(storage.file_hash(folder / name) != digest for name, digest in receipt["files"].items())):
        raise ValueError(f"T7 destination publication failed integrity verification: {folder.name}")
    return receipt


def _write_receipt(folder, run_id, names, **summary):
    storage.write(folder / "receipt.json", dict(summary, run_id=run_id,
                  files={name: storage.file_hash(folder / name) for name in names}))


def _target(clock, fold, arm, action_id, action, run_id):
    weights = action["weights"]
    equity = min(1.0, fsum(weights.values()))
    if abs(equity - action["equity_weight"]) > 1e-12:
        raise ValueError("T7 destination target differs from the fixed equity path")
    proposal = dict(schema=t7_position.SCHEMA, account_id="t7-destination-research", as_of=clock,
                    available_at=clock, method=MODE, scope=SCOPE, run_id=run_id, fold=fold,
                    variant=arm, action_id=action_id, industry=action.get("industry"),
                    asset_weights=weights, equity_weight=equity, cash_weight=1.0-equity,
                    stock_turnover=action["turnover"])
    return t7_position.validate_target(proposal, account_id=proposal["account_id"], decision_at=clock)


def _freeze_predictions(folder, run_id, recipe, sessions):
    by_clock = {row["decision_at"]: row for row in sessions}
    fold_count = targets = prediction_days = 0
    statuses = Counter()
    with (folder / "folds.jsonl").open("wb") as folds, (folder / "predictions.jsonl").open("wb") as report, (
        folder / "targets.jsonl").open("wb") as targets_file:
        for fold, results in t7_destination_fit.fit(
            sessions, first_train_dates=recipe["first_train_dates"], fold_dates=recipe["fold_dates"],
        ):
            fold_count += 1
            folds.write(storage.encode(fold) + b"\n")
            for row in results:
                clock = row["decision_at"]
                current = by_clock[clock]
                if set(ARMS) - row["choices"].keys():
                    raise ValueError("T7 destination predictions omitted a registered arm")
                if any(row["choices"][arm] != current["choices"][arm] for arm in ("t2_top", "equal_sectors")):
                    raise ValueError("T7 destination fit changed a frozen control")
                report.write(storage.encode(row) + b"\n")
                statuses[row.get("fit_status", "scored")] += 1
                prediction_days += 1
                for arm in ARMS:
                    action_id = row["choices"][arm]
                    if action_id is None:
                        continue
                    target = _target(clock, row["fold"], arm, action_id, current["actions"][action_id], run_id)
                    targets_file.write(storage.encode(target) + b"\n")
                    targets += 1
            print(f"T7 destination forecast fold {fold_count} frozen", file=sys.stderr, flush=True)
    if fold_count == 0 or prediction_days == 0 or len(by_clock) != len(sessions):
        raise ValueError("No usable T7 destination validation predictions or duplicate decision clocks")
    _write_receipt(folder, run_id, sorted(FROZEN), folds=fold_count, decisions=prediction_days,
                   targets=targets, statuses=dict(statuses))


def _evaluate(folder, run_id, frozen, sessions, meter, recipe):
    predictions = storage.read_lines(frozen / "predictions.jsonl")
    report = t7_destination_eval.summarize(sessions, predictions)
    storage.write(folder / "comparison.json", report)
    candidate_counts = [sum(arm != row["choices"]["equal_sectors"] for arm in row["actions"])
                        for row in sessions]
    _write_receipt(folder, run_id, sorted(EVALUATED), status="destination_comparisons_completed",
                   scope=SCOPE, cutoff=recipe["cutoff"], base_run_id=recipe["base_run_id"],
                   observed_dates=len(sessions), eligible_dates=sum(n > 0 for n in candidate_counts),
                   choice_dates=sum(n > 1 for n in candidate_counts),
                   first_decision=sessions[0]["decision_at"], last_decision=sessions[-1]["decision_at"],
                   prediction_receipt_sha256=storage.file_hash(frozen / "receipt.json"),
                   resources=meter.snapshot())


def command(action, base_run):
    project, cutoff = pipeline.LAYOUT, pipeline.CUTOFF
    recipe = _recipe(project, cutoff, base_run)
    run_id = storage.digest(recipe)
    training = project.path("training", SCOPE, *ROLE, run_id)
    root = project.path("results", SCOPE, *ROLE, run_id)
    registration = training / "registration.json"
    frozen, evaluated = layout.safe_child(root, "predictions"), layout.safe_child(root, "evaluation")
    state = dict(run_id=run_id, base_run_id=base_run, registration=str(registration),
                 prediction_receipt=str(frozen / "receipt.json"), receipt=str(evaluated / "receipt.json"),
                 comparison=str(evaluated / "comparison.json"))
    if action == "status":
        if (evaluated / "receipt.json").is_file():
            state.update(status="completed", publication=_check(evaluated, run_id, EVALUATED))
        elif (frozen / "receipt.json").is_file():
            state.update(status="predictions_frozen", prediction=_check(frozen, run_id, FROZEN))
        elif registration.is_file():
            state.update(status="registered")
        else:
            state.update(status="ready_to_register")
        return state | {"observation_rows_read": 0}
    meter = JobMeter()
    with study.track(project.scope("training", SCOPE), "fit", {"protocol": recipe, "cutoff": cutoff}) as trial:
        storage.publish(training, lambda p: storage.write(p / "registration.json", recipe))
        if storage.digest(storage.read(registration)) != run_id:
            raise ValueError("T7 destination study registration failed identity verification")
        print(f"Registered T7 destination study {run_id} (attempt {trial.attempt})", file=sys.stderr, flush=True)
        if not (evaluated / "receipt.json").is_file():
            sessions = tuple(t7_destination_inputs.read_sessions(project, cutoff, recipe["sources"]))
            print(f"T7 destination inputs ready: {len(sessions)} decision dates", file=sys.stderr, flush=True)
            storage.publish(frozen, lambda p: _freeze_predictions(p, run_id, recipe, sessions))
            pred = _check(frozen, run_id, FROZEN)
            storage.publish(evaluated, lambda p: _evaluate(p, run_id, frozen, sessions, meter, recipe))
        else:
            pred = _check(frozen, run_id, FROZEN)
        result = _check(evaluated, run_id, EVALUATED)
        if result["prediction_receipt_sha256"] != storage.file_hash(frozen / "receipt.json"):
            raise ValueError("T7 evaluation references different frozen predictions")
        trial.result = {"run_id": run_id, "folds": pred["folds"], "receipt": state["receipt"]}
    return dict(state, status="completed", attempt=trial.attempt, predictions=pred, publication=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "train"))
    parser.add_argument("--base-run", required=True)
    args = parser.parse_args()
    print(storage.encode(command(args.action, args.base_run)).decode())
