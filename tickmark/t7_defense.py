"""T7 development study of three equal-source defensive actions."""
from collections import Counter, defaultdict
from math import fsum
import sys

from . import account, data, layout, pipeline, storage, study
from . import t7_defense_eval, t7_defense_fit, t7_defense_inputs
from . import t7_hierarchy, t7_hierarchy_fit, t7_position
from .resources import JobMeter


ROLE = "t7_position"
SCOPE = "development"
MODE = "t7-defensive-actions-v1"
TRANSFER = 0.25
BASELINE = t7_hierarchy_fit.BASELINE | {"market_mode": "fixed", "sector_mode": "equal"}
SECTOR_FIELDS = ("ret_20", "downside_vol_20", "downside_beta_60")


def _gross_path(day, weights):
    prices = day["asset_paths"]
    missing = sorted(asset for asset in weights if asset not in prices)
    if missing:
        return None, missing
    return [fsum(weight * prices[a][i] for a, weight in weights.items()) for i in range(5)], []


def _risk(row, sector):
    values = row.get("sector_features", {}).get(sector, {})
    return {key: values.get(key) for key in SECTOR_FIELDS}


def _make_action(day, kind, donor, recipient, amount, source, weights, book_equity):
    key = "hold" if kind == "hold" else f"{kind}/{donor}" + (f"/{recipient}" if recipient else "")
    gross, missing = _gross_path(day, weights)
    forecasts = day["sectors"]
    features = {
        "initial_equity": book_equity,
        "donor_weight": source,
        "donor_fraction_of_stock": source / book_equity if book_equity else 0.0,
        "delta_weight": amount,
        "is_cash": float(kind == "cash"),
        "is_rotation": float(kind == "rotate"),
        "donor_relative_return": forecasts.get(donor),
        "recipient_relative_return": forecasts.get(recipient),
    }
    for prefix, sector in (("donor", donor), ("recipient", recipient)):
        features.update({f"{prefix}_{name}": value for name, value in _risk(day, sector).items()})
    return dict(action_id=key, kind=kind, donor=donor, recipient=recipient, delta_weight=amount,
                initial_equity=book_equity, equity_weight=fsum(weights.values()),
                turnover=amount * (2.0 if kind == "rotate" else 1.0), weights=weights,
                action_features=features, gross_path=gross, missing_return_assets=missing)


def _samples(days):
    previous = None
    book = {}
    book_sectors = {}
    for day in days:
        normal = t7_hierarchy.allocate(day, BASELINE, previous)
        baskets = defaultdict(dict)
        if normal["allocation_status"] == "allocated":
            for asset, weight in normal["asset_weights"].items():
                if weight > 0:
                    baskets[day["universe"][asset]][asset] = weight
        start_equity = fsum(book.values())
        actions = [_make_action(day, "hold", None, None, 0.0, 0.0, book, start_equity)]
        donors = defaultdict(list)
        for asset, weight in book.items():
            sector = day["universe"].get(asset) or book_sectors[asset]
            donors[sector].append((asset, weight))

        for donor, holdings in sorted(donors.items()):
            source = fsum(weight for _, weight in holdings)
            moved = source * TRANSFER
            reduced = book | {asset: weight * (1.0 - TRANSFER) for asset, weight in holdings}
            actions.append(_make_action(day, "cash", donor, None, moved, source, reduced, start_equity))
            for recipient, basket in sorted(baskets.items()):
                if donor == recipient:
                    continue
                basket_total = fsum(basket.values())
                reallocated = dict(reduced)
                for asset, weight in basket.items():
                    reallocated[asset] = reallocated.get(asset, 0.0) + moved * weight / basket_total
                actions.append(_make_action(day, "rotate", donor, recipient, moved, source, reallocated, start_equity))
                if abs(actions[-1]["equity_weight"] - start_equity) > 1e-12:
                    raise ValueError("T7 industry rotation changed total equity")

        yield dict(
            decision_at=day["decision_at"], entry_at=day["entry_at"], valuation_at=day["valuation_at"],
            end_at=day["end_at"], label_available_at=day["end_at"],
            joint_signal=day["joint_signal"], feature_asof_at=day.get("feature_asof_at"),
            market_features=day["market_features"] | {"reference_equity": start_equity,
                                                       "reference_sector_count": float(len(donors))},
            actions=actions,
        )
        previous = normal
        if normal["allocation_status"] == "allocated":
            book = {asset: weight for asset, weight in normal["asset_weights"].items() if weight > 0}
            book_sectors = {asset: day["universe"][asset] for asset in book}


def _recipe(project, cutoff):
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("T7 defensive study exceeds the development cutoff")
    source_binding = t7_defense_inputs.freeze(project, cutoff)
    return dict(
        target="T7", mode=MODE, cutoff=cutoff, scope=SCOPE, source_binding=source_binding,
        first_train_dates=pipeline.CONFIG["first_train_dates"], fold_dates=pipeline.CONFIG["fold_dates"],
        allocation=dict(
            reference="prior decision normal equity target, hypothetically in place at current open; "
                      "carry through missing days; first decision starts in cash",
            T2_T3_baseline=BASELINE, maximum_industry_weight=None,
            source_amount="25% of existing source sleeve; proportional within source",
            transfer_fraction=TRANSFER,
            rotate="same equity weight as hold; buy the destination's current positive linear T3 basket",
            cash="sell the same source and amount; retain the proceeds as zero-yield USD cash",
            clock="decision at 10:30 ET; three actions marked from next open through five closes",
            execution="counterfactual gross weight paths; single-handoff trading cost sensitivity",
        ),
        optimization=t7_defense_fit.protocol(), evaluation=t7_defense_eval.protocol(),
        costs=account.COST_SCENARIOS,
        evidence="exploratory development; underlying earlier T7 period seen; no independent holdout",
        implementation={name: storage.file_hash(module.__file__) for name, module in (
            ("study", sys.modules[__name__]), ("fit", t7_defense_fit), ("inputs", t7_defense_inputs),
            ("evaluation", t7_defense_eval), ("hierarchy", t7_hierarchy), ("position", t7_position))},
    )


def _verify(output, run_id):
    layout.check_tree(output)
    receipt = storage.read(output / "receipt.json")
    expected = {"folds.jsonl", "decisions.jsonl", "targets.jsonl"}
    if (receipt["run_id"] != run_id or set(receipt["files"]) != expected
            or any(storage.file_hash(output / name) != digest for name, digest in receipt["files"].items())):
        raise ValueError("T7 defensive output failed identity or integrity verification")
    return receipt


def _public_row(row):
    return {**row, "actions": [{k: v for k, v in a.items() if k != "weights"} for a in row["actions"]]}


def _proposal(row, action, run_id):
    equity = min(action["equity_weight"], 1.0)
    target = dict(schema=t7_position.SCHEMA, account_id="t7-defense-reference", as_of=row["decision_at"],
                  method=MODE, asset_weights=action["weights"], equity_weight=equity,
                  cash_weight=1.0 - equity, action_id=action["action_id"], action_kind=action["kind"],
                  donor=action["donor"], recipient=action["recipient"], transfer=action["delta_weight"],
                  chosen=action["action_id"] == row["chosen_action_id"], fold=row["fold"], run_id=run_id,
                  scope=SCOPE, available_at=row["decision_at"])
    return t7_position.validate_target(target, account_id=target["account_id"], decision_at=target["as_of"])


def _build(folder, run_id, recipe, sessions, meter):
    results = []
    fold_count = round_count = stored_targets = 0
    with (folder / "folds.jsonl").open("wb") as folds, (folder / "targets.jsonl").open("wb") as targets:
        for fold, rows in t7_defense_fit.fit(sessions, first_train_dates=recipe["first_train_dates"],
                                             fold_dates=recipe["fold_dates"]):
            folds.write(storage.encode(fold) + b"\n")
            fold_count += 1
            round_count += len(fold["rounds"])
            for row in rows:
                by_id = {a["action_id"]: a for a in row["actions"]}
                chosen = row["chosen_action_id"]
                paired = row.get("paired") or {}
                ids = {"hold", chosen}
                ids.update(value for value in paired.values() if isinstance(value, str) and value in by_id)
                for action_id in sorted(ids & by_id.keys()):
                    targets.write(storage.encode(_proposal(row, by_id[action_id], run_id)) + b"\n")
                    stored_targets += 1
                results.append(row)
            print(f"T7 defense fold {fold_count}: {len(fold['rounds'])} rounds recorded", file=sys.stderr, flush=True)
    if not fold_count or round_count != 3 * fold_count:
        raise ValueError("T7 defense lacks verified three-round forward validation")
    evaluation = t7_defense_eval.summarize(results)
    storage.write_lines(folder / "decisions.jsonl", (_public_row(row) for row in results))
    names = ("folds.jsonl", "decisions.jsonl", "targets.jsonl")
    coverage = Counter()
    for row in sessions:
        coverage["decision_dates"] += 1
        coverage["joint_signal_dates"] += bool(row["joint_signal"])
        if row["actions"][0]["initial_equity"] > 0:
            coverage["held_equity_dates"] += 1
        if any(a["kind"] == "rotate" for a in row["actions"]):
            coverage["rotation_available_dates"] += 1
    storage.write(folder / "receipt.json", dict(
        run_id=run_id, target="T7", mode=MODE, scope=SCOPE, cutoff=recipe["cutoff"],
        status="defensive_weight_study_scored", first_decision=sessions[0]["decision_at"],
        last_decision=sessions[-1]["decision_at"], coverage=dict(coverage), folds=fold_count,
        rounds_completed=round_count, rounds_per_fold=3, validation_dates=len(results), targets=stored_targets,
        file_schema="defensive-weight-counterfactual-v1",
        evaluation=evaluation, files={name: storage.file_hash(folder / name) for name in names},
        resources=meter.snapshot(),
    ))


def command(action):
    project, cutoff = pipeline.LAYOUT, pipeline.CUTOFF
    try:
        recipe = _recipe(project, cutoff)
    except (OSError, KeyError, ValueError) as exc:
        return dict(target="T7", mode=MODE, status="blocked_on_source_metadata",
                    observation_rows_read=0, reason=str(exc)), 2
    run_id = storage.digest(recipe)
    training = project.path("training", SCOPE, ROLE, "defense", run_id)
    output = project.path("results", SCOPE, ROLE, "defense", run_id)
    path = output / "receipt.json"
    registration = training / "registration.json"
    state = dict(target="T7", mode=MODE, run_id=run_id, cutoff=cutoff, registration=str(registration),
                 receipt=str(path))
    if action == "status":
        result = _verify(output, run_id) if path.is_file() else None
        status = "completed" if result else "registered" if registration.is_file() else "ready_to_register"
        return dict(state, status=status, observation_rows_read=0, publication=result), 0
    meter = JobMeter()
    with study.track(pipeline._study_scope(SCOPE), "fit", {"protocol": recipe, "cutoff": cutoff}) as trial:
        storage.publish(training, lambda pending: storage.write(pending / "registration.json", recipe))
        if storage.digest(storage.read(registration)) != run_id:
            raise ValueError("T7 defensive study registration differs from the planned recipe")
        print(f"T7 defensive study registered: {run_id} (attempt {trial.attempt})", file=sys.stderr, flush=True)
        if not path.is_file():
            days = t7_defense_inputs.read_sessions(project, cutoff, recipe["source_binding"])
            sessions = list(_samples(days))
            print(f"T7 defensive study observations ready: {len(sessions)} decision dates", file=sys.stderr, flush=True)
            storage.publish(output, lambda folder: _build(folder, run_id, recipe, sessions, meter))
        result = _verify(output, run_id)
        trial.result = dict(run_id=run_id, receipt=str(path), rounds=result["rounds_completed"], folds=result["folds"])
    return dict(state, status="completed", attempt=trial.attempt, publication=result), 0
