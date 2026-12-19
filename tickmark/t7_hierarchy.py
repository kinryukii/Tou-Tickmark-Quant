"""Development-only T7 allocation from frozen market, sector and stock forecasts."""
from collections import Counter, defaultdict
from math import exp2, fsum, isfinite
from random import Random
import sys

from . import data, layout, pipeline, storage, study, t7_hierarchy_fit, t7_hierarchy_inputs, t7_position
from .resources import JobMeter


ROLE = "t7_position"
MODE = "t7-three-layer-v1"
SCOPE = "development"


def _target(day, weights, requested, budgets, cash_reasons, action):
    equity = min(fsum(weights.values()), 1.0)
    return dict(schema=t7_position.SCHEMA, account_id="t7-hierarchy-research",
                as_of=day["decision_at"], method=MODE, asset_weights=weights,
                equity_weight=equity, cash_weight=1.0 - equity,
                requested_equity_budget=requested, sector_budgets=budgets,
                cash_reasons=cash_reasons, allocation_status=action)


def market_equity(market, params):
    if params["market_mode"] == "fixed":
        return params["fixed_equity"]
    return None if market is None else min(1.0, max(0.0, market / params["market_threshold"]))


def direction_budgets(equity, sectors, params):
    if not sectors:
        return {}
    peak = max(sectors.values())
    if params["sector_mode"] == "equal":
        shares = dict.fromkeys(sectors, 1.0)
    else:
        shares = {s: exp2((score - peak) / params["sector_scale"]) for s, score in sectors.items()}
    denominator = fsum(shares.values())
    return {s: equity * share / denominator for s, share in shares.items()}


def allocate(day, params, previous=None):
    market, sectors, universe, scores = (day[k] for k in ("market", "sectors", "universe", "scores"))
    equity = market_equity(market, params)

    weights = dict.fromkeys(universe, 0.0)
    eligible = defaultdict(dict)
    for asset, sector in universe.items():
        if sector in sectors and asset in scores:
            eligible[sector][asset] = scores[asset]

    reason = None
    if equity is None:
        reason = "missing_market"
    elif equity and not sectors:
        reason = "missing_sectors"
    elif equity and not eligible:
        reason = "missing_stocks"
    if reason:
        if previous is not None:
            weights.update({a: w for a, w in previous["asset_weights"].items() if w > 0})
        held_cash = 1.0 - min(fsum(weights.values()), 1.0)
        return _target(day, weights, equity, {}, {"held_cash": held_cash}, reason)
    if not equity:
        return _target(day, weights, equity, {}, {"market": 1.0}, "allocated")

    budgets = direction_budgets(equity, sectors, params)
    cash = {"market": 1.0 - equity, "no_scores": 0.0, "no_positive_scores": 0.0}
    mode = params["stock_mode"]
    for sector, budget in budgets.items():
        members = eligible.get(sector, {})
        if not members:
            cash["no_scores"] += budget
            continue
        positives = {a: score for a, score in members.items() if score > 0}
        if mode == "all_equal":
            strength = dict.fromkeys(members, 1.0)
        elif not positives:
            cash["no_positive_scores"] += budget
            continue
        elif mode == "positive_equal":
            strength = dict.fromkeys(positives, 1.0)
        elif mode == "positive_rank":
            tied = defaultdict(list)
            for asset, score in positives.items():
                tied[score].append(asset)
            strength = {}
            first = 1
            for score in sorted(tied):
                assets = tied[score]
                strength.update(dict.fromkeys(assets, first + (len(assets) - 1) / 2))
                first += len(assets)
        else:
            largest = max(positives.values())
            strength = {a: (score / largest) ** params["stock_exponent"] for a, score in positives.items()}
        total = fsum(strength.values())
        weights.update({a: budget * share / total for a, share in strength.items()})
    return _target(day, weights, equity, budgets, cash, "allocated")


def _availability(project, cutoff):
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("T7 development cutoff is later than the project hard stop")
    return t7_hierarchy_inputs.freeze(project, cutoff)


def _recipe(cutoff, binding):
    return dict(target="T7", mode=MODE, cutoff=cutoff, source_binding=binding, scope=SCOPE,
                first_train_dates=pipeline.CONFIG["first_train_dates"],
                fold_dates=pipeline.CONFIG["fold_dates"],
                optimization=t7_hierarchy_fit.protocol(),
                decision_clock="10:30 America/New_York",
                position_rules=dict(market="cash-relative, long-only, no leverage",
                                    industry="primary industry only; no cap",
                                    zero_budget="go to cash even if other signals are absent",
                                    missing_layer="carry latest target as holdings proxy; start in cash",
                                    cash="unused or unscorable sleeves stay in cash"),
                outcome_rules=dict(metric="paired mean gross return per decision window",
                                   uncertainty="one-sided 95% moving block bootstrap; 5 consecutive decision rows",
                                   adoption="development comparison only"),
                implementation={name: storage.file_hash(module.__file__) for name, module in
                                (("study", sys.modules[__name__]), ("fit", t7_hierarchy_fit),
                                 ("inputs", t7_hierarchy_inputs), ("position", t7_position))})


def _verified(folder, job):
    layout.check_tree(folder)
    receipt = storage.read(folder / "receipt.json")
    required = {"folds.jsonl", "targets.jsonl", "paired_returns.jsonl"}
    if (receipt["run_id"] != job or set(receipt["files"]) != required
            or any(storage.file_hash(folder / name) != digest for name, digest in receipt["files"].items())):
        raise ValueError("T7 development publication failed verification")
    return receipt


def _paired(rows, method, reference):
    values = []
    for row in rows:
        scores = row["gross_returns"]
        a, b = scores[method], scores[reference]
        values.append(None if a is None or b is None else (a, b))
    paired = [pair for pair in values if pair is not None]
    if not paired:
        return dict(paired_days=0)
    n = len(paired)
    delta = [None if pair is None else pair[0] - pair[1] for pair in values]
    result = dict(paired_days=n, mean_candidate=fsum(a for a, _ in paired) / n,
                  mean_reference=fsum(b for _, b in paired) / n,
                  mean_difference=fsum(x for x in delta if x is not None) / n,
                  one_sided_95_lower=None)
    if n >= 20:
        rng = Random(20261205)
        means = []
        for _ in range(1500):
            draw = []
            for _ in range((len(values) + 4) // 5):
                start = rng.randrange(len(values))
                draw.extend(delta[(start + i) % len(values)] for i in range(5))
            available = [x for x in draw[:len(values)] if x is not None]
            if available:
                means.append(fsum(available) / len(available))
        if means:
            result["one_sided_95_lower"] = sorted(means)[int(0.05 * len(means))]
    return result


def _build(folder, recipe, job, sessions, meter):
    coverage = Counter()
    complete_assets = set()
    for day in sessions:
        year = day["decision_at"][:4]
        coverage[year, "decision_days"] += 1
        for asset, sector in day["universe"].items():
            coverage[year, "listed_rows"] += 1
            if sector not in day["sectors"] or asset not in day["scores"] or day["market"] is None:
                continue
            coverage[year, "three_layer_rows"] += 1
            complete_assets.add(asset)
            if asset in day["returns"]:
                coverage[year, "three_layer_with_return_rows"] += 1
        coverage[year, "three_layer_days"] += int(day["market"] is not None and any(
            sector in day["sectors"] and asset in day["scores"] for asset, sector in day["universe"].items()))
    print(f"T7 qualified data scan complete: {len(sessions)} decision clocks", file=sys.stderr, flush=True)
    folds = []
    paired = []
    target_count = 0
    pauses = Counter()
    with (folder / "folds.jsonl").open("wb") as fold_file, (folder / "targets.jsonl").open("wb") as target_file:
        for fit, rows in t7_hierarchy_fit.fit(sessions, allocate=allocate,
                                             first_train_dates=recipe["first_train_dates"],
                                             fold_dates=recipe["fold_dates"]):
            folds.append(fit)
            fold_file.write(storage.encode(fit) + b"\n")
            for row in rows:
                for variant, target in row["targets"].items():
                    t7_position.validate_target(target, account_id="t7-hierarchy-research",
                                                decision_at=row["decision_at"])
                    proposal = dict(target, variant=variant, fold=fit["fold"],
                                    run_id=job, scope=SCOPE, available_at=row["decision_at"])
                    target_file.write(storage.encode(proposal) + b"\n")
                    target_count += 1
                    if target["allocation_status"] != "allocated":
                        pauses[variant] += 1
                paired.append({k: v for k, v in row.items() if k != "targets"})
            print(f"T7 outer fold {fit['fold']} recorded: {len(fit['rounds'])} rounds",
                  file=sys.stderr, flush=True)
    if not folds or not paired:
        raise ValueError("T7 has no forward validation paths with sufficient mature training dates")
    storage.write_lines(folder / "paired_returns.jsonl", paired)
    reports = {f"{a}_vs_{b}": _paired(paired, a, b) for a, b in
               (("optimized", "baseline"), ("baseline", "fixed_t1"), ("baseline", "equal_sectors"),
                ("positive_equal", "all_scored_equal"), ("baseline", "positive_equal"),
                ("optimized", "legacy_fixed_equal"))}
    for variant in ("optimized", "baseline"):
        reports[f"oos_{variant}_pauses"] = pauses[variant]
    years = {year: {kind: count for (candidate_year, kind), count in sorted(coverage.items())
                    if candidate_year == year} for year in sorted({y for y, _ in coverage})}
    files = {name: storage.file_hash(folder / name)
             for name in ("folds.jsonl", "targets.jsonl", "paired_returns.jsonl")}
    storage.write(folder / "receipt.json", dict(
        run_id=job, target="T7", mode=MODE, scope=SCOPE, cutoff=recipe["cutoff"],
        status="development_weights_scored", data_days=len(sessions),
        first_decision=sessions[0]["decision_at"], last_decision=sessions[-1]["decision_at"],
        first_outer_decision=paired[0]["decision_at"], last_outer_decision=paired[-1]["decision_at"],
        three_layer_assets=len(complete_assets), coverage_by_year=years, outer_folds=len(folds),
        optimization_rounds_per_fold=5, rounds_completed=sum(len(f["rounds"]) for f in folds),
        oos_days=len(paired), target_rows=target_count, comparisons=reports, files=files,
        resources=meter.snapshot(), account_execution="out_of_scope_for_weight_study"))


def command(action):
    project, cutoff = pipeline.LAYOUT, pipeline.CUTOFF
    try:
        binding = _availability(project, cutoff)
        recipe = _recipe(cutoff, binding)
    except (OSError, KeyError, ValueError) as exc:
        return dict(target="T7", mode=MODE, status="blocked_on_source_metadata",
                    observation_rows_read=0, reason=str(exc)), 2
    job = storage.digest(recipe)
    training = project.path("training", SCOPE, ROLE, "hierarchy", job)
    output = project.path("results", SCOPE, ROLE, "hierarchy", job)
    registration = training / "registration.json"
    path = output / "receipt.json"
    state = dict(target="T7", mode=MODE, run_id=job, cutoff=cutoff,
                 registration=str(registration), receipt=str(path))
    if action == "status":
        result = _verified(output, job) if path.is_file() else None
        status = "completed" if result else "registered" if registration.is_file() else "ready_to_register"
        return dict(state, status=status, observation_rows_read=0, publication=result), 0
    meter = JobMeter()
    with study.track(pipeline._study_scope(SCOPE), "fit", {"protocol": recipe, "cutoff": cutoff}) as trial:
        storage.publish(training, lambda p: storage.write(p / "registration.json", recipe))
        if storage.digest(storage.read(registration)) != job:
            raise ValueError("T7 study registration does not match the frozen recipe")
        print(f"T7 registered run {job} (attempt {trial.attempt})", file=sys.stderr, flush=True)
        if not path.is_file():
            sessions = tuple(t7_hierarchy_inputs.read_sessions(project, cutoff, binding))
            storage.publish(output, lambda p: _build(p, recipe, job, sessions, meter))
        receipt = _verified(output, job)
        trial.result = dict(run_id=job, receipt=str(path), outer_folds=receipt["outer_folds"],
                            optimization_rounds=receipt["rounds_completed"])
    return dict(state, status="completed", publication=receipt, attempt=trial.attempt), 0
