"""T7 long-only target weights. The historical volume model has its own contract."""
import hashlib
import json
import re
from collections import defaultdict
from contextlib import ExitStack
from decimal import Decimal, InvalidOperation
from itertools import groupby
from pathlib import Path

from . import account, data, layout, storage

SCHEMA = "t7-position-v1"
MANIFEST = "tickmark-t7-position-delivery-v1.json"
ROLE = "t7_position"
METHODS = ("equal", "rank_tilt")
BUDGET_MODES = ("fixed", "dynamic")
THEORY_MODES = ("proportional", "v1")
THEORY_VARIANTS = tuple(f"{m}_equal" for m in THEORY_MODES)
VARIANTS = tuple(f"{mode}_{method}" for mode in BUDGET_MODES for method in METHODS) + THEORY_VARIANTS
POSITION_COSTS = {**account.COST_SCENARIOS, "zero": {"slippage_bps": "0", "fee_bps": "0"}}
SOURCES = ("account", "universe", "T1", "T2", "T3", "T6")
TOLERANCE = Decimal("1e-12")
PROVIDED_BUDGET = "provided_equity_budget_v1"
STRESS_BUDGET = "stress_loss_budget_v1"
DIRECTION_BUDGET = "t12_direction_budget_v1"


def _name(value):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("expected a nonempty identifier")
    return value


def _number(value):
    if isinstance(value, bool):
        raise ValueError("boolean score or weight")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("invalid numeric score or weight") from None
    if not number.is_finite():
        raise ValueError("nonfinite score or weight")
    return number


def _weight(value):
    number = _number(value)
    if not 0 <= number <= 1:
        raise ValueError("account weights must be in [0,1]")
    return number


def _stamp(value):
    if not isinstance(value, str):
        raise ValueError("expected an ISO timestamp with timezone")
    return data._stamp(value)


def validate_target(proposal, *, account_id, decision_at):
    """Validate a proposal at its account decision clock; clock equivalents use UTC."""
    if not isinstance(proposal, dict) or proposal.get("schema") != SCHEMA:
        raise ValueError("invalid T7 position schema")
    if proposal.get("account_id") != _name(account_id):
        raise ValueError("T7 target belongs to a different account")
    if _stamp(proposal.get("as_of")) != _stamp(decision_at):
        raise ValueError("T7 target belongs to a different decision")
    _name(proposal.get("method"))
    weights = proposal.get("asset_weights")
    if not isinstance(weights, dict):
        raise ValueError("expected per-asset weights")
    total = account.ZERO
    for asset, weight in weights.items():
        _name(asset)
        total += _weight(weight)
    equity = _weight(proposal.get("equity_weight"))
    cash = _weight(proposal.get("cash_weight"))
    if abs(total - equity) > TOLERANCE or abs(cash + equity - 1) > TOLERANCE:
        raise ValueError("stock weights must match equity, and equity plus cash must equal one")
    return proposal


def make_target(account_id, as_of, scores, *, equity_budget=1.0, method="equal", sectors=None, direction_budgets=None):
    """Equal baseline or positive-score rank tilt, with the same investable sleeves.

    Within each sleeve the lowest positive name gets rank 1, tied names share
    their mean rank. Normalizing ranks preserves the funded sleeve budget.
    """
    _name(account_id)
    as_of = _stamp(as_of)
    if method not in METHODS or not isinstance(scores, dict):
        raise ValueError("invalid T7 method or score map")
    if sectors is not None:
        if not isinstance(sectors, dict) or sectors.keys() != scores.keys():
            raise ValueError("sector identities must cover exactly the investable universe")
        for name in sectors.values():
            _name(name)
    values = {_name(asset): None if value is None else _number(value) for asset, value in scores.items()}
    weights = account.sleeve_budgets(values, _weight(equity_budget), sectors, direction_budgets=direction_budgets)
    if method == "rank_tilt":
        sleeves = defaultdict(list)
        for asset, weight in weights.items():
            if weight > 0:
                sleeves[sectors[asset] if sectors is not None else None].append(asset)
        for assets in sleeves.values():
            assets.sort(key=values.__getitem__)
            sleeve_weight = sum(weights[a] for a in assets)
            ranks_sum = len(assets) * (len(assets) + 1) // 2
            first = 1
            for _, tied in groupby(assets, key=values.__getitem__):
                names = list(tied)
                mean_rank = Decimal(2 * first + len(names) - 1) / 2
                for asset in names:
                    weights[asset] = sleeve_weight * mean_rank / ranks_sum
                first += len(names)
    equity = min(account.ONE, sum(weights.values(), account.ZERO))
    proposal = dict(schema=SCHEMA, account_id=account_id, as_of=as_of, method=method,
                    equity_weight=float(equity), cash_weight=float(1 - equity),
                    asset_weights={a: float(w) for a, w in weights.items()})
    if any(v is None for v in values.values()):
        proposal["unavailable_assets"] = sorted(a for a,v in values.items() if v is None)
    if direction_budgets is not None:
        proposal["direction_budgets"] = {k: float(v) for k, v in direction_budgets.items()}
        proposal["unallocated_equity"] = float(max(account.ZERO, _weight(equity_budget)-equity))
        proposal["unavailable_assets"] = sorted(a for a, score in values.items()
                                                if score is None or sectors[a] not in direction_budgets)
    return validate_target(proposal, account_id=account_id, decision_at=as_of)


def _budget_policy(manifest):
    policy = manifest.get("dynamic_budget_policy", {"rule": PROVIDED_BUDGET})
    if not isinstance(policy, dict):
        raise ValueError("invalid T7 dynamic budget policy")
    if policy.get("rule") == PROVIDED_BUDGET and set(policy) == {"rule"}:
        return policy
    if policy.get("rule") == DIRECTION_BUDGET:
        if (set(policy) != {"rule", "market_asset", "market_threshold", "max_equity_weight",
                            "sector_scale", "directions", "themes"} or policy["market_asset"] not in ("SPY", "QQQ")):
            raise ValueError("Incomplete T1/T2 allocation policy")
        from . import t3_history, t3_peer_groups
        for key, universe in (("directions", t3_history.ETFS), ("themes", t3_peer_groups.ANCHORS)):
            names = policy[key]
            if not isinstance(names, list) or len(set(names)) != len(names) or set(names)-set(universe):
                raise ValueError("Unknown or repeated direction")
        if not policy["directions"] or (policy["themes"] and "XLK" not in policy["directions"]):
            raise ValueError("Technology budgets require an explicit funded parent")
        _weight(policy["max_equity_weight"])
        for key in ("market_threshold", "sector_scale"):
            if _number(policy[key]) <= 0:
                raise ValueError("T1/T2 allocation scales must be positive")
        return policy
    if policy.get("rule") != STRESS_BUDGET or set(policy) != {
        "rule", "nav_loss_budget", "max_equity_weight", "stress_reference"
    }:
        raise ValueError("unknown or incomplete T7 dynamic budget policy")
    _weight(policy["nav_loss_budget"])
    _weight(policy["max_equity_weight"])
    _name(policy["stress_reference"])
    return policy


def _unique_values(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate key in T7 allocation input")
    return values


def technology_assignments(row, themes):
    """One budget destination for each investable XLK nomination, never a guessed theme."""
    from . import t3_peer_groups
    if len(set(themes)) != len(themes) or set(themes) - set(t3_peer_groups.ANCHORS):
        raise ValueError("Unknown or repeated allocation theme")
    sectors, scores = row["sectors"], row.get("scores")
    required = {a for a, sector in sectors.items() if sector == "XLK"
                and (scores is None or (scores.get(a) is not None and _number(scores[a]) > 0))}
    assigned = row.get("technology_groups", {})
    if not isinstance(assigned, dict) or not required <= assigned.keys():
        raise ValueError("Missing unique technology assignment for an XLK nomination")
    if any(sectors.get(a) != "XLK" or name not in themes for a, name in assigned.items()):
        raise ValueError("Unknown theme or assignment outside XLK")
    if assigned and scores is not None:
        _name(row.get("technology_source"))
        if _stamp(row.get("technology_available_at")) > _stamp(row["available_at"]):
            raise ValueError("Technology assignment unavailable at the decision")
    return assigned


def _verified_states(project, key, sources, scope, cutoff):
    """Authenticate contexts against the dated T12 release once, not row-supplied ages."""
    from . import t12_backtest as preset, t12_backtest_signals as signals
    if scope != preset.SCOPE or cutoff != signals.END:
        raise ValueError("Shared development release must match the T7 scope and cutoff")
    spec, calendar, _ = preset.load(project, key)
    if spec["sources"] != {k: sources[k] for k in ("T1", "T2")}:
        raise ValueError("Different T1/T2 release than the T7 manifest")
    return {day["as_of"]: storage.digest(dict(day, sources=spec["sources"]))
            for day in signals.read(project, key, spec, calendar)}


def _nomination_groups(row):
    groups = {s: [] for s in sorted(set(row["sectors"].values()))}
    for asset, score in sorted(row["scores"].items()):
        if score is not None:
            groups[row["sectors"][asset]].append([asset, _number(score) > 0])
    return groups


def _directions(policy, row, sources, input_at, cutoff=data.HARD_STOP, *, verified_states=None):
    """T7.1 and T7.2 use the existing hierarchy equations, without modifying T1--T3 outputs."""
    from . import t7_hierarchy
    cutoff = min(data._day(cutoff), data.HARD_STOP)
    state = row["allocation_context"]
    context_id = storage.digest(state)
    if verified_states is not None and verified_states.get(state["as_of"]) != context_id:
        raise ValueError("Allocation context differs from the verified T1/T2 calendar or signals")
    if (state["sources"] != {k: sources[k] for k in ("T1", "T2")}
            or _stamp(state["as_of"]) != _stamp(row["as_of"]) or _stamp(state["as_of"]) > input_at):
        raise ValueError("Mismatched T1/T2 source or decision clock")
    forecast = state["T1"]["forecasts"].get(policy["market_asset"])
    market = None
    if forecast is not None:
        forecast_at = _stamp(forecast["decision_at"])
        if (forecast_at > input_at or forecast_at[:10] != input_at[:10]
                or not input_at < _stamp(forecast["execution_start"]) <= _stamp(forecast["end_at"])
                or _stamp(forecast["end_at"])[:10] >= cutoff):
            raise ValueError("Unavailable or misaligned T1 forecast")
        if forecast["own_return_5d"] is not None:
            market = float(_number(forecast["own_return_5d"]))
    params = dict(market_mode="forecast", market_threshold=float(policy["market_threshold"]),
                  sector_mode="rank", sector_scale=float(policy["sector_scale"]))
    target = t7_hierarchy.market_equity(market, params)
    equity = min(_weight(policy["max_equity_weight"]), _weight(target or 0))
    sectors = dict(row["sectors"])
    missing = []

    def allocate(parent, names, ranks):
        if not set(names) <= ranks.keys():
            missing.extend(sorted(set(names)-ranks.keys()))
            return {}
        scores = {k: float(_number(ranks[k])) for k in names}
        shares = t7_hierarchy.direction_budgets(1., scores, params)
        left, result = parent, {}
        for k, weight in shares.items():
            result[k] = min(left, parent * _weight(weight))
            left -= result[k]
        return result

    industry = state["T2"]["industry"]
    if industry is not None:
        decision = _stamp(industry["decision_at"])
        age = industry["age_sessions"]
        if (decision > input_at or type(age) is not int or age not in (0, 1)
                or industry.get("session", decision[:10]) != decision[:10]
                or (age == 0 and decision[:10] != input_at[:10])
                or (age == 1 and verified_states is None)):
            raise ValueError("Unavailable industry snapshot")
    budgets = allocate(equity, policy["directions"], industry["ranks"] if industry else {})
    parent = dict(budgets)
    if policy["themes"]:
        tech = state["T2"]["technology"]
        if tech and (not _stamp(tech["decision_at"]) <= input_at < _stamp(tech["execution_start"])
                     or _stamp(tech["decision_at"])[:10] != input_at[:10]
                     or not _stamp(tech["execution_start"]) <= _stamp(tech["end_at"])
                     or _stamp(tech["end_at"])[:10] >= cutoff):
            raise ValueError("Unavailable technology snapshot")
        if tech and forecast and any(_stamp(tech[k]) != _stamp(forecast[k]) for k in ("execution_start", "end_at")):
            raise ValueError("T1/T2 execution windows differ")
        assigned = technology_assignments(row, policy["themes"])
        sectors.update(assigned)
        if "XLK" in budgets:
            quota = budgets.pop("XLK")
            themes = tech["hier_excess_xlk"]["themes"] if tech else {}
            budgets.update(allocate(quota, policy["themes"], themes))
    if market is None:
        budgets = {}
    reasons = {}
    if market is None:
        reasons["market"] = "missing_forecast"
    elif equity == 0:
        reasons["market"] = "zero_equity_budget"
    for name in missing:
        reasons[name] = "missing_rank"
    for name, amount in budgets.items():
        scores = [v for a, v in row.get("scores", {}).items() if sectors.get(a) == name and v is not None]
        if amount and not any(_number(v) > 0 for v in scores):
            reasons[name] = "nonpositive_nomination" if scores else "missing_nomination"
    evidence = dict(allocation_context_id=context_id, missing_market=market is None, cash_reasons=reasons,
                    missing_directions=missing, parent_budgets={k: float(v) for k,v in parent.items()},
                    equity_limit=float(policy["max_equity_weight"]))
    if policy["themes"] and row.get("technology_groups"):
        evidence.update(technology_groups=assigned, technology_source=row.get("technology_source"),
                        technology_available_at=row.get("technology_available_at"))
    return equity, evidence, sectors, budgets


def _dynamic_budget(policy, row, sources, input_at):
    if policy["rule"] == PROVIDED_BUDGET:
        return _weight(row.get("equity_budget")), {}
    stress = row.get("full_equity_stress")
    if not isinstance(stress, dict):
        raise ValueError("missing full-equity stress input")
    if (stress.get("account_id") != row["account_id"]
            or stress.get("account_source") != sources["account"]
            or stress.get("t6_source") != sources["T6"]
            or stress.get("stress_reference") != policy["stress_reference"]):
        raise ValueError("stress input must match the frozen account, T6 and reference portfolio/scenario")
    as_of = _stamp(stress.get("as_of"))
    available = _stamp(stress.get("available_at"))
    if not as_of <= available <= input_at:
        raise ValueError("stress information was not available at the frozen input clock")
    loss = _weight(stress.get("loss_fraction"))
    budget = _weight(policy["nav_loss_budget"])
    cap = _weight(policy["max_equity_weight"])
    if budget == 0:
        equity = account.ZERO
    elif loss == 0 or budget >= cap * loss:
        equity = cap
    else:
        equity = budget / loss
    return equity, {"stress_as_of": as_of, "stress_available_at": available, "full_equity_loss": float(loss)}


def _delivery(root, cutoff, kind, manifest_name=MANIFEST):
    if data._day(cutoff) > data.HARD_STOP:
        raise ValueError("T7 cutoff exceeds development boundary")
    manifest = storage.read(layout.safe_child(root, manifest_name))
    if manifest["schema"] != SCHEMA or manifest["kind"] != kind:
        raise ValueError("wrong T7 position delivery schema or kind")
    limit = min(data._day(manifest["exclusive_cutoff"]), cutoff)
    sources = manifest["sources"]
    for key in SOURCES:
        _name(sources[key])
    _weight(manifest["fixed_equity_budget"])
    if "theory" in manifest:
        from . import t7_theory
        t7_theory.validate(manifest)
    _budget_policy(manifest)
    if "planning" in manifest:
        from . import t7_plan
        t7_plan.validate_delivery(manifest["planning"], sources)
    parts = []
    seen = set()
    for part in manifest["partitions"]:
        path = Path(part["path"])
        if path.parts[:-1] != ("training-input", ROLE) or path.suffix != ".jsonl":
            raise ValueError("invalid T7 position partition location")
        bounds = tuple(data._day(part[k]) for k in ("first", "last", "last_knowledge_date"))
        match = data.PARTITION_NAME.fullmatch(path.stem)
        if not match or match.groups() != bounds or not bounds[0] <= bounds[1] <= bounds[2] or path in seen:
            raise ValueError("invalid or duplicate T7 physical partition")
        seen.add(path)
        if bounds[0] >= limit:
            continue
        if bounds[2] >= limit:
            raise ValueError("physically split T7 partition at development cutoff before reading")
        location = layout.safe_child(root, *path.parts)
        if not re.fullmatch("[0-9a-f]{64}", part["sha256"]) or not location.is_file():
            raise ValueError("missing T7 partition or checksum")
        parts.append((location, part))
    if not parts:
        raise ValueError("no admitted pre-cutoff T7 partitions")
    return manifest, parts, limit


def _variants(delivery):
    return (("equal",), THEORY_MODES) if "theory" in delivery else (METHODS, BUDGET_MODES)


def _publish(project, scope, delivery, parts, limit):
    from . import t7_plan
    policy = _budget_policy(delivery)
    methods, modes = _variants(delivery)
    recipe = {"schema": SCHEMA, "methods": list(methods), "budget_modes": list(modes),
              "scope": scope, "available_at_basis": "decision_clock_asof_rule", "dynamic_budget_policy": policy,
              "cutoff": limit, "delivery_id": storage.digest(delivery),
              "implementation": [storage.file_hash(module.__file__) for module in (t7_plan, account)] + [storage.file_hash(__file__)]}
    if policy["rule"] == DIRECTION_BUDGET:
        from . import t7_hierarchy, t12_backtest, t12_backtest_signals
        recipe["implementation"].extend(storage.file_hash(m.__file__) for m in
                                         (t7_hierarchy, t12_backtest, t12_backtest_signals))
    if "theory" in delivery:
        from . import t7_theory
        recipe["implementation"].append(storage.file_hash(t7_theory.__file__))
    identity = storage.digest(recipe)
    folder = project.path("results", scope, ROLE, identity)
    if folder.is_dir():
        for location, part in parts:
            if storage.file_hash(location) != part["sha256"]:
                raise ValueError("T7 partition changed after freeze")

    def build(temp):
        count = 0
        seen = set()
        planning = delivery.get("planning")
        allocation_plan = verified_states = None
        with ExitStack() as files:
            out = files.enter_context((temp / "targets.jsonl").open("wb"))
            plans = files.enter_context((temp / "plans.jsonl").open("wb")) if planning else None
            for location, part in parts:
                hasher = hashlib.sha256()
                with location.open("rb") as src:
                    for line in src:
                        hasher.update(line)
                        row = json.loads(line, object_pairs_hook=_unique_values)
                        clock = _stamp(row["as_of"])
                        observed = _stamp(row["available_at"])
                        if not (part["first"] <= clock[:10] <= part["last"] and
                                observed <= clock and observed[:10] <= part["last_knowledge_date"]):
                            raise ValueError("T7 input clock violates decision or partition bounds")
                        acct = _name(row["account_id"])
                        if (acct, clock) in seen:
                            raise ValueError("duplicate T7 account decision")
                        seen.add((acct, clock))
                        if not isinstance(row["sectors"], dict):
                            raise ValueError("fixed sector budgets need the observed industry assignments")
                        if ("plan_inputs" in row) != (planning is not None):
                            raise ValueError("T7 account planning data must match the frozen delivery declaration")
                        if planning:
                            book, plan_inputs = t7_plan.read_inputs(row, planning, observed)
                        directions = None
                        assignments = row["sectors"]
                        if policy["rule"] == DIRECTION_BUDGET:
                            key = _name(row.get("allocation_plan"))
                            if allocation_plan is None:
                                allocation_plan = key
                                verified_states = _verified_states(project, key, delivery["sources"], scope, limit)
                            elif key != allocation_plan:
                                raise ValueError("T12 plan changed across T7 decisions")
                            dynamic, evidence, assignments, directions = _directions(
                                policy, row, delivery["sources"], observed, limit, verified_states=verified_states)
                            evidence["allocation_plan"] = key
                        else:
                            dynamic, evidence = _dynamic_budget(policy, row, delivery["sources"], observed)
                        budgets = (("fixed", "fixed_equity_budget", _weight(delivery["fixed_equity_budget"]), {}),
                                   ("dynamic", policy["rule"], dynamic, evidence))
                        if "theory" in delivery:
                            inputs = t7_theory.context(delivery, row)
                            directions = inputs["theory"]["budgets"]
                            budgets = [(mode, "fixed_direction_v1", _weight(delivery["fixed_equity_budget"]), inputs)
                                       for mode in modes]
                        for mode, rule, budget, inputs in budgets:
                            for method in methods:
                                membership = assignments if mode == "dynamic" else row["sectors"]
                                proposal = make_target(
                                    acct, clock, row["scores"], equity_budget=budget,
                                    method=method, sectors=membership,
                                    direction_budgets=directions if mode != "fixed" else None)
                                proposal.update(variant=f"{mode}_{method}", delivery_id=recipe["delivery_id"],
                                                run_id=identity, sources=delivery["sources"], scope=scope,
                                                available_at=clock, budget_rule=rule,
                                                direction_membership_id=storage.digest(membership),
                                                requested_equity_budget=float(budget), **inputs)
                                if mode == "fixed" and "theory" not in delivery:
                                    proposal["nomination_groups"] = _nomination_groups(row)
                                out.write(storage.encode(proposal) + b"\n")
                                if plans is not None:
                                    plans.write(storage.encode(t7_plan.make_plan(proposal, book, **plan_inputs)) + b"\n")
                        count += 1
                if hasher.hexdigest() != part["sha256"]:
                    raise ValueError("T7 partition changed after freeze")
        if not count:
            raise ValueError("T7 delivery contained no account decisions")
        n = count * len(methods) * len(modes)
        storage.write(temp / "receipt.json", dict(recipe, run_id=identity, decisions=count, targets=n,
                      sha256=storage.file_hash(temp / "targets.jsonl"), fit_count=0,
                      plan_status="plans_generated" if planning else "target_only_no_account_inputs",
                      plans=n if planning else 0, plans_sha256=storage.file_hash(temp / "plans.jsonl") if planning else None))

    created = storage.publish(folder, build)
    layout.check_tree(folder)
    receipt = storage.read(folder / "receipt.json")
    target_file = folder / "targets.jsonl"
    if receipt.get("run_id") != identity or receipt.get("sha256") != storage.file_hash(target_file):
        raise ValueError("published T7 position targets failed integrity validation")
    plan_file = folder / "plans.jsonl" if delivery.get("planning") else None
    if plan_file is not None and receipt.get("plans_sha256") != storage.file_hash(plan_file):
        raise ValueError("published T7 plans failed integrity validation")
    return dict(receipt, created=created, path=str(target_file), receipt_path=str(folder / "receipt.json"),
                plans_path=str(plan_file) if plan_file is not None else None)


def _fixture(root):
    day = "2025-02-04"
    part = Path("training-input", ROLE, f"{day}_{day}_{day}.jsonl")
    path = root / part
    path.parent.mkdir(parents=True)
    row = dict(account_id="fixture", as_of=day + "T21:05:00Z", available_at=day + "T21:00:00Z",
               full_equity_stress=dict(account_id="fixture", account_source="fixture-v1",
                                       t6_source="fixture-v1", stress_reference="fixture-full-equity-scenario",
                                       as_of=day + "T20:00:00Z", available_at=day + "T21:00:00Z", loss_fraction=0.20),
               scores={"A": 2, "B": 1, "C": 1}, sectors={"A": "X", "B": "X", "C": "Y"})
    clock = row["available_at"]
    book = account.Account(1000)
    book.order_for_target("inventory", "B", 25, 10)
    book.simulate_fill("inventory-fill", "inventory", 10, 1000, 2025, slippage_bps=0, fee_bps=0)
    planning = dict(account_source="fixture-v1", reference_source="fixture-marks-v1",
                    execution_source="fixture-limits-v1", fee_bps=0, slippage_bps=0, precision="0.000001")
    row["plan_inputs"] = dict(account_id=row["account_id"], initial_cash="1000", available_at=clock,
                             account_source=planning["account_source"], reference_source=planning["reference_source"],
                             execution_source=planning["execution_source"],
                             events=[dict(at=clock, available_at=clock, event=e) for e in book.events],
                             references={a: dict(price=10, available_at=clock) for a in row["scores"]},
                             execution_limits={})
    storage.write_lines(path, [row])
    storage.write(root / MANIFEST, dict(schema=SCHEMA, kind="synthetic", exclusive_cutoff=data.HARD_STOP,
                  dynamic_budget_policy=dict(rule=STRESS_BUDGET, nav_loss_budget=0.12, max_equity_weight=0.9,
                                             stress_reference="fixture-full-equity-scenario"),
                  fixed_equity_budget=0.8, planning=planning, sources={k: "fixture-v1" for k in SOURCES},
                  partitions=[dict(path=part.as_posix(), first=day, last=day, last_knowledge_date=day,
                                   sha256=storage.file_hash(path))]))


def command(action, *, manifest_name=MANIFEST):
    from . import pipeline, study, t7_plan
    if action not in ("status", "train", "acceptance"):
        raise ValueError("unsupported T7 position action")
    project = pipeline.LAYOUT
    synthetic = action == "acceptance"
    scope = "engineering" if synthetic else "development"
    kind = "synthetic" if synthetic else "real"
    root = project.data
    if synthetic:
        root = project.path("training", scope, "fixtures", "t7-position-" + storage.file_hash(__file__)[:16])
        storage.publish(root, _fixture)
    state = dict(target="T7", schema=SCHEMA, scope=scope, fit_count=0, ready=False, observation_rows_read=0)
    if not layout.safe_child(root, manifest_name).is_file():
        return dict(state, status="waiting_for_data", missing=[manifest_name]), (0 if action == "status" else 2)
    try:
        delivery, parts, limit = _delivery(root, pipeline.CUTOFF, kind, manifest_name)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return dict(state, status="invalid_t7_position_delivery", missing=[str(exc)]), 2
    state.update(status="manifest_ready", ready=True, cutoff=limit, delivery_id=storage.digest(delivery),
                 dynamic_budget_policy=_budget_policy(delivery), plan_inputs_declared="planning" in delivery)
    if action == "status":
        return state, 0
    methods, modes = _variants(delivery)
    plan = dict(target="T7", delivery_id=state["delivery_id"], schema=SCHEMA,
                methods=list(methods), mode="deterministic_rule", cutoff=limit,
                budget_modes=list(modes), fixed_equity_budget=delivery["fixed_equity_budget"],
                dynamic_budget_policy=state["dynamic_budget_policy"],
                implementation=[storage.file_hash(module.__file__) for module in (t7_plan, account)] + [storage.file_hash(__file__)])
    if "theory" in delivery:
        from . import t7_theory
        plan["theory"] = delivery["theory"]
        plan["implementation"].append(storage.file_hash(t7_theory.__file__))
    with study.track(project.scope("training", scope), "fit", {"protocol": plan}) as trial:
        result = _publish(project, scope, delivery, parts, limit)
        trial.result = {"run_id": result["run_id"], "fit_count": 0}
    state.pop("observation_rows_read")
    if synthetic:
        repeat = _publish(project, scope, delivery, parts, limit)
        targets = {t["variant"]: t for t in storage.read_lines(result["path"])}
        expected = {"fixed_equal": 0.2, "fixed_rank_tilt": 0.8 / 3,
                    "dynamic_equal": 0.15, "dynamic_rank_tilt": 0.2}
        if (set(targets) != set(expected) or
                any(abs(targets[k]["asset_weights"]["A"] - w) > 1e-12 for k, w in expected.items())):
            raise ValueError("T7 synthetic account weights disagree with hand calculation")
        if any(t["scope"] != "engineering" or t["available_at"] != t["as_of"]
               or (key.startswith("dynamic_") and (t["budget_rule"] != STRESS_BUDGET
                                                  or abs(t["requested_equity_budget"] - 0.6) > 1e-12))
               for key, t in targets.items()):
            raise ValueError("T7 synthetic equity budget or publication clock disagrees with its rule")
        plans = {p["variant"]: p for p in storage.read_lines(result["plans_path"])}
        fixed = plans["fixed_equal"]["legs"]
        if (set(plans) != set(expected) or fixed["B"]["side"] != "sell"
                or account.number(fixed["B"]["planned_quantity"]) != 5
                or fixed["A"]["side"] != "buy" or account.number(fixed["A"]["planned_quantity"]) != 20
                or repeat["plans_sha256"] != result["plans_sha256"]):
            raise ValueError("T7 synthetic trade plans disagree with the funded account or failed reuse")
        if repeat["created"] or repeat["sha256"] != result["sha256"]:
            raise ValueError("T7 synthetic replay did not reuse the published result")
    state.update(status="synthetic_acceptance_passed" if synthetic else "position_targets_ready",
                 publication=result, account_evaluation="not_run")
    return state, 0

