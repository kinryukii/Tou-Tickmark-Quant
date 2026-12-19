"""Compare registered T1--T7 configurations on independent M4 accounts and M5 attributions."""
import re
from pathlib import Path
from statistics import mean
from collections import Counter

from . import t8_diagnostics as diagnostics
from .t8_diagnostics import bind_family

from . import (account, data, evaluation, layout, pipeline, replay, storage, study, t7_position,
               m4_intraday, t4_routing, t6_backtest, t7_review)

SCHEMA = "t8-portfolio-comparison-v1"
MANIFEST = "tickmark-t8-portfolio-comparison-v1.json"
COMPONENTS = tuple(f"T{i}" for i in range(1, 8))
SIMPLE = {"T4": t4_routing.OPEN, "T5": t7_review.OFF}
METRICS = ("nav_gross", "nav_after_cost", "nav_after_tax", "max_drawdown", "turnover_notional",
           "turnover_ratio", "max_concentration", "fees", "slippage", "withholding", "capital_tax",
           "execution_model", "capacity_shortfall_notional", "intended_orders", "trade_fill_count", "evaluation_status",
           "evaluation_issues", "status_counts", "terminal_stale_assets")
M4_MEMBERS = ("trace.jsonl", "journal.jsonl", "curve.jsonl", "plans.jsonl", "contributions.json")
BLOCKED = {"missing_decision_reference", "unconfirmed_execution_state", "missing_execution_volume",
           "missing_scheduled_open", "no_execution_quote"} | m4_intraday.BLOCKED
SCOPE_KEYS = {"schema", "scope", "kind", "study_id", "exclusive_cutoff", "first_decision", "end_at",
              "account_id", "execution_inputs", "scenario", "initial_cash_usd", "branches"}
OPTIONAL_KEYS = {"comparison_family", "t6_budget_source", "common_support", "execution_model", "paired_component", "account_rules"}


def _execution(spec, branch):
    c = branch["components"]
    protection = None
    if "t6_budget_source" in spec:
        if (not isinstance(spec["t6_budget_source"], str) or not spec["t6_budget_source"].strip()
                or c.get("T6") not in t6_backtest.MODES or c["T4"] not in t4_routing.MODES):
            raise ValueError("T6 execution requires a separate T7 budget source and a minute policy")
        protection = c["T6"]
    elif c.get("T6") in t6_backtest.MODES:
        raise ValueError("Missing the frozen T6 budget source")
    if branch.get("variant") in t7_position.THEORY_VARIANTS:
        from . import t7_theory
        if (c["T4"] != SIMPLE["T4"] or c["T5"] != t7_theory.HOLDING or c["T6"] != t7_theory.STOP
                or "account_rules" in spec or protection):
            raise ValueError("Theory requires its frozen scheduled exit and protection policies")
        return None
    if c["T4"] == SIMPLE["T4"] and c["T5"] == SIMPLE["T5"]:
        if "account_rules" in spec:
            raise ValueError("Account review rules require an intraday release")
        return None
    if (c["T4"] not in t4_routing.MODES or c["T5"] not in (t7_review.VALUE, t7_review.OFF)
            or spec.get("execution_model", account.VOLUME_CAPPED) != account.VOLUME_CAPPED):
        raise ValueError("T4/T5 component has no supported execution binding in this M4 replay")
    return m4_intraday.policy(c["T4"], c["T5"], spec.get("account_rules", {}), spec["exclusive_cutoff"],
                              protection=protection)


def _key(spec, branch):
    return branch["run_id"], branch["variant"], storage.digest(_execution(spec, branch))


def _keys(obj, keys, where):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError(f"{where} fields differ from the registration schema")


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,95}", value):
        raise ValueError("invalid comparison identifier")
    return value


def _common_registration(spec):
    support = spec.get("common_support")
    if support is None:
        return None
    _keys(support, ("execution_inputs", "position_runs"), "common support")
    _keys(support["position_runs"], [b["name"] for b in spec["branches"]], "common support branch runs")
    common = {k: v for k, v in spec.items() if k != "common_support"}
    common["study_id"] = "common-" + storage.digest([spec["study_id"], support])[:40]
    common["execution_inputs"] = support["execution_inputs"]
    common["branches"] = [dict(b, run_id=support["position_runs"][b["name"]]) for b in spec["branches"]]
    if "comparison_family" in spec:
        group = spec["comparison_family"]
        members = dict(group["members"])
        members.pop(spec["study_id"])
        members[common["study_id"]] = diagnostics._member(common)
        common["comparison_family"] = dict(group, members=members)
    return common


def _settings(project, spec, scope):
    if not isinstance(spec, dict):
        raise ValueError("comparison registration must be an object")
    _keys(spec, SCOPE_KEYS | (OPTIONAL_KEYS & spec.keys()), "comparison")
    kind = "synthetic" if scope == "engineering" else "real"
    if (spec["schema"] != SCHEMA or spec["scope"] != scope or spec["kind"] != kind
            or spec["scenario"] not in t7_position.POSITION_COSTS
            or spec.get("execution_model", account.VOLUME_CAPPED) not in account.EXECUTION_MODELS
            or not isinstance(spec["account_id"], str) or not spec["account_id"].strip()
            or account.positive(spec["initial_cash_usd"]) != account.positive(pipeline.CONFIG["initial_cash_usd"])):
        raise ValueError("comparison scope, account, funding, costs or schema mismatch")
    _identifier(spec["study_id"])
    limit = data._day(spec["exclusive_cutoff"])
    start, end = (replay._utc(spec[k]) for k in ("first_decision", "end_at"))
    if (not start < end or end.date().isoformat() >= limit
            or limit > min(data.HARD_STOP, data._day(pipeline.CUTOFF))):
        raise ValueError("comparison clocks exceed the registered development boundary")
    if not re.fullmatch("[0-9a-f]{64}", spec["execution_inputs"]):
        raise ValueError("invalid common execution bundle")
    branches = spec["branches"]
    paired = spec.get("paired_component")
    if "paired_component" in spec and (paired not in COMPONENTS or not isinstance(branches, list) or len(branches) != 2):
        raise ValueError("register exactly two branches and one named component for a paired comparison")
    if not isinstance(branches, list) or (paired is None and len(branches) < 3):
        raise ValueError("register a baseline, complete configuration and single replacements")
    role_names = {}
    seen = set()
    for b in branches:
        _keys(b, ("name", "role", "replaced", "run_id", "variant", "components"), "branch")
        name = _identifier(b["name"])
        role = b["role"]
        if name in seen or role not in ("baseline", "complete", "replacement"):
            raise ValueError("duplicate branch name or unknown role")
        seen.add(name)
        if role != "replacement":
            if role in role_names or b["replaced"] is not None:
                raise ValueError("only one baseline and complete configuration are permitted")
            role_names[role] = b
        elif b["replaced"] not in COMPONENTS:
            raise ValueError("replacement must identify one component")
        _keys(b["components"], COMPONENTS, "component identities")
        if (any(not isinstance(v, str) or not v.strip() for v in b["components"].values())
                or b["variant"] not in t7_position.VARIANTS or b["components"]["T7"] != b["variant"]
                or not re.fullmatch("[0-9a-f]{64}", b["run_id"])):
            raise ValueError("unidentified component or inconsistent T7 variant")
        _execution(spec, b)
    if set(role_names) != {"baseline", "complete"}:
        raise ValueError("comparison needs distinct baseline and complete roles")
    full = role_names["complete"]["components"]
    execution_only = {"T4", "T5"}
    if "t6_budget_source" in spec:
        execution_only.add("T6")
    if paired is not None:
        baseline = role_names["baseline"]["components"]
        if [k for k in COMPONENTS if baseline[k] != full[k]] != [paired]:
            raise ValueError("paired branches must change exactly their registered component")
        if paired == "T4" and SIMPLE["T4"] in {baseline["T4"], full["T4"]}:
            raise ValueError("Compare timing under the same minute, review and capacity rules")
        if paired in execution_only and len({b["run_id"] for b in branches}) != 1:
            raise ValueError("Execution comparison requires the same frozen T7 publication")
    for b in branches:
        if b["role"] == "replacement":
            changed = [k for k in COMPONENTS if b["components"][k] != full[k]]
            if changed != [b["replaced"]]:
                raise ValueError("replacement must change exactly its registered component")
            if b["replaced"] == "T4" and SIMPLE["T4"] in {b["components"]["T4"], full["T4"]}:
                raise ValueError("A T4 replacement must keep the same minute and capacity rules")
            if b["replaced"] in execution_only and b["run_id"] != role_names["complete"]["run_id"]:
                raise ValueError("Execution substitution also changed the T7 publication")
    diagnostics.family(spec)
    # Check both physical boundaries using receipts only, before opening any payload.
    bundle = project.path("results", scope, "execution_inputs", spec["execution_inputs"])
    admission = pipeline._position_execution_admission(bundle, scope, spec["execution_inputs"], limit)
    if data._day(admission["cutoff"]) != limit:
        raise ValueError("comparison and execution cutoff differ")
    releases = {}
    for run in {b["run_id"] for b in branches}:
        receipt = replay.position_receipt(project, scope, run, cutoff=limit)
        if receipt["cutoff"] != limit:
            raise ValueError("comparison and T7 release cutoff differ")
        releases[run] = receipt
    common = _common_registration(spec)
    if common:
        _settings(project, common, scope)
        reduced = project.path("results", scope, "execution_inputs", common["execution_inputs"], "manifest.json")
        if storage.read(reduced)["files"]["tape.jsonl"] != storage.read(bundle / "manifest.json")["files"]["tape.jsonl"]:
            raise ValueError("registered common replay changed the valuation or execution tape")
    return releases


def _registered_sources(project, scope, spec, branch, receipt):
    sources = None
    budgets, directions, nominees = [], [], {}
    for row in replay.iter_position_targets(project, scope, branch["run_id"], account_id=spec["account_id"],
            variant=branch["variant"], cutoff=spec["exclusive_cutoff"], expected_sha256=receipt["sha256"]):
        actual = row["sources"]
        if sources is not None and actual != sources:
            raise ValueError("T7 upstream identities changed within the registered path")
        sources = actual
        if spec.get("paired_component") in ("T2","T3") or any(
                b.get("replaced") in ("T2","T3") for b in spec["branches"]):
            total, sleeves = diagnostics.budget_signature(row)
            budgets.append(total)
            directions.append(sleeves)
            for sector, group in row.get("nomination_groups", {}).items():
                nominees[(total[0], sector)] = group
    expected = dict(branch["components"], T6=spec.get("t6_budget_source", branch["components"]["T6"]))
    if not sources or any(sources[k] != expected[k] for k in ("T1", "T2", "T3", "T6")):
        raise ValueError("registered component versions differ from the consumed T7 publication")
    return sources, (storage.digest(budgets), storage.digest(directions)), nominees


def _source_paths(project, scope, branch, folder):
    targets = project.path("results", scope, "t7_position", branch["run_id"], "targets.jsonl")
    evidence = {}
    for c, version in branch["components"].items():
        if c == "T6" and version in t6_backtest.MODES:
            evidence[c] = dict(version=version, source=str(folder / "manifest.json"),
                               field="identity.execution.protection", binding="preauthorized_overnight",
                               budget_source=str(targets), budget_field="sources.T6")
        elif c in SIMPLE and branch["components"]["T4"] != SIMPLE["T4"]:
            evidence[c] = dict(version=version, source=str(folder / "manifest.json"),
                               field="identity.execution." + ("timing" if c == "T4" else "holding"),
                               binding="approved_minute_rule" if c == "T4" else "inventory_review")
        elif c in SIMPLE:
            evidence[c] = dict(version=version, source=str(folder / "manifest.json"),
                               field="identity.implementation", binding="simple_execution_rule")
        else:
            evidence[c] = dict(version=version, source=str(targets),
                               field="variant" if c == "T7" else f"sources.{c}",
                               binding="T7_plan" if c == "T7" else "T7_declared_input")
    return evidence


def _case(a, b):
    for clock, asset in sorted(set(a["legs"]) | set(b["legs"])):
        pair = [branch["legs"].get((clock, asset)) for branch in (a, b)]
        # The run and plan IDs may differ even when every economic decision is identical.
        fields = ("side", "target_quantity", "planned_quantity", "reference_price", "limit_price", "reason")
        values = [None if x is None else [x[1].get(k) for k in fields] for x in pair]
        if values[0] == values[1]:
            continue
        detail = []
        for branch, item in zip((a, b), pair):
            pid, leg = item if item else (None, None)
            events = branch["events"].get((clock, asset), [])
            detail.append(dict(branch=branch["name"], plan_id=pid, leg=leg,
                               first_trace=events[0] if events else None,
                               first_fill=next((e for e in events if e.get("fill_id")), None),
                               journal=branch["paths"]["journal"], terminal_nav_after_tax=branch["metrics"]["nav_after_tax"]))
        return dict(decision_at=clock, asset=asset, paths=detail)
    return None


def _branch(project, scope, spec, b, result, eligible):
    folder = Path(result["replay_path"])
    saved = pipeline._verified_manifest(folder, M4_MEMBERS)
    identity = saved["identity"]
    expected = dict(scope=scope, account_id=spec["account_id"], execution_inputs=spec["execution_inputs"],
                    initial_cash=pipeline.CONFIG["initial_cash_usd"], costs=t7_position.POSITION_COSTS[spec["scenario"]],
                    position_run=b["run_id"], variant=b["variant"], scenario=spec["scenario"])
    if (identity.get("execution") != _execution(spec, b)
            or identity["execution_model"] != spec.get("execution_model", account.VOLUME_CAPPED)
            or identity.get("schema") != "t7-position-account-replay-v2" or storage.digest(identity) != result["replay_id"]
            or any(identity[k] != value for k, value in expected.items())):
        raise ValueError("M4 position-plan replay identity differs from the comparison")
    m = saved["metrics"]
    if (not m["replay_verified"] or any(replay._utc(m[k]) != replay._utc(spec[k])
                                         for k in ("first_decision", "end_at"))):
        raise ValueError("M4 account dates or ledger verification differ")
    attribution = storage.read(folder / "contributions.json")["reconciliation"]
    if abs(attribution["nav_change_after_tax"] - (m["nav_after_tax"] - m["initial_cash"])) > max(
            1e-6, m["initial_cash"] * 1e-12):
        raise ValueError("M5 account contributions do not reconcile")
    daily, clocks = {}, []
    for row in storage.read_lines(folder / "curve.jsonl"):
        instant = replay._utc(row["at"])
        clocks.append(instant.isoformat())
        daily[instant.date().isoformat()] = row
    if not clocks or clocks != sorted(set(clocks)):
        raise ValueError("duplicate or unordered M4 valuation clocks")
    navs = {day: row["nav_after_tax"] for day, row in daily.items()}
    if min(navs.values()) <= 0:
        raise ValueError("daily return requires positive net account value")
    exposures = [r["equity_weight"] for r in daily.values()]
    legs, events, blocked, represented = {}, {}, set(), set()
    review_status, barriers, pressure = Counter(), Counter(), Counter()
    risks, tax_bases, reasons = Counter(), Counter(), Counter()
    for plan in storage.read_lines(folder / "plans.jsonl"):
        review = plan.get("portfolio_review", {})
        if review:
            review_status[review["status"]] += 1
            for causes in review.get("batch", {}).get("barriers", {}).values():
                barriers.update(set(causes))
            pressure.update(review.get("binding_constraints", []))
            risks.update(set(review.get("risk_sources", {}).values()))
            if "tax_basis" in review:
                tax_bases[review["tax_basis"]] += 1
        for asset, leg in plan["legs"].items():
            key = (replay._utc(plan["decision_at"]).isoformat(), asset)
            if key in legs:
                raise ValueError("duplicate T7 plan leg in one account decision")
            reasons[leg["reason"]] += 1
            legs[key] = (plan["plan_id"], leg)
    for row in storage.read_lines(folder / "trace.jsonl"):
        key = (replay._utc(row["decision_at"]).isoformat(), row["asset"])
        if row.get("sample_id") in eligible:
            represented.add(row["sample_id"])
            if row["status"] in BLOCKED:
                blocked.add(row["sample_id"])
        events.setdefault(key, []).append({k: row.get(k) for k in (
            "at", "status", "plan_id", "side", "order_id", "fill_id", "execution_price", "nav_after_tax",
            "filled_quantity", "ordered_quantity", "batch", "window_minute", "method", "group", "trigger_at", "minutes_waited", "timing_reason")})
    paths = {name.split(".")[0]: str(folder / name) for name in M4_MEMBERS}
    prior = float(spec["initial_cash_usd"])
    first_loss = None
    for day, nav in navs.items():
        if nav < prior:
            first_loss = dict(day=day, previous_nav_after_tax=prior, nav_after_tax=nav)
            break
        prior = nav
    first_issue = next((dict(decision_at=key[0], asset=key[1], event=e) for key in sorted(events)
                        for e in events[key] if e["status"] in BLOCKED | {"partial", "unfilled", "terminal_unfilled",
                                                                       "funding_or_lot_limit"}), None)
    return dict(name=b["name"], allocation_audit=dict(status=dict(review_status),
                risk_source_decisions=dict(risks), tax_basis_decisions=dict(tax_bases), leg_reasons=dict(reasons),
                binding_decisions=dict(pressure), deferred_leg_causes=dict(barriers)), metrics={k: m[k] for k in (*METRICS, "t4_usage", "unconfirmed_orders", "timing_methods", "timing_reasons", "routes",
                "batch_outcomes", "shadow_orders", "holding_reviews", "unpriced_orders", "t6_protection",
                "mean_available_cash_fraction") if k in m}, replay_id=result["replay_id"], paths=paths,
                components=_source_paths(project, scope, b, folder), reconciliation=attribution,
                mean_equity_exposure_fraction=mean(exposures), coverage=dict(full_eligible=len(eligible),
                evidenced=len(represented - blocked), blocked=len(blocked), missing_trace=len(eligible - represented)),
                first_loss=first_loss, first_missing_or_unfilled=first_issue,
                covered=represented - blocked, legs=legs, events=events, navs=navs, clocks=clocks)


def _comparisons(spec, branches):
    from .t3_rank_evaluation import _bands
    baseline = next(b["name"] for b in spec["branches"] if b["role"] == "baseline")
    full = next(b["name"] for b in spec["branches"] if b["role"] == "complete")
    pairs = [(full, baseline, spec.get("paired_component", "whole_configuration"))] + [
        (full, b["name"], b["replaced"]) for b in spec["branches"] if b["role"] == "replacement"]
    days = list(branches[full]["navs"])
    initial = float(spec["initial_cash_usd"])
    summaries, differences, log_paths = {}, {}, {}
    family = diagnostics.family(spec)
    for candidate, ref, component in pairs:
        a, b = branches[candidate], branches[ref]
        if a["clocks"] != b["clocks"]:
            raise ValueError("branch valuation calendars differ")
        # Difference is always complete minus its named comparator, on each path's own tax base.
        result = evaluation.account_differences({"A": b, "candidate": a})["candidate"]
        name = candidate + "_vs_" + ref
        if name in summaries:
            raise ValueError("ambiguous comparison identity")
        common = a["covered"] & b["covered"]
        covered = dict(full_tradable=a["coverage"]["full_eligible"], common_evidenced=len(common),
                       identical_support=common == a["covered"] == b["covered"],
                       common_account_return_available=(len(common) == a["coverage"]["full_eligible"]
                           and result.get("status") != "not_evaluable"))
        summary = dict(complete=candidate, reference=ref, component=component, coverage=covered,
                       first_plan_divergence=_case(a, b), decisions=evaluation.decision_differences(a, b), **result)
        if component == "T3":
            summary["nomination_changes"] = diagnostics.nomination_changes(a.get("nominees"), b.get("nominees"))
        if component == "T6" and "t6_budget_source" in spec:
            counts = a["metrics"]["t6_protection"]["counts"]
            uses = counts.get("triggers", 0)
            evidence = ("observed" if uses else "no_open_trigger" if counts.get("expired_untriggered")
                        else "no_confirmed_open" if counts.get("armed") else "no_authorized_check")
            summary["component_use"] = dict(branch=candidate, count=uses, evidence=evidence,
                                            complete=a["metrics"]["t6_protection"],
                                            reference=b["metrics"]["t6_protection"])
        if component in SIMPLE:
            methods = role = None
            for item in spec["branches"]:
                if item["name"] in (candidate, ref) and item["components"][component] in (t4_routing.GROUPED, t7_review.VALUE):
                    methods, role = branches[item["name"]]["metrics"], item["name"]
            if methods is not None:
                uses = (methods["timing_reasons"].get("start_advantage", 0)
                        if component == "T4" else methods["holding_reviews"])
                summary["component_use"] = dict(branch=role, count=uses,
                    evidence="observed" if uses else "no_model_trigger" if component == "T4" else "no_holding_review")
                if component == "T4" and "t4_usage" in methods:
                    usage = methods["t4_usage"]
                    summary["component_use"]["usage"] = usage
                    if usage["inferred_batches"]:
                        summary["component_use"]["evidence"] = "observed"
                        summary["component_use"]["count"] = usage["inferred_batches"]
        if result.get("status") != "not_evaluable":
            log_paths[name], summary["relative_wealth_growth"] = diagnostics.growth(a["navs"], b["navs"], days)
            last_a = last_b = initial
            path = []
            for day in days:
                va, vb = a["navs"][day], b["navs"][day]
                path.append(10000 * (va / last_a - vb / last_b))
                last_a, last_b = va, vb
            differences[name] = path
            summary.update(cumulative_return_difference_bps=10000 * (last_a - last_b) / initial,
                           mean_daily_net_difference_bps=mean(path))
        summaries[name] = summary
    names = list(differences)
    bands = _bands(list(zip(*(differences[n] for n in names))), names, comparison_count=family["size"]) if names else {}
    for key, s in summaries.items():
        ci = {block: values[key] for block, values in bands.items() if key in values}
        status = ("not_evaluable" if key not in differences else
                  "estimated" if ci else "insufficient_paired_dates")
        s["uncertainty"] = dict(status=status, paired_dates=len(days), estimand="mean daily net return delta in bps",
                                moving_block_95pct_family_intervals=ci, minimum_blocks=2)
    diagnostics.growth_bounds(summaries, log_paths, family, days)
    return summaries


def _plan(spec, releases, *, t4_runtime=None):
    impl = pipeline._implementation("t8_portfolio", "t8_diagnostics", "evaluation", "t3_rank_evaluation",
                                    "pipeline", "replay", "account", "attribution", "t7_position", "t7_plan")
    if any(b["variant"] in t7_position.THEORY_VARIANTS for b in spec["branches"]):
        impl.update(pipeline._implementation("t7_review", "t7_theory", "t7_v1"))
    if any(_execution(spec, b) for b in spec["branches"]):
        impl.update(pipeline._implementation(*m4_intraday.MEMBERS))
        if "t6_budget_source" in spec:
            impl.update(pipeline._implementation(*m4_intraday.T6_MEMBERS))
    plan = dict(registration=spec, implementation=impl, position_sha256={k: v["sha256"] for k,v in releases.items()},
                family=diagnostics.family(spec))
    if t4_runtime is not None:
        if not any(b["components"]["T4"] == t4_routing.GROUPED for b in spec["branches"]):
            raise ValueError("Unused T4 runtime")
        plan["t4_runtime"] = t4_routing.core.runtime_identity(t4_runtime)
    return plan


def _run(project, scope, spec, releases, *, reproduce=False, t4_runtime=None):
    plan = _plan(spec, releases, t4_runtime=t4_runtime)
    lock = project.path("training", scope, "t8_portfolio", "registrations", spec["study_id"])
    storage.publish(lock, lambda temp: storage.write(temp / "registration.json", plan))
    if storage.read(lock / "registration.json") != plan:
        raise ValueError("comparison registration already frozen with different inputs or implementation")
    identity = storage.digest(plan)
    output = project.path("analysis", scope, "t8_portfolio", identity)
    attempt = dict(protocol_id=identity, fit_identity={}, protocol=dict(target="T8", **plan))
    with study.track(project.scope("training", scope), "evaluation", attempt) as trial:
        if not output.is_dir():
            account_sources, policy_keys, budgets, nominees = set(), {}, {}, {}
            for b in spec["branches"]:
                receipt = releases[b["run_id"]]
                sources, budgets[b["name"]], nominees[b["name"]] = _registered_sources(project, scope, spec, b, receipt)
                account_sources.add((sources["account"], sources["universe"]))
                policy_keys[b["name"]] = [receipt["implementation"], receipt.get("dynamic_budget_policy"),
                                          receipt.get("planning_policy")]
            if len(account_sources) != 1:
                raise ValueError("branches differ in registered account state or eligible universe identity")
            full = next(b["name"] for b in spec["branches"] if b["role"] == "complete")
            for b in spec["branches"]:
                changed = b["replaced"] if b["role"] == "replacement" else (
                    spec.get("paired_component") if b["role"] == "baseline" else None)
                if changed is not None and changed != "T7" and policy_keys[b["name"]] != policy_keys[full]:
                    raise ValueError("single replacement also changed the frozen T7 policy")
                if changed in ("T2", "T3"):
                    width = 2 if changed == "T3" else 1
                    if budgets[b["name"]][:width] != budgets[full][:width]:
                        raise ValueError("single replacement changed the ex-ante T7 budget or decision grid")
        results, total_replays, bytes_created = {}, 0, 0
        for b in spec["branches"]:
            key = _key(spec, b)
            if key in results:
                continue
            result = pipeline.evaluate_position(scope_name=scope, execution_inputs=spec["execution_inputs"],
                     run_id=b["run_id"], account_id=spec["account_id"], variant=b["variant"], scenario=spec["scenario"],
                     execution_model=spec.get("execution_model", account.VOLUME_CAPPED), execution=_execution(spec, b),
                     reproduce=reproduce,
                     **({"t4_runtime":t4_runtime} if t4_runtime is not None and
                        b["components"]["T4"] == t4_routing.GROUPED else {}))
            results[key] = result
            total_replays += int(result["created"])
            bytes_created += result["incremental_bytes"]

        common_spec = _common_registration(spec)
        common_result = None
        if common_spec:
            common_releases = _settings(project, common_spec, scope)
            common_result = _run(project, scope, common_spec, common_releases, reproduce=reproduce, t4_runtime=t4_runtime)
            total_replays += common_result["replay_count"]
            bytes_created += common_result["incremental_bytes"]

        def build(temp):
            bundle = project.path("results", scope, "execution_inputs", spec["execution_inputs"])
            roster = {r["sample_id"]: r for r in storage.read_lines(bundle / "roster.jsonl") if r["trade_eligible"]}
            eligible = set(roster)
            branches = {b["name"]: _branch(project, scope, spec, b, results[_key(spec, b)], eligible)
                        for b in spec["branches"]}
            full = next(b["name"] for b in spec["branches"] if b["role"] == "complete")
            for name, row in branches.items():
                row["nominees"] = nominees[name]
            comparison = _comparisons(spec, branches)
            common = set.intersection(*(b["covered"] for b in branches.values()))
            if common_result:
                common_bundle = project.path("results", scope, "execution_inputs", common_spec["execution_inputs"])
                common_rows = {r["sample_id"]: r for r in storage.read_lines(common_bundle / "roster.jsonl")
                               if r["trade_eligible"]}
                if common_rows != {i: roster[i] for i in common}:
                    raise ValueError("registered common roster differs from the exactly evidenced intersection")
                if storage.read(common_bundle / "manifest.json")["files"]["tape.jsonl"] != (
                        storage.read(bundle / "manifest.json")["files"]["tape.jsonl"]):
                    raise ValueError("registered common replay changed the valuation or execution tape")
                common_report = storage.read(common_result["report_path"])
                if not common_report["common_coverage"]["common_account_return_available"]:
                    raise ValueError("separate common-support replay also lacks branch coverage")
                common_source = "separate_frozen_accounts"
                matched = common_report["comparisons"]
            elif common == eligible:
                common_source, matched = "same_complete_accounts", comparison
            else:
                common_source, matched = "requires_registered_common_support_replay", {}
            for key, pair in comparison.items():
                other = matched.get(key, {})
                pair["coverage"]["common_account_return_available"] = other.get("after_tax_delta") is not None
                pair["common_support_result"] = dict(source=common_source, evidenced=len(common),
                       after_tax_delta_usd=other.get("after_tax_delta"),
                       cumulative_return_difference_bps=other.get("cumulative_return_difference_bps"),
                       growth_screen=other.get("growth_screen"), uncertainty=other.get("uncertainty"))
            curve = [dict(day=day, nav_after_tax_usd={name: b["navs"][day] for name,b in branches.items()})
                     for day in branches[full]["navs"]]
            hidden = {"nominees", "covered", "legs", "events", "navs", "clocks"}
            summary = {name: {k:v for k,v in b.items() if k not in hidden} for name,b in branches.items()}
            tested = ([spec["paired_component"]] if "paired_component" in spec else
                      sorted({b["replaced"] for b in spec["branches"] if b["role"] == "replacement"}))
            report = dict(schema=SCHEMA, registration=spec, comparison_family=plan["family"],
                          interactions=diagnostics.interactions(spec, branches), registration_path=str(lock / "registration.json"),
                          comparison_id=identity, scope=scope, kind=spec["kind"], currency="USD",
                          classification="engineering_synthetic" if scope == "engineering" else trial.classification,
                          study_registration_classification=trial.classification,
                          valuation_clock="last M4 valuation per UTC date; all intraday clocks matched",
                          branches=summary, comparisons=comparison, paired_net_curve=str(output / "curve.jsonl"),
                          common_coverage=dict(evidenced=len(common), full_tradable=len(eligible),
                          common_account_return_available=all(p["coverage"]["common_account_return_available"]
                                                               for p in comparison.values())),
                          common_support_report=common_result["report_path"] if common_result else None,
                          tested_component_replacements=tested, untested_components=[s for s in COMPONENTS if s not in tested],
                          attribution_method="Complete minus named substitution on independent accounts; effects can interact.",
                          uncertainty_method="999 paired moving-block draws, seed 173, 5/20/40 dates. Simple diagnostic intervals and one-sided log-growth bounds, family adjusted.",
                          evidence_boundary="Component inputs are T7 release references. Separate upstream model research is not a trading-path effect.")
            pipeline._artifact(temp, {"identity": identity}, {"curve.jsonl": curve}, {"report.json": report})
        created = storage.publish(output, build)
        frozen = pipeline._verified_manifest(output, ("curve.jsonl", "report.json"))
        report = storage.read(output / "report.json")
        if frozen["identity"] != identity or report["registration"] != spec:
            raise ValueError("T8 report failed its registered identity check")
        if common_result and report["common_support_report"] != common_result["report_path"]:
            raise ValueError("registered common-support account artifact changed")
        if any(report["branches"][b["name"]]["replay_id"] != results[_key(spec, b)]["replay_id"]
               for b in spec["branches"]):
            raise ValueError("registered M4 branch replay identity changed")
        trial.result = dict(comparison_id=identity, fit_count=0)
    return dict(comparison_id=identity, report_path=str(output / "report.json"), curve_path=str(output / "curve.jsonl"),
                fit_count=0, evaluation_count=int(created) + (common_result or {}).get("evaluation_count", 0),
                replay_count=total_replays, created=created,
                incremental_bytes=bytes_created + (pipeline._payload_bytes(output, ("curve.jsonl", "report.json")) if created else 0))


def _engineering_registration(project):
    """Use the actual T7 fixture publisher and a compact, explicitly synthetic M4 execution bundle."""
    version = storage.digest(pipeline._implementation("t8_portfolio", "t8_diagnostics", "t7_review",
                                                      "t7_position", "pipeline", "replay",
                                                      "account", "attribution", "evaluation", "t3_rank_evaluation", "t7_plan"))
    folder = project.path("training", "engineering", "fixtures", "t8-portfolio-" + version[:20])
    def build(temp):
        release, code = t7_position.command("acceptance")
        if code:
            raise ValueError("engineering T7 publication failed")
        run = release["publication"]["run_id"]
        first, next_open, end = "2025-02-04T21:05:00Z", "2025-02-05T14:30:00Z", "2025-02-07T21:00:00Z"
        rows, tape = [], []
        for i, asset in enumerate(("A", "B", "C")):
            rows.append(dict(sample_id=asset + "-04", asset=asset, decision_at=first, available_at=next_open,
                             end_at=end, benchmark="ETF", sector="X" if i < 2 else "Y", market="US",
                             trade_eligible=True, baseline=None, rank=i+1))
            for at, kind, price in (("2025-02-04T21:00:00Z", "close", 10), (next_open, "open", 10),
                                    ("2025-02-05T21:00:00Z", "close", 10), (end, "close", 9+i)):
                tape.append(dict(asset=asset, at=at, kind=kind, known_at=at, price=price, volume=10000000,
                                 currency="USD", price_basis="as_traded", settle_at="2025-02-06T14:30:00Z",
                                 split_ratio=1, dividend_per_share=0, ex_at=None, pay_at=None))
        admission = dict(scope="engineering", kind="synthetic", cutoff=data.HARD_STOP, delivery_id="t8-portfolio-fixture-v1")
        bundle, _ = pipeline._bundle("engineering", rows, tape, admission=admission)
        branches = []
        for name, role, variant in (("baseline","baseline","fixed_equal"), ("full","complete","dynamic_rank_tilt"),
                                    ("equal","replacement","dynamic_equal")):
            components = {k:"fixture-v1" for k in COMPONENTS}
            components.update(SIMPLE, T7=variant)
            branches.append(dict(name=name, role=role, replaced="T7" if role == "replacement" else None,
                                 run_id=run, variant=variant, components=components))
        storage.write(temp / MANIFEST, dict(schema=SCHEMA, scope="engineering", kind="synthetic",
                      study_id="fixture-" + version[:20], exclusive_cutoff=data.HARD_STOP, first_decision=first,
                      end_at=end, account_id="fixture", execution_inputs=bundle, scenario="normal",
                      initial_cash_usd=pipeline.CONFIG["initial_cash_usd"], branches=branches))
    storage.publish(folder, build)
    return folder


def command(action):
    if action not in ("status", "train", "acceptance"):
        raise ValueError("unsupported portfolio evaluation action")
    project = pipeline.LAYOUT
    scope = "engineering" if action == "acceptance" else "development"
    state = dict(target="T8", schema=SCHEMA, scope=scope, ready=False, fit_count=0, evaluation_count=0,
                 replay_count=0, observation_rows_read=0)
    try:
        root = _engineering_registration(project) if scope == "engineering" else project.data
        path = layout.safe_child(root, MANIFEST)
        if not path.is_file():
            return dict(state, status="waiting_for_data", missing=[str(path)]), (0 if action == "status" else 2)
        spec = storage.read(path)
        releases = _settings(project, spec, scope)
        state.update(ready=True, registration=str(path), study_id=spec["study_id"])
        if action == "status":
            lock = project.path("training", scope, "t8_portfolio", "registrations", spec["study_id"], "registration.json")
            if lock.is_file() and storage.read(lock) != _plan(spec, releases):
                raise ValueError("comparison registration already frozen with different inputs or implementation")
            return dict(state, status="portfolio_registration_ready"), 0
        state.pop("observation_rows_read")
        result = _run(project, scope, spec, releases)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(state, ready=False, status="invalid_or_missing_portfolio_delivery", missing=[str(exc)]), 2
    state.update(result, status="synthetic_acceptance_passed" if scope == "engineering" else "portfolio_evaluation_complete")
    return state, 0

