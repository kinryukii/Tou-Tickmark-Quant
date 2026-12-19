"""T8 checks on information fixed at decision time, separate from realized P&L."""
from collections import Counter
from math import isfinite, log, expm1
from statistics import mean

from . import account, storage, t7_position


def _comparisons(spec):
    return 1 + sum(b["role"] == "replacement" for b in spec["branches"])


def _member(plan):
    frozen = {k:v for k,v in plan.items() if k != "comparison_family"}
    return dict(count=_comparisons(plan), registration_sha256=storage.digest(frozen))


def bind_family(plans, *, delta_log_bps=None):
    """Freeze every planned contrast, including ones which later fail admission."""
    members = {p["study_id"]: _member(p) for p in plans}
    if not members or len(members) != len(plans):
        raise ValueError("Expected distinct studies in a nonempty family")
    group = dict(members=members, delta_log_bps=delta_log_bps)
    return [dict(p, comparison_family=group) for p in plans]


def family(spec):
    count = _comparisons(spec)
    minimum = count
    reg = spec.get("comparison_family")
    if spec.get("paired_component") == "T3":
        from .t3_backtest_rules import PORTFOLIOS
        # Legacy presets were published separately. Preserve their producer identity.
        names = {b["name"] for b in spec["branches"]}
        if (spec["study_id"].startswith("t3_") or
                PORTFOLIOS[0] in names and names.intersection(PORTFOLIOS[1:])):
            minimum = max(count, (len(PORTFOLIOS)-1)*len(account.COST_SCENARIOS))
            if reg is None:
                full = next(b for b in spec["branches"] if b["role"] == "complete")
                family_id = storage.digest(["daily-industry-v1", full["run_id"], spec["execution_inputs"],
                                            spec["account_id"], PORTFOLIOS, account.COST_SCENARIOS])
                return dict(id=family_id, size=minimum, scope="t3_controls_and_costs", delta_log_bps=None)
    if reg is None:
        return dict(id=spec.get("study_id"), size=count, scope="within_registration", delta_log_bps=None)
    if not isinstance(reg, dict) or set(reg) != {"members", "delta_log_bps"}:
        raise ValueError("Invalid comparison family")
    members, delta = reg["members"], reg["delta_log_bps"]
    if (not isinstance(members, dict) or members.get(spec["study_id"]) != _member(spec)
            or any(not isinstance(k, str) or not k or not isinstance(v, dict)
                   or set(v) != {"count", "registration_sha256"}
                   or type(v["count"]) is not int or v["count"] < 1
                   or not isinstance(v["registration_sha256"], str) or len(v["registration_sha256"]) != 64
                   for k,v in members.items())
            or sum(v["count"] for v in members.values()) < minimum
            or delta is not None and (type(delta) not in (int, float) or not isfinite(delta) or delta < 0)):
        raise ValueError("Invalid comparison family membership or log-growth threshold")
    return dict(id=storage.digest(reg), size=sum(v["count"] for v in members.values()),
                scope="registered_family", delta_log_bps=delta)


def budget_signature(row):
    """Only exogenous controls. Never compare realized holdings or cash across paths."""
    at = row["as_of"]
    def weight(x):
        return str(t7_position._weight(x).normalize())
    if "requested_equity_budget" not in row:
        raise ValueError("Missing ex-ante T7 budget for single-component comparison")
    total = (at, weight(row["requested_equity_budget"]), row["budget_rule"])
    by_direction = row.get("direction_budgets", row.get("theory", {}).get("budgets", {}))
    membership = row.get("direction_membership_id")
    if not membership and "variant" in row:
        raise ValueError("Missing T7 direction membership for budget comparison")
    return total, (at, membership, {k:weight(v) for k,v in by_direction.items()})


def nomination_changes(left, right):
    """T3 nominees before sizing. Unsupported/ambiguous samples are not cash decisions."""
    if not left or not right:
        return dict(status="missing_nomination_evidence")
    counts = Counter()
    for key in left.keys() | right.keys():
        a, b = left.get(key), right.get(key)
        if not a or not b:
            label = "missing_nomination"
        elif len(a) != 1 or len(b) != 1:
            label = "multiple_nominees"
        else:
            (x, enter), (y, reference) = a[0], b[0]
            if not enter and not reference:
                label = "both_abstain"
            elif enter != reference:
                label = "same_name_different_entry" if x == y else "different_name_and_entry"
            else:
                label = "same_entry" if x == y else "different_name_both_enter"
        counts[label] += 1
    return dict(status="diagnostic_only", sector_dates=counts.total(), counts=dict(counts))


def growth(a, b, days):
    prior = 0.0
    path = []
    for day in days:
        va, vb = a[day], b[day]
        if not (isfinite(va) and isfinite(vb) and va > 0 and vb > 0):
            raise ValueError("Non-positive or invalid daily NAV")
        relative = log(va) - log(vb)
        path.append(10000*(relative-prior))
        prior = relative
    return path, expm1(prior)


def growth_bounds(summaries, paths, info, days):
    from .t3_rank_evaluation import _bands
    names = list(paths)
    size = info["size"]
    bounds = _bands(list(zip(*(paths[n] for n in names))), names,
                    comparison_count=size, one_sided=True) if names else {}
    for k, summary in summaries.items():
        ci = {length: v[k] for length,v in bounds.items() if v.get(k) is not None}
        threshold = info["delta_log_bps"]
        sufficient = len(ci) == 3 and 999 * .05 / size >= 1
        status = ("not_evaluable" if k not in paths else
                  "incomplete_coverage" if not summary["coverage"]["common_account_return_available"] else
                  "insufficient_support" if not sufficient else
                  "threshold_unset" if threshold is None else
                  "above_threshold" if min(ci.values()) > threshold else "below_or_at_threshold")
        summary["growth_screen"] = dict(status=status, paired_dates=len(days),
            mean_daily_log_difference_bps=mean(paths[k]) if k in paths else None,
            one_sided_95_lower_bps=ci, family=info, decision="diagnostic_only",
            rule="All registered block lengths must clear delta. Risk and execution reviewed separately.")


def interactions(spec, branches):
    """Only full two-by-two contrasts sharing the same baseline and settings."""
    roles = {b["role"]: b for b in spec["branches"]}
    base, full = roles["baseline"], roles["complete"]
    changed = {k for k,v in base["components"].items() if full["components"][k] != v}
    if len(changed) != 2:
        return {}
    replacements = {}
    for r in spec["branches"]:
        if r["role"] != "replacement" or r["replaced"] not in changed:
            continue
        key = r["replaced"]
        if r["components"] != dict(full["components"], **{key:base["components"][key]}):
            continue
        if key in replacements:
            return {"_".join(sorted(changed)): dict(status="ambiguous_replacements")}
        replacements[key] = r
    if changed != replacements.keys():
        return {}
    a,b = sorted(changed)
    legs = [branches[x["name"]] for x in (full, replacements[a], replacements[b], base)]
    if any(x["metrics"]["evaluation_status"] == "not_evaluable" or x["coverage"]["blocked"]
           or x["coverage"]["missing_trace"] for x in legs):
        return {a+"_"+b: dict(status="incomplete_evidence")}
    return {a+"_"+b: dict(status="diagnostic_only",
            branches=[x["name"] for x in legs],
            after_tax_usd=sum(s*x["metrics"]["nav_after_tax"] for s,x in zip((1,-1,-1,1), legs)))}
