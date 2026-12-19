"""T4 single-order algorithm configuration. No historical decisions, fitted state or storage."""
from dataclasses import dataclass
import re
from datetime import date
from typing import Callable
from . import account, t4_tech_clock as clock

POLICY = "t4_open30_core_10_v1"
QUANTITY = 10
# Group, side and method only. ETF segments are distinct instruments for routing.
BUY = {
    "gaming": "candidates.extra_trees",
    "etf_IGV_1": "paired.mars_sector",
    "etf_SMH_1": "context.ridge_peer16",
    "hold_ESPO": "smooth.r2_str",
    "hold_HACK": "backward.a_mars_rolling",
}
SELL = {
    "XLB": "pairedseq.sequence_linear",
    "XLK": "backward.a_mars_dual",
    "XLP": "densepairedseq.tcn",
    "communications": "pairedseq.tcn",
    "cybersecurity": "densepairedseq.tcn",
    "digital_infrastructure": "paired.mars",
    "gaming": "pilot15.r1_historical",
    "internet": "denseforest.r2_fusion",
    "etf_IGV_1": "context.hist_all34",
    "etf_SMH_1": "context.ridge_base8",
    "etf_SOXX_2": "conditional.F5_adapted",
    "hold_BOTZ": "context.ridge_peer16",
    "hold_DTCR": "paired.mars",
    "hold_FDN": "context.ridge_peer16",
    "hold_IHAK": "densepairedseq.sequence_linear",
    "hold_NXTG": "pairedseq.tcn",
    "hold_SKYY": "context.ridge_peer16",
    "hold_SMH": "context.hist_local16",
    "hold_SOXQ": "pilot15.r2_historical",
    "hold_WCLD": "context.ridge_all34",
    "hold_XSD": "denseforest.r1_extra_trees",
    "hold_XTL": "window.v_mars_round_5",
}


def describe():
    return dict(policy=POLICY, quantity=QUANTITY, buy=dict(BUY), sell=dict(SELL),
                entry="t4_backtest.bind_core", parameters="caller memory only",
                archived_actions=False, automatic_training=False, trade_authority=False)


@dataclass(frozen=True)
class Parameters:
    """One in-memory model for an exact (cohort, side, method) key."""
    model: object
    model_id: str
    trained_through: str
    available_at: str


@dataclass(frozen=True)
class Runtime:
    """read(asset, cohort, side, at) returns just the released features at that minute."""
    parameters: dict
    read: Callable
    parameters_sha256: str | None = None
    features_sha256: str | None = None


def runtime_identity(runtime):
    """Persist only caller-frozen release hashes and routing metadata, never live model objects."""
    if (not isinstance(runtime, Runtime) or not callable(runtime.read)
            or not isinstance(runtime.parameters, dict)
            or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in (runtime.parameters_sha256, runtime.features_sha256))):
        raise ValueError("Account replay requires frozen T4 parameter and feature SHA-256 identities")
    routes = []
    for key, p in sorted(runtime.parameters.items()):
        if not isinstance(key, tuple) or len(key) != 3 or not isinstance(p, Parameters):
            raise ValueError("Invalid T4 runtime parameter binding")
        routes.append(dict(route=list(key), model_id=p.model_id, trained_through=p.trained_through,
                           available_at=p.available_at, present=p.model is not None))
    return dict(policy=POLICY, parameters_sha256=runtime.parameters_sha256,
                features_sha256=runtime.features_sha256, routes=routes)


def choose(inputs, side, quantity, at, runtime):
    from .t4_routing import instant
    if side not in ("buy", "sell") or account.positive(quantity) != QUANTITY:
        return None, "no_supported_route"
    if inputs.get("candidates") or any(k in inputs for k in ("actions", "scores", "v3_trial", "forecasts")):
        raise ValueError("Recorded decisions cannot accompany a T4 core binding")
    methods = BUY if side == "buy" else SELL
    # memberships already orders constituents, XLK themes and industries by specificity.
    # For overlapping peers use the fixed catalog order, never a realized result.
    reason = "no_supported_route"
    for group in inputs["groups"]:
        label = group + "_" + str(inputs["member"]["segment"]) if group.startswith("etf_") else group
        method = methods.get(label)
        if not method:
            continue
        key = label, side, method
        par = runtime.parameters.get(key) if runtime is not None else None
        if par is None or par.model is None:
            reason = "missing_parameters"
            continue
        if (not par.model_id or date.fromisoformat(par.trained_through) >= at.date()
                or instant(par.available_at) > at):
            raise ValueError("Unavailable T4 parameters")
        return (group, key, par), None
    return None, reason


def check(plan, at, side, quantity, inputs, runtime):
    from .t4_routing import instant, MINUTE, IMMEDIATE
    if "core_selection" not in plan:
        if (instant(inputs["membership_at"]) > at or inputs["asset"] != inputs["member"]["asset"]
                or inputs["member"]["day"] != at.date().isoformat()):
            raise ValueError("Mismatched or late T4 member")
        plan["core_selection"] = choose(inputs, side, quantity, at, runtime)
        plan["core_order"] = inputs["asset"], side, account.positive(quantity)
    if plan["core_order"] != (inputs["asset"], side, account.positive(quantity)):
        raise ValueError("Changed T4 release")
    selected, missing = plan["core_selection"]
    meta = dict(policy=POLICY, source_id=inputs["source_id"])
    if selected is None:
        return IMMEDIATE, None, missing, meta
    group, (label, _, method), par = selected
    meta.update(model_id=par.model_id, trained_through=par.trained_through, cohort=label)
    minute = (at-plan["op"]) // MINUTE
    if minute == plan["deadline"]:
        return method, group, "deadline", meta
    from .t4_core_predict import infer, warming_up
    if warming_up(method, minute):
        return None
    frame = runtime.read(inputs["asset"], label, side, at)
    if frame is not None:
        last, available = frame["last_bar"], instant(frame["available_at"])
        if (type(last) is not int or not -1 <= last <= minute-clock.LAG or available > at
                or (last >= 0 and available < plan["op"]+(last+clock.LAG)*MINUTE)
                or any(k in frame for k in ("actions", "scores", "trigger_at", "start"))):
            raise ValueError("Invalid T4 feature release")
        start = infer(method, par.model, frame, asset=inputs["asset"], side=side,
                      minute=minute, remaining=plan["deadline"]-minute)
        if start is not None:
            plan["inferences"] = plan.get("inferences", 0) + 1
            return (method, group, "start_advantage", meta) if start else None
    meta["missing_method"] = method
    return IMMEDIATE, group, "missing_features", meta
