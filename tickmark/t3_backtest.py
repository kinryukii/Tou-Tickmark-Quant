"""T3 configuration and later signal handoff. Neither action starts a portfolio backtest."""
import json

from . import (account, pipeline, storage, t3_backtest_delivery as delivery,
               t3_backtest_rules as rules, t3_backtest_sources as sources, t3_long_inputs as li,
               t7_position, t8_portfolio)
from .layout import safe_child

SCHEMA = "t3-development-backtest-plan-v1"


def register(commands):
    cmd = commands.add_parser("t3-backtest", help="configure T3 or preflight a frozen development preset")
    actions = cmd.add_subparsers(dest="action", required=True)
    make = actions.add_parser("configure", help="freeze the existing OOF inputs and controls, no replay")
    for key in ("daily-report", "cash-supplement", "industry"):
        make.add_argument("--" + key, required=True)
    for action, helptext in (("status", "verify the complete plan and check the active T8 binding"),
                             ("prepare", "explicitly project historical T3 decisions for a later account run")):
        sub = actions.add_parser(action, help=helptext)
        sub.add_argument("--plan", required=True)


def plan_root(project, key):
    return li.path(project, "training", "backtest-plans", li.digest_key(key))


def recipe(ctx):
    policy = rules.policy()
    # Keep the three releases distinct even when a sleeve selects the same security.
    versions = [__file__, *(m.__file__ for m in (rules, sources, delivery, sources.projection, sources.read,
                sources.study, delivery.metrics, t7_position, t8_portfolio, account, pipeline))]
    spec = dict(schema=SCHEMA, policy=policy, inputs=ctx.summary, implementation=[storage.file_hash(p) for p in versions],
                account_template=dict(components=t8_portfolio.SIMPLE, initial_cash_usd=pipeline.CONFIG["initial_cash_usd"],
                        variants=list(rules.PORTFOLIOS), paired_component="T3", sizing="external T7 frozen budget",
                        clock="all OOF decision clocks, include abstentions, no truncated window",
                        evaluation="no portfolio replay until matched T7 versions and M4 execution input are supplied"))
    return json.loads(storage.encode(spec))


def load(project, key):
    folder = plan_root(project, key)
    saved = storage.read(safe_child(folder, "plan.json"))
    if (key != storage.digest(saved) or saved["schema"] != SCHEMA or saved["policy"]["scope"] != "development"
            or saved["policy"]["formal_test"] is not False or saved["policy"]["live"] is not False
            or saved["policy"]["cutoff_exclusive"] != li.END):
        raise ValueError("Unrecognized or changed T3 plan")
    ctx = sources.resolve(project, saved["inputs"]["reference"])
    if storage.digest(recipe(ctx)) != key:
        raise ValueError("T3 inputs or policy changed since configuration")
    return ctx, saved


def configure(project, ref):
    ctx = sources.resolve(project, ref)
    spec = recipe(ctx)
    key = storage.digest(spec)
    folder = plan_root(project, key)
    created = storage.publish(folder, lambda tmp: storage.write(tmp / "plan.json", spec))
    file = safe_child(folder, "plan.json")
    if storage.read(file) != spec or storage.digest(spec) != key:
        raise ValueError("T3 plan publication differs from the verified recipe")
    return key, ctx, spec, file.stat().st_size if created else 0


def handoff(key):
    return {book: rules.source_id(key, book) for book in rules.PORTFOLIOS}


def registrations(key, spec, span, *, t7_runs, execution_inputs, account_id, common, end_at, scope="development"):
    """Build native T8 pairwise registrations, never auto-run them or alter an existing manifest."""
    inputs = spec["inputs"]
    if (key != storage.digest(spec) or spec["schema"] != SCHEMA or span["plan"] != key
            or span["scope"] != scope or scope not in ("development", "engineering")
            or set(common) != {"T1", "T2", "T6"} or set(t7_runs) != set(rules.PORTFOLIOS)
            or len(set(t7_runs.values())) != len(t7_runs)):
        raise ValueError("Invalid T3 account binding")
    if (span["first"] != inputs["first_clock"] or span["last"] != inputs["last_clock"]
            or not span["first"] <= span["last"] < end_at < li.END or span["cutoff_exclusive"] != li.END
            or span["days"] != inputs["oof_sessions"]):
        raise ValueError("T3 backtest must span the full frozen decision grid")
    baseline = handoff(key)
    template = spec["account_template"]
    settings = spec["policy"]["comparisons"]

    def branch(book, role):
        components = dict(common, **template["components"], T7=settings["variant"], T3=baseline[book])
        return dict(name=book, role=role, replaced=None, run_id=li.digest_key(t7_runs[book]),
                    variant=components["T7"], components=components)

    plans = []
    for control in settings["controls"]:
        for scenario in settings["round_trip_bps"]:
            item = dict(schema=t8_portfolio.SCHEMA, scope=scope, kind="real" if scope == "development" else "synthetic",
                        account_id=account_id, initial_cash_usd=template["initial_cash_usd"], scenario=scenario,
                        exclusive_cutoff=li.END, first_decision=span["first"], end_at=end_at,
                        execution_inputs=li.digest_key(execution_inputs), execution_model=settings["execution_model"],
                        paired_component="T3", branches=[branch(control, "baseline"), branch("candidate", "complete")])
            item["study_id"] = "t3_" + storage.digest(item)
            plans.append(item)
    return plans


def inspect_active(project, key, spec):
    """Read the existing development registration only. Never infer a plan from a folder name."""
    path = safe_child(project.data, t8_portfolio.MANIFEST)
    t7 = safe_child(project.data, t7_position.MANIFEST)
    state = dict(ready=False, active_t7="absent", active_t8="absent", reasons=[])
    if t7.is_file():
        ref = storage.read(t7)
        state["active_t7"] = "incompatible"
        if ref.get("kind") == "real" and ref.get("exclusive_cutoff") == li.END:
            registered = handoff(key)
            state["active_t7"] = next((book for book, uid in registered.items()
                                       if ref["sources"]["T3"] == uid), "different_T3_version")
            periods = ref["partitions"]
            state["t7_partitions"] = len(periods)
            if periods and all(x["last_knowledge_date"] < li.END for x in periods):
                state["t7_delivery"] = [min(x["first"] for x in periods), max(x["last"] for x in periods)]
    if not path.is_file():
        if state["active_t7"] == "absent":
            state["reasons"].append("no_T7_default")
        elif state["active_t7"] not in rules.PORTFOLIOS:
            state["reasons"].append("different_T7_input")
        state["reasons"].append("no_T8_registration")
        return state
    reg = storage.read(path)
    if (reg.get("scope") != "development" or reg.get("kind") != "real"
            or reg.get("exclusive_cutoff") != li.END or reg.get("end_at", "z") >= li.END):
        return dict(state, active_t8="incompatible", reasons=["wrong_scope_or_cutoff"])
    state["active_t8"] = "registered"
    state["window"] = [reg["first_decision"], reg["end_at"]]
    issues = state["reasons"]
    inp = spec["inputs"]
    if reg["first_decision"] != inp["first_clock"] or reg["end_at"][:10] <= inp["source_dates"][1]:
        issues.append("window_mismatch")
    expected = handoff(key)
    used = {row.get("role"): row["components"]["T3"] for row in reg["branches"]}
    if (used.get("complete") != expected["candidate"]
            or used.get("baseline") not in [expected[n] for n in rules.PORTFOLIOS[1:]]):
        issues.append("different_T3_version")
    settings = spec["policy"]["comparisons"]
    if (reg.get("paired_component") != "T3"
            or any(r.get("variant") != settings["variant"] for r in reg["branches"])
            or reg.get("execution_model", account.VOLUME_CAPPED) != settings["execution_model"]):
        issues.append("different_comparison")
    bundle = project.path("results", "development", "execution_inputs", li.digest_key(reg["execution_inputs"]))
    if not safe_child(bundle, "manifest.json").is_file():
        issues.append("missing_execution_bundle")
    if any(not project.path("results", "development", "t7_position", li.digest_key(row["run_id"]),
                            "receipt.json").is_file() for row in reg["branches"]):
        issues.append("missing_T7_releases")
    if not issues:
        t8_portfolio._settings(project, reg, "development")
        state["ready"] = True
    return state


def execute(project, args):
    if args.action == "configure":
        ref = dict(daily_report=args.daily_report, cash_supplement=args.cash_supplement, industry=args.industry)
        key, ctx, spec, size = configure(project, ref)
    elif args.action in ("status", "prepare"):
        key, size = args.plan, 0
        ctx, spec = load(project, key)
    else:
        raise ValueError("No live or trade command")
    result = dict(status="configured", plan=key, file=str(plan_root(project, key) / "plan.json"),
                  scope="development", preset=rules.NAME, dates=ctx.summary["source_dates"],
                  configured=True, independent_test=False, new_oof=0,
                  first_oof=ctx.summary["first_oof"], oof_sessions=ctx.summary["oof_sessions"],
                  theme_start=ctx.summary["theme_start"], group_count=len(spec["policy"]["groups"]),
                  accounts=handoff(key), primary=list(rules.FUNDED), account=inspect_active(project, key, spec),
                  new_plan_bytes=size, forecast_rows_read=0, new_fits=0, replays=0, live=False)
    if args.action == "prepare":
        result.pop("forecast_rows_read")
        result["signals"] = delivery.prepare(ctx, key, spec["policy"])
        result["status"] = "decisions_prepared"
    else:
        result["signals_prepared"] = False
        if delivery.folder(project, key).is_dir():
            delivery.verify(project, key)
            result["signals_prepared"] = True
    return result
