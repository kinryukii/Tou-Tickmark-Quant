"""Immutable development-only T1/T2 inputs shared by the T3 comparison books."""
from contextlib import closing
import json
import sqlite3

from . import pipeline, storage
from .layout import safe_child

SCHEMA = "t12-development-backtest-plan-v1"
SCOPE = "development"


def register(commands):
    cli = commands.add_parser("t12-backtest", help="freeze and verify common T1/T2 inputs for T3")
    actions = cli.add_subparsers(dest="action", required=True)
    make = actions.add_parser("configure", help="bind registered releases to a T3 decision calendar")
    for name in ("t3-plan", "tech-run", "industry-run"):
        make.add_argument("--" + name, required=True)
    for name, helptext in (("prepare", "project existing development signals without fitting or trading"),
                           ("status", "check sources, settings and publication"),
                           ("verify", "read and check every prepared decision and matrix")):
        actions.add_parser(name, help=helptext).add_argument("--plan", required=True)


def policy():
    from . import t1_fit, t2_dcc, t3_long_inputs as li
    return dict(target="T2", variant="t12_shared_backtest", scope=SCOPE, cutoff_exclusive=li.END,
                exposure="previously examined development history", independent_test=False,
                formal_test=False, live=False, refit=False, account_sizing="external T7",
                T1=dict(objects=["SPY", "QQQ"], primary=t1_fit.PRIMARY, horizon_sessions=5,
                        cash_relative="verified zero-interest USD alias of own return",
                        forecast="same session only, strictly mature history, missing stays null",
                        environment="common SPY and QQQ state available by decision, at most one session old",
                        use="context only, no automatic market timing or leverage"),
                T2=dict(industry="11 sectors vs SPY, observed relative strength over 20 sessions",
                        technology="27 ETFs vs XLK, 9 separate single-anchor themes",
                        primary="hier_excess_xlk", control="pool_excess_xlk", horizon_sessions=5,
                        timing="next open to fifth close, exact visible session only for forecasts",
                        rank="daily centered percentile midrank, higher is stronger, at least 3 per panel",
                        missing="no imputation or fallback to a different model",
                        linkage=dict(method="dcc", reference="XLK", warmup=t2_dcc.WARMUP,
                                     representation="packed upper triangle including diagonal, symbol order"),
                        active_tilt=False, use="observation only, no change to T3 eligibility or funding"),
                comparison="same T1/T2 for each T3 book, no score blending, no trades")


def describe():
    return dict(entry="python -B -m tickmark t12-backtest", actions=["configure", "prepare", "status", "verify"],
                policy=policy())


def folder(project, role, key):
    from .t3_long_inputs import digest_key
    leaf = {"training": "backtest-plans", "results": "backtest-signals"}[role]
    return project.path(role, SCOPE, "t12", leaf, digest_key(key))


def _fit(project, key, variant, *, by_run=False):
    from .t3_long_inputs import digest_key
    path = project.path("training", SCOPE, "research_trials.sqlite3")
    match = "json_extract(a.result,'$.run')" if by_run else "d.id"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute(f"""SELECT d.spec,a.result FROM designs d JOIN attempts a ON a.design_id=d.id
            WHERE d.stage='fit' AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T2'
            AND json_extract(d.spec,'$.protocol.variant')=? AND {match}=? ORDER BY a.id DESC LIMIT 1""",
                         (variant, digest_key(key))).fetchone()
    if not row:
        raise ValueError("Unregistered T2 release " + variant)
    spec, result = map(json.loads, row)
    if result["run"] != key or storage.digest(spec if by_run else dict(stage="fit", spec=spec)) != key:
        raise ValueError("Inconsistent T2 release")
    return spec, result


def _routes(inputs, grid):
    routes = inputs["routes"]
    funds = {k[5:]: v for k, v in routes.items() if k.startswith("fund_")}
    anchors = {k: v["anchor"] for k, v in routes.items() if not k.startswith("fund_")}
    if (inputs["t3"]["daily-input"]["id"] != grid["input"] or len(funds) != 27
            or len(anchors) != 9 or len(set(anchors.values())) != 9
            or any(funds[a]["theme"] != n for n, a in anchors.items())
            or any(v["symbol"] != s or anchors[v["theme"]] != v["anchor"] for s, v in funds.items())
            or any(routes[k]["anchor"] != s for k, s in grid["anchors"].items())):
        raise ValueError("Incompatible T2 and T3 routing")
    return dict(funds={s: v["theme"] for s, v in funds.items()}, anchors=anchors,
                t3_groups=sorted(grid["anchors"]), t3_theme_start=grid["theme_start"])


def resolve(project, reference):
    """Bind existing fit receipts and source metadata before decoding any signal rows."""
    from . import (t1_fit, t2_etf, t2_tech_vtwo as tech, t2_training, t3_backtest as t3,
                   t3_long_inputs as li, t7_hierarchy_inputs as hierarchy)
    p = policy()
    if pipeline.CONFIG["development_end_exclusive"] != li.END or tech.src.CUT != li.END:
        raise ValueError("Development cutoff mismatch")
    vs, receipt = _fit(project, reference["tech_run"], tech.VARIANT)
    inputs = vs["inputs"]
    current, _, _ = tech.preflight(project, pipeline.CONFIG, inputs["reference"])
    if storage.digest(current) != storage.digest(vs) or not receipt["reload_verified"]:
        raise ValueError("Technology source changed")
    snapshot = inputs["snapshot"]
    own = t2_training._t1_reference(project, SCOPE, snapshot, li.END, historical=True)
    if (not own or own.get("primary_forecast", {}).get("method") != t1_fit.PRIMARY
            or own["primary_forecast"]["feature_version"] != t1_fit.PRIMARY_VERSION
            or own["primary_forecast"]["label_version"] != own["label_version"]
            or own["primary_forecast"]["cutoff"] != li.END):
        raise ValueError("Missing matched historical T1 primary forecasts")
    cash = hierarchy._cash_binding(project, own["run_id"], own["dataset_id"])
    run = reference["industry_run"]
    broad, _ = _fit(project, run, t2_etf.VARIANT, by_run=True)
    delivery = t2_etf.preflight(project, pipeline.CONFIG, snapshot=snapshot)
    if (not delivery["ready"] or delivery["delivery_id"] != broad["delivery_id"]
            or broad["cutoff"] != li.END or broad["protocol"]["active_tilt"] is not False):
        raise ValueError("The industry release must share the T1 historical snapshot and cutoff")
    base = project.path("results", SCOPE, "t2", t2_etf.VARIANT, run)
    manifest = storage.read(safe_child(base, "manifest.json"))
    if manifest["run"] != run:
        raise ValueError("Mismatched industry state manifest")
    ctx, t3_spec = t3.load(project, reference["t3_plan"])
    grid = ctx.summary
    route = _routes(inputs, grid)
    sectors = [s for s in delivery["symbols"] if s != "SPY"]
    if len(sectors) != 11 or set(t3_spec["policy"]["groups"]) - set(grid["anchors"]) - set(sectors):
        raise ValueError("Unrouted T3 group")
    from . import t12_backtest_signals as signals
    calendar = ctx.ready[1]["calendar"]
    span = {k: grid[k] for k in ("first_clock", "last_clock", "oof_sessions", "calendar_hash")}
    span["sessions_hash"] = storage.digest(signals.session_files(project))
    impl = pipeline._implementation("t12_backtest", "t12_backtest_signals", "t1_anchor", "t1_fit",
                                    "t2_etf_state", "t2_training", "t7_hierarchy_inputs",
                                    "t1_history", "t2_etf_legacy")
    market = dict(snapshot=snapshot, forecast=own, cash_binding=cash, market=inputs["market"],
                  states_sha256=inputs["states"])
    sector = dict(fit=receipt, routing=route, linkage=inputs["reference"], index=inputs["reference_manifest"],
                  industry_run=run, sectors=sectors, state_sha256=manifest["files"]["state.jsonl.gz"])
    ids = {}
    for component, binding in (("T1", market), ("T2", sector)):
        ids[component] = storage.digest(dict(schema=SCHEMA, component=component, policy=p[component],
                                            grid=span, binding=binding, implementation=impl))
    spec = dict(schema=SCHEMA, reference=reference, policy=p, grid=span, T1=market, T2=sector,
                sources=ids, implementation=impl, books=t3.handoff(reference["t3_plan"]))
    return json.loads(storage.encode(spec)), calendar, t3_spec


def configure(project, reference):
    spec, calendar, t3_spec = resolve(project, reference)
    key = storage.digest(spec)
    dest = folder(project, "training", key)
    made = storage.publish(dest, lambda tmp: storage.write(tmp / "plan.json", spec))
    path = safe_child(dest, "plan.json")
    if storage.read(path) != spec:
        raise ValueError("Published T1/T2 plan changed")
    return key, spec, calendar, t3_spec, path.stat().st_size if made else 0


def load(project, key):
    saved = storage.read(safe_child(folder(project, "training", key), "plan.json"))
    if saved["schema"] != SCHEMA or storage.digest(saved) != key or saved["policy"] != policy():
        raise ValueError("Invalid T1/T2 plan or policy")
    spec, calendar, t3_spec = resolve(project, saved["reference"])
    if spec != saved:
        raise ValueError("T1/T2 plan dependencies changed")
    return spec, calendar, t3_spec


def iter_days(project, key):
    """The public reader fails closed on changes to sources, coverage, ordering or linkage."""
    from . import t12_backtest_signals as signals
    spec, calendar, _ = load(project, key)
    yield from signals.read(project, key, spec, calendar)


def t7_rows(project, key, book, account_id, budget):
    """Pair common state with each existing T3 request without modifying its scores or budget."""
    spec, calendar, _ = load(project, key)
    yield from _paired_rows(project, key, book, account_id, budget, spec, calendar)


def _paired_rows(project, key, book, account_id, budget, spec, calendar):
    from . import t12_backtest_signals as signals, t3_backtest_delivery as delivery
    if book not in spec["books"]:
        raise ValueError("Unknown T3 comparison book")
    path = delivery.t7_rows(project, spec["reference"]["t3_plan"], book, account_id, budget)
    yield from pair(path, signals.read(project, key, spec, calendar))


def pair(requests, signals):
    for request, day in zip(requests, signals, strict=True):
        if request["as_of"] != day["as_of"] or request["available_at"] > day["as_of"]:
            raise ValueError("T3 request differs from the frozen T1/T2 calendar")
        yield request, day


def allocation_rows(project, key, book, account_id, budget, *, themes=(), technology_groups=None):
    """Supply explicit, dated XLK assignments keyed by decision. Never infer them from ETF ranks."""
    from . import t7_position
    spec, calendar, _ = load(project, key)
    if technology_groups is not None and not themes:
        raise ValueError("Technology assignments need registered themes")
    for request, day in _paired_rows(project, key, book, account_id, budget, spec, calendar):
        at = day["as_of"]
        row = dict(request, available_at=at, allocation_plan=key,
                   allocation_context=dict(day, sources=spec["sources"]))
        if themes:
            snapshot = (technology_groups or {}).get(at)
            if snapshot is not None:
                row.update(technology_groups=snapshot["groups"], technology_available_at=snapshot["available_at"],
                           technology_source=snapshot["source"])
            t7_position.technology_assignments(row, themes)
        yield row


def registrations(project, key, *, t6_source, t7_runs, execution_inputs, account_id, end_at):
    """Require delivered upstream signals before producing native, unsent T8 comparison specs."""
    from . import t12_backtest_signals as signals, t3_backtest as t3
    from .t3_long_inputs import digest_key
    spec, _, plan = load(project, key)
    rc = signals.verify(project, key, spec)
    t3_key = spec["reference"]["t3_plan"]
    span = t3.delivery.verify(project, t3_key)
    if any(span[k] != rc[k] for k in ("first", "last", "days", "cutoff_exclusive", "scope")):
        raise ValueError("T3 and T1/T2 coverage differ")
    return t3.registrations(t3_key, plan, span, t7_runs=t7_runs, execution_inputs=execution_inputs,
                            account_id=account_id, common=dict(spec["sources"], T6=digest_key(t6_source)),
                            end_at=end_at)


def execute(project, args):
    from . import resources, t12_backtest_signals as signals, t3_backtest_delivery as delivery
    meter = resources.JobMeter()
    size = 0
    if args.action == "configure":
        ref = dict(t3_plan=args.t3_plan, tech_run=args.tech_run, industry_run=args.industry_run)
        key, spec, calendar, _, size = configure(project, ref)
    elif args.action in ("prepare", "status", "verify"):
        key = args.plan
        spec, calendar, _ = load(project, key)
    else:
        raise ValueError("No replay or trading mode")
    root = folder(project, "results", key)
    response = dict(status="configured", plan=key, file=str(folder(project, "training", key) / "plan.json"),
                    scope=SCOPE, independent_test=False, live=False, grid=spec["grid"], sources=spec["sources"],
                    books=sorted(spec["books"]), t3_plan=spec["reference"]["t3_plan"],
                    t3_signals_prepared=delivery.folder(project, spec["reference"]["t3_plan"]).is_dir(),
                    policy=spec["policy"], new_plan_bytes=size, new_fits=0, new_oof=0, replays=0)
    if args.action == "prepare":
        response["attempt"] = signals.prepare(project, key, spec, calendar, meter)
    if args.action == "verify":
        response["checked_days"] = sum(1 for _ in signals.read(project, key, spec, calendar))
    if root.is_dir():
        response.update(status="signals_prepared", receipt=str(root / "receipt.json"),
                        signals=signals.verify(project, key, spec))
    return response
