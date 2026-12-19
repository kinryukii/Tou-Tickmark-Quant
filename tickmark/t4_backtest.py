"""Bind T4 to T7 without trial, database or model-file discovery."""
from . import account, data, storage, t4_routing as route
from .t4_v3_component import Parameters, Runtime

SCHEMA = "t4-open30-release-v1"


def register(commands):
    cli = commands.add_parser("t4-backtest", help="describe the T4 order component (read-only)")
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("describe")
    actions.add_parser("algorithms", help="list the parameter-free T4 algorithm assignments")


def describe():
    from . import t3_peer_groups, t3_history
    clock = route.clock
    return dict(schema=SCHEMA, target="T4", cutoff_exclusive=data.HARD_STOP,
                order_owner="T7", emergency_priority="T6", ledger="M4", trade_authority=False,
                core=route.core.describe(),
                timings=list(route.MODES), first_check=clock.FIRST, earliest_fill=clock.START,
                delay=[clock.execution.NORMAL_DELAY, clock.execution.STRESS_DELAY],
                window=clock.WINDOW, latest_from_close=clock.BUFFER, gates=dict(route.GATES),
                sectors=list(t3_history.ETFS), themes=list(t3_peer_groups.ANCHORS),
                fund_order="stock_fund_bits in the bound point-in-time delivery",
                layers=["individual security", "ETF or constituents", "XLK theme", "industry"],
                match=["asset", "session", "side", "exact released quantity"],
                evidence="core uses the current released features and in-memory parameters only",
                fallback="first admissible minute after release, identified separately")


def catalog(schema):
    """Use the original bit order. Supplemental feeds for an ETF do not create extra roles."""
    spec = describe()
    funds, themes = schema["stock_fund_bits"], schema["stock_theme_bits"]
    if (len(funds) != 27 or len(set(funds)) != len(funds) or list(funds) != sorted(funds)
            or not all(isinstance(f, str) and f.strip() for f in funds)
            or list(themes) != spec["themes"]):
        raise ValueError("Unsupported, reordered or duplicated T4 groups")
    return (*spec["sectors"], *themes, *("hold_" + s for s in funds), *("etf_" + s for s in funds))


def bind_core(row, session, *, schema, member, source_id, cutoff=data.HARD_STOP):
    """No predictions, action tape, model files or fitted state in the T7 session."""
    if any(key in session for key in ("actions", "scores", "v3_trial", "candidates", "forecasts")):
        raise ValueError("Supply only the execution session for T4 core")
    return bind(row, session, schema=schema, member=member, source_id=source_id, cutoff=cutoff)


def roles(member, schema):
    groups = route.memberships(member, schema["stock_fund_bits"], schema["stock_theme_bits"], describe()["sectors"])
    if member["industry_or_etf"].startswith("etf_"):
        if member.get("segment") in (None, ""):
            raise ValueError("ETF instrument requires a dated strategy segment")
        return groups
    rank = member.get("rank")
    return ("asset_" + member["asset"], *groups) if type(rank) is int and 1 <= rank <= 150 else ()


def bind(row, session, *, schema, member, source_id, forecasts=None, cutoff=data.HARD_STOP):
    """Omit forecasts for the algorithm-only component. Keep the separate minute-score interface."""
    if "v3_trial" in session or "actions" in session or session.get("core_policy", route.core.POLICY) != route.core.POLICY:
        raise ValueError("Unknown or retired T4 binding")
    if forecasts is None:
        if session.get("candidates") or "scores" in session or "forecasts" in session:
            raise ValueError("T4 core cannot consume cached signals")
        session = dict(session, core_policy=route.core.POLICY)
        forecasts = ()
    elif "core_policy" in session:
        raise ValueError("Cannot combine score and algorithm bindings")
    groups = catalog(schema)
    op, _ = route.session(session["open_at"], session["close_at"], cutoff)
    day = op.date().isoformat()
    asset = row["asset"]
    if (not source_id or not asset or asset != member["asset"] or asset != session["asset"]
            or member["day"] != day or route.instant(row["available_at"]).date() != op.date()
            or route.instant(row["decision_at"]) > route.instant(row["available_at"])
            or session["currency"] != "USD" or session["price_basis"] != "as_traded"
            or route.instant(member["available_at"]) > op + route.clock.FIRST * route.MINUTE):
        raise ValueError("Wrong T4 security, date, currency, publication time or price basis")
    applicable = roles(member, schema)
    rows, seen = [], set()
    for item in forecasts:
        key = (item["group"], item["side"], account.positive(item["quantity"]), item["method"])
        if (key in seen or item["group"] not in applicable or item["asset"] != asset or item["day"] != day
                or item["kind"] != "oof" or not item["fold_id"] or not item["model_id"]
                or item["source_id"] != source_id or item.get("segment") != member.get("segment")):
            raise ValueError("Duplicate or incompatible T4 out-of-fold release")
        route.validate_candidate(item, day)
        seen.add(key)
        rows.append(item)
    payload = dict(session, schema=SCHEMA, source_id=source_id, membership_at=member["available_at"],
                   groups=list(applicable), candidates=rows, member=member, catalog_id=storage.digest(groups),
                   stock_fund_bits=schema["stock_fund_bits"], stock_theme_bits=schema["stock_theme_bits"])
    return dict(row, execution_day=payload)


def verify(row, cutoff):
    """Rebuild the PIT routes from the frozen member record instead of trusting a caller-supplied group."""
    day = row["execution_day"]
    if not day or day.get("schema") != SCHEMA:
        raise ValueError("Unbound development T4 session")
    forecasts = None if "core_policy" in day else day["candidates"]
    expected = bind(row, day, schema=day, member=day["member"], forecasts=forecasts,
                    source_id=day["source_id"], cutoff=cutoff)
    if day != expected["execution_day"]:
        raise ValueError("T4 membership or algorithm binding differs from its source")


def registrations(template, *, rules=None, holding=None):
    """One T7 run. Only T4 changes across paired branches; T3 comparisons remain unchanged."""
    from . import t7_review, t8_portfolio
    base = [b for b in template["branches"] if b["role"] == "complete"]
    if len(base) != 1 or template["schema"] != t8_portfolio.SCHEMA or "common_support" in template:
        raise ValueError("Supply one account template with its complete T7 path")
    settings = {k:v for k,v in template.items() if k not in ("branches","paired_component","study_id")}
    settings.update(execution_model=account.VOLUME_CAPPED, paired_component="T4",
                    account_rules=t7_review.rules(rules if rules is not None else settings.get("account_rules",{})))
    def branch(role, method):
        return dict(base[0], role=role,name=method,replaced=None,
                    components=dict(base[0]["components"], T4=method, T5=holding or base[0]["components"]["T5"]))
    out = []
    for name in (route.IMMEDIATE,route.WAIT,route.LAST):
        spec = dict(settings,branches=[branch("baseline",name),branch("complete",route.GROUPED)])
        out.append(dict(spec,study_id="t4_"+storage.digest(spec)))
    return t8_portfolio.bind_family(out)


def execute(project, args):
    if args.action == "describe":
        return describe()
    if args.action == "algorithms":
        return route.core.describe()
    raise ValueError("Unknown T4 component action")
