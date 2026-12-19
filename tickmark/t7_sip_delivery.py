"""Freeze a small set of issuer/day lookups; retain only public references and results."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from urllib.parse import urlsplit

from . import data, storage, t7_roster
from .layout import safe_child

FIRST = "2020-01-02"
LAST = "2021-12-31"
STOP = "2022-01-01"
MAX_SESSIONS = 64
MAX_BYTES = 24 * 1024 * 1024


def paths(project):
    return (project.path("training", "development", "t7", "sip-input-plan.json"),
            safe_child(project.data, "T7", "public-day-urls.json"),
            project.path("training", "development", "t7", "sip-query-plan.json"))


def _plan(project):
    plan = storage.read(paths(project)[0])
    if (storage.digest(plan["plan"]) != plan["plan_sha256"] or plan["plan"]["target"] != "T7" or
            plan["plan"]["hard_stop_exclusive"] != STOP or plan["plan"]["start"] != FIRST or
            plan["plan"]["last_possible_decision"] != LAST):
        raise ValueError("T7 preregistered research plan failed verification")
    return plan


def _validate_days(days, max_sessions=MAX_SESSIONS):
    if not 1 <= len(days) <= max_sessions:
        raise ValueError("Invalid T7 query session count")
    for day, url in days.items():
        if date.fromisoformat(day).isoformat() != day or not FIRST <= day <= LAST:
            raise ValueError("T7 date outside registered scope")
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.netloc != "www.dropbox.com"
                or not parsed.path.startswith("/scl/fo/483hqdjokj5pmk6t72z0n/")
                or not parsed.path.endswith("/" + day[:4] + "/" + day.replace("-", "") + ".zip")):
            raise ValueError("Unexpected source for SIP day lookup")


def freeze(project, cutoff):
    if data._day(cutoff) < STOP:
        raise ValueError("Earlier cutoff requires a separately bounded query protocol")
    research = _plan(project)
    _, index, dest = paths(project)
    public = storage.read(index)["days"]
    available = sorted(public)
    # Keep both vintages if the public index has them, then fill remaining slots chronologically.
    selected = set().union(*([d for d in available if d.startswith(y)][:MAX_SESSIONS//2]
                             for y in ("2020","2021")))
    selected.update([d for d in available if d not in selected][:MAX_SESSIONS-len(selected)])
    days = {d:public[d] for d in sorted(selected)}
    _validate_days(days)
    from .pipeline import CONFIG
    if len(days) <= CONFIG['first_train_dates']:
        raise ValueError("Too few public sessions for the frozen forward validation")
    spec = dict(target="T7", source="AlgoSeek NASDAQ-100 TAQ Extended", issuer="AAPL",
                parent_plan_sha256=research["plan_sha256"], cutoff=STOP,
                participation=research["plan"]["participation_rate"], days=days,
                roster_calendar_sha256=storage.digest(t7_roster.input_identity(project.data,FIRST,LAST)),
                public_origin="https://algoseek.com/ml-for-trading/",
                scope="bounded single-issuer historical lookup; retain no raw market files",
                selection="up to the first 32 public dates in each year, fill remaining slots chronologically up to 64; 13F membership required each session",
                data_budget_bytes=MAX_BYTES)
    if dest.exists():
        if storage.read(dest) != spec:
            raise ValueError("Existing T7 query protocol has a different source or range")
    else:
        storage.atomic_write(dest,spec)
    return storage.digest(spec)


EXPANDED_MAX_BYTES = 320 << 20
PER_QUARTER = 20
MAX_RANK = 20


def _expanded_path(project):
    return project.path("training", "development", "t7", "sip-query-expansion-v1.json")


def _active_query(project):
    expanded = _expanded_path(project)
    return expanded if expanded.is_file() else paths(project)[2]


def freeze_expansion(project, cutoff):
    """Register complete calendar-defined blocks before accessing any market observations."""
    from collections import Counter
    from .pipeline import CONFIG
    research = _plan(project)
    if data._day(cutoff) < STOP:
        raise ValueError("Earlier cutoff requires a separately bounded query protocol")
    old = storage.read(paths(project)[2])
    accepted = storage.read(safe_child(project.data,"T7","public-day-urls-2020-2021.json"))["days"]
    calendar = t7_roster.load(project.data,FIRST,LAST)
    counts = Counter()
    days = {}
    for day in sorted(calendar.sessions):
        current = date.fromisoformat(day)
        quarter = (current.year, (current.month - 1) // 3)
        if counts[quarter] == PER_QUARTER:
            continue
        if day not in accepted:
            raise ValueError("Public index has not yet supplied the registered date: " + day)
        days[day] = accepted[day]
        counts[quarter] += 1
    if len(days) != 8 * PER_QUARTER:
        raise ValueError("Expected eight complete historical quarters")
    _validate_days(days, 8 * PER_QUARTER)
    spec = dict(target="T7",source=old["source"],schema=2, parent_plan_sha256=research["plan_sha256"],
                previous_query_sha256=storage.digest(old), cutoff=STOP, participation=old["participation"],
                days=days, roster_calendar_sha256=storage.digest(t7_roster.input_identity(project.data,FIRST,LAST)),
                public_origin=old["public_origin"],scope="expanded SIP development; original model retained",
                selection="first 20 exchange sessions of each calendar quarter; all published Top 20 ranks each day; retain missing requested securities",
                max_rank=MAX_RANK,min_train_dates=CONFIG["first_train_dates"],fold_dates=CONFIG["fold_dates"],
                previous_input_days=sorted(old["days"]), previously_exposed_oof_dates=["2021-01-25","2021-01-26"],
                data_budget_bytes=EXPANDED_MAX_BYTES,
                purpose="measure fixed model and same-clock baseline across securities and calendar quarters; prior OOF dates are exposed")
    dest=_expanded_path(project)
    if dest.is_file():
        if storage.read(dest) != spec:
            raise ValueError("Existing frozen expansion differs from requested inputs")
    else:
        storage.atomic_write(dest,spec)
    return storage.digest(spec)


def preflight(project, cutoff):
    plan = paths(project)[0]
    query = _active_query(project)
    missing = [str(p) for p in (plan, query) if not p.is_file()]
    state = dict(target="T7", kind="real", ready=False, status="waiting_for_sip_query_plan",
                 missing=missing, cutoff=STOP)
    if missing:
        return state
    spec = storage.read(query)
    expanded = spec.get("schema") == 2
    _validate_days(spec["days"], 8 * PER_QUARTER if expanded else MAX_SESSIONS)
    if expanded and (spec["max_rank"] != MAX_RANK or len(spec["days"]) != 8 * PER_QUARTER):
        raise ValueError("T7 expansion scope mismatch")
    if (data._day(cutoff) < STOP or spec["cutoff"] != STOP or (not expanded and spec["issuer"] != "AAPL")
            or spec["parent_plan_sha256"] != _plan(project)["plan_sha256"]
            or spec["data_budget_bytes"] != (EXPANDED_MAX_BYTES if expanded else MAX_BYTES)):
        raise ValueError("T7 query exceeds registered limits")
    return {**state, "ready":True, "status":"sip_queries_ready","source":"algoseek_sip_query",
            "delivery_id":storage.digest(spec), "plan_sha256":spec["parent_plan_sha256"],
            "execution":{"participation":spec["participation"]}, "first_decision":min(spec["days"]),
            "last_decision":max(spec["days"]), "sessions":len(spec["days"])}


def rows(project, delivery_id, coverage, usage):
    from . import t7_lookup, t7_sip
    spec = storage.read(_active_query(project))
    if storage.digest(spec) != delivery_id:
        raise ValueError("T7 query protocol changed after registration")
    if storage.digest(t7_roster.input_identity(project.data,FIRST,LAST)) != spec["roster_calendar_sha256"]:
        raise ValueError("Shared 13F or calendar inputs changed")
    roster = t7_roster.load(project.data,FIRST,LAST)
    coverage["roster"] = roster.evidence
    queries = coverage["queries"] = {}
    ordered = sorted(spec["days"])
    expanded = spec.get("schema") == 2
    if expanded:
        symbols = {d: sorted(t for t,m in roster.sessions[d].assets.items() if m["rank"] <= spec["max_rank"])
                   for d in ordered}
        coverage["previously_exposed_oof_dates"] = spec["previously_exposed_oof_dates"]
        coverage["previous_input_days"] = spec["previous_input_days"]
    else:
        symbols = {d: [spec["issuer"]] if spec["issuer"] in roster.sessions[d].assets else [] for d in ordered}
    budget = t7_lookup.QueryBudget(spec["data_budget_bytes"], 4 * sum(len(v)+2 for v in symbols.values()) + 100,
                                   max_retries=60 if expanded else 5)
    eligible = iter(d for d in ordered if symbols[d])
    workers = 6 if expanded else 3
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}

        def schedule():
            day = next(eligible, None)
            if day is not None:
                pending[day] = pool.submit(t7_lookup.query_day, spec["days"][day], day,
                                           symbols[day], budget=budget, direct=expanded)

        for _ in range(workers):
            schedule()

        def fetch(day):
            payload, evidence = pending.pop(day).result()
            queries[day] = {k:evidence[k] for k in ("url","members","missing","source_size")}
            if expanded:
                queries[day]["asset_by_ticker"] = {t:roster.sessions[day].assets[t]["asset"] for t in symbols[day]}
            schedule()
            return payload

        yield from t7_sip.iter_query_samples(fetch, roster, active_days=ordered,
                                              delivery_id=delivery_id, cutoff=STOP, coverage=coverage,symbols=symbols)
    usage.update(response_bytes=budget.bytes_used, http_requests=budget.requests, retries=budget.retries,
                 byte_limit=spec["data_budget_bytes"], raw_files_retained=0)
