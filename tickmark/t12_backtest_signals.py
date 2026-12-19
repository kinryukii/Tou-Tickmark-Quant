"""As-of projection. Keep raw labels and realized relationships out of account inputs."""
from collections import Counter
from contextlib import closing
from itertools import groupby
import math
import sqlite3

import numpy as np
import pyarrow.dataset as ds

from . import (data, storage, study, t1_fit, t1_market, t2_dcc, t2_etf, t2_etf_state,
               t2_tech_shared, t2_tech_vtwo as tech, t12_backtest as preset)
from .layout import safe_child
from .t3_long_inputs import END

PAYLOAD = "decisions.jsonl.gz"
CLOCKS = ("session", "decision_at")
HORIZON = ("execution_start", "end_at")
FORECAST = (*CLOCKS, *HORIZON, "target_etf", "theme", "theme_anchor", "market_age", "fold_start")
MATRIX = (*CLOCKS, "reference", "symbols", "stable_updates", "dcc")
MARKET = (*t1_market.FEATURES, "trend_1", "trend_5", "trend_60", "pool_coverage",
          "pool_direction_diverges", "pool_dispersion")


def _clock(value):
    stamp = data._stamp(value)
    if stamp >= END:
        raise ValueError("Outside development time")
    return stamp


def _day(row):
    day = row["session"]
    if _clock(row["decision_at"])[:10] != day:
        raise ValueError("Clock does not belong to session")
    return day


def session_files(project):
    """Bind the shared trading sessions, including the tail after the last T3 decision."""
    from . import t1_history
    return {p.relative_to(project.data).as_posix(): storage.file_hash(p)
            for p in t1_history._cal_files(project.data, END)}


def horizon_grid(calendar, official):
    """The same T3 close+5 convention as t2_tech_inputs, including half-days."""
    from datetime import timedelta
    from . import t2_etf_legacy
    if not official or not calendar:
        raise ValueError("Missing shared trading calendar")
    sessions = {d: clocks[2] for d, clocks in official.items()}
    first = min(official)
    for d, at in calendar.items():
        if d >= first and sessions.get(d) != at:
            raise ValueError("T3 decision differs from the official session")
        sessions[d] = at
    days = sorted(sessions)
    clocks = [sessions[d] for d in days]
    opened, closed = t2_etf_legacy._session_clocks(days, clocks, official)
    for i, d in enumerate(days):
        if d < first:
            closed[i] = (data.timestamp(clocks[i]) - timedelta(minutes=5)).isoformat()
    result = {}
    for i, d in enumerate(days):
        if d not in calendar:
            continue
        if i + 5 >= len(days) or not clocks[i] < opened[i+1] < closed[i+5] < END:
            raise ValueError("Missing five-session execution horizon")
        result[d] = (days[i-1] if i else None, opened[i+1], closed[i+5])
    return result


def session_windows(project, spec, calendar):
    from . import t1_history
    files = session_files(project)
    if storage.digest(files) != spec["grid"]["sessions_hash"]:
        raise ValueError("Changed shared session calendar")
    paths = [safe_child(project.data, name) for name in files]
    return horizon_grid(calendar, t1_history._calendar(paths, END))


def validate_clocks(row, at, window):
    """A missing forecast is admissible. A different execution interval is not."""
    previous, opening, close = window
    day = at[:10]
    if row["as_of"] != at or not at < opening < close < END:
        raise ValueError("Invalid shared execution clock")
    a, b = row["T1"], row["T2"]
    for state in (a["environment"], b["industry"]):
        if state is None:
            continue
        age = state["age_sessions"]
        clocks = state["states"].values() if "states" in state else (state,)
        if (type(age) is not int or age not in (0, 1) or not state["session"]
                or state["session"] != (previous if age else day)
                or any(_clock(x["decision_at"])[:10] != state["session"]
                       or _clock(x["decision_at"]) > at for x in clocks)):
            raise ValueError("Late or stale state")
    panel = b["technology"]
    if panel is not None and _clock(panel["fold_start"]) > _clock(panel["decision_at"]):
        raise ValueError("Invalid T2 forecast origin")
    for forecast in (*a["forecasts"].values(), *([panel] if panel is not None else [])):
        stamp = _clock(forecast["decision_at"])
        if (stamp[:10] != day or stamp > at or _clock(forecast["execution_start"]) != opening
                or _clock(forecast["end_at"]) != close):
            raise ValueError("Forecast differs from the shared five-session window")


def grid(spec, calendar):
    span = spec["grid"]
    days = sorted(calendar)
    if (storage.digest(calendar) != span["calendar_hash"]
            or any(_clock(calendar[d]) != calendar[d] or calendar[d][:10] != d for d in days)):
        raise ValueError("Invalid decision calendar")
    start = days.index(span["first_clock"][:10])
    if (len(days) - start != span["oof_sessions"] or calendar[days[start]] != span["first_clock"]
            or calendar[days[-1]] != span["last_clock"]):
        raise ValueError("Truncated T3 decision grid")
    return days, start


def _bound(path, expected):
    if storage.file_hash(path) != expected:
        raise ValueError("Source integrity failure: " + path.name)
    return path


def _state_path(project, spec):
    b = spec["T1"]
    path = project.path("results", "development", "t1", t1_market.VARIANT, b["market"], "markets.jsonl.gz")
    return _bound(path, b["states_sha256"])


def _industry_path(project, spec):
    b = spec["T2"]
    path = project.path("results", "development", "t2", t2_etf.VARIANT, b["industry_run"], "state.jsonl.gz")
    return _bound(path, b["state_sha256"])


def _link_path(project, spec):
    b = spec["T2"]
    run = b["linkage"]
    index = safe_child(tech.v1.scope(project, "training", run), "index")
    manifest = tech.fit.verify(index, dict(run=run), ["index.json"])
    info = storage.read(safe_child(index, "index.json"))
    root = safe_child(tech.v1.scope(project, "results", run), "linkage")
    record = storage.read(safe_child(root, "manifest.json"))
    if (storage.digest(manifest) != b["index"] or storage.digest(record) != info["linkage"]
            or record["identity"] != dict(run=run)):
        raise ValueError("Wrong XLK linkage dependency")
    name = tech.v1.linkage.FILES[0]
    return _bound(safe_child(root, name), record["files"][name])


def _tech_path(project, spec):
    b = spec["T2"]["fit"]
    run = b["run"]
    index = safe_child(tech.root(project, "training", run), "index")
    saved = storage.read(safe_child(index, "index.json"))["spec"]
    if storage.digest(dict(stage="fit", spec=saved)) != run or tech.check(project, saved, run, deep=False) != b:
        raise ValueError("Wrong technology prediction release")
    return safe_child(tech.root(project, "results", run), tech.forward.FILES[0])


def _project(path, columns, days):
    # Restrict the Parquet scan itself. No realized returns, post-event masks or future labels.
    field = ds.field("session")
    filt = (field >= min(days)) & (field <= max(days)) & (field < END)
    batches = ds.dataset(str(path), format="parquet").to_batches(columns=list(columns), filter=filt,
                       batch_size=256, batch_readahead=1, fragment_readahead=1, use_threads=False)
    prior = ""
    for batch in batches:
        for row in batch.to_pylist():
            d = _day(row)
            if d < prior:
                raise ValueError("Out-of-order input")
            prior = d
            if d in days:
                yield row


def _t1_forecasts(project, spec, calendar):
    result = {}
    own = spec["T1"]["forecast"]
    for row in t1_fit.iter_oof(project, "development", own, method=t1_fit.PRIMARY):
        asset = row["asset"]
        if asset not in t1_market.SYMBOLS:
            continue
        stamp = _clock(row["decision_at"])
        d = stamp[:10]
        if d not in calendar or stamp > calendar[d]:
            continue
        start, stop = _clock(row["available_at"]), _clock(row["end_at"])
        value = row["prediction"]
        if (asset in result.get(d, {}) or not calendar[d] < start <= stop
                or _clock(row["features_available_at"]) > stamp or row["method"] != t1_fit.PRIMARY
                or row["unit"] != "return" or value is not None and not math.isfinite(value)):
            raise ValueError("Invalid T1 historical forecast")
        result.setdefault(d, {})[asset] = dict(sample_id=row["sample_id"], decision_at=stamp,
            execution_start=start, end_at=stop, own_return_5d=value, missing_reason=row["missing_reason"])
    return result


def environment(rows, days, calendar):
    records = {s: {} for s in t1_market.SYMBOLS}
    align = {s: {} for s in records}
    for row in rows:
        d = _day(row)
        if d not in calendar:
            continue
        asset = row["asset"]
        if d in records[asset]:
            raise ValueError("Duplicate market observation")
        state = row["market"]
        clock = _clock(row["decision_at"])
        align[asset][d] = clock, tuple(state[k] for k in tech.panel.MARKET)
        records[asset][d] = dict(decision_at=clock, official_calendar=row["official_calendar"],
                                **{k: state[k] for k in MARKET})
    _, used = tech.panel.align_markets(align, days, [calendar[d] for d in days])
    for i, age in enumerate(used):
        if age < 0:
            yield None
        else:
            date = days[i - age]
            yield dict(session=date, age_sessions=int(age), states={s: v[date] for s, v in records.items()})


def ranks(values):
    """Cross-sectional ranks only. Missing names never get a neutral numeric score."""
    if len(values) < 3:
        return {}
    a = np.asarray([list(values.values())], dtype=float)
    r = t2_tech_shared.percentile(a, np.ones_like(a, dtype=bool))[0]
    return {name: float(score) for name, score in zip(values, r, strict=True)}


def industries(rows, sectors, days, calendar):
    by_day = {}
    for row in rows:
        d = _day(row)
        if d not in calendar:
            continue
        if d in by_day:
            raise ValueError("Duplicate industry state")
        strength = {s: row["state"][s]["vs_spy_20"] for s in sectors
                    if s in row["state"] and row["state"][s]["vs_spy_20"] is not None}
        by_day[d] = dict(session=d, decision_at=_clock(row["decision_at"]), strength_20=strength)
    for i, d in enumerate(days):
        state = None
        for j in range(i, max(i - 2, -1), -1):
            x = by_day.get(days[j])
            if x and x["decision_at"] <= calendar[d]:
                state = dict(x, age_sessions=i-j, ranks=ranks(x["strength_20"]))
                break
        yield state


def technology(rows, route, at, age, fields):
    """The theme cross section has one frozen anchor per theme, regardless of fund counts."""
    forecasts = {k: {} for k in fields}
    meta = None
    for row in rows:
        s = row["target_etf"]
        day = _day(row)
        if _clock(row["decision_at"]) > at:
            continue
        theme = route["funds"][s]
        if (day != at[:10] or s in forecasts[fields[0]] or theme != row["theme"]
                or (route["anchors"][theme] == s) != row["theme_anchor"] or row["market_age"] != age):
            raise ValueError("Wrong, duplicate or misaligned T2 signal")
        current = {k: _clock(row[k]) for k in ("decision_at", "fold_start", *HORIZON)}
        if (not current["fold_start"] <= current["decision_at"] <= at < current["execution_start"] <= current["end_at"]
                or meta is not None and meta != current):
            raise ValueError("Invalid technology fold or horizon")
        meta = current
        for name in fields:
            if not math.isfinite(row[name]):
                raise ValueError("Nonfinite eligible T2 signal")
            forecasts[name][s] = row[name]
    if not meta:
        return None
    result = dict(meta, eligible=sorted(forecasts[fields[0]]))
    for name, values in forecasts.items():
        themes = {group: values[s] for group, s in route["anchors"].items() if s in values}
        result[name] = dict(funds=ranks(values), themes=ranks(themes))
    return result


def _aligned(rows, dates):
    grouped = groupby(rows, key=_day)
    current, values = next(grouped, (None, ()))
    for day in dates:
        if current == day:
            yield list(values)
            current, values = next(grouped, (None, ()))
        else:
            yield []
    if current is not None:
        raise ValueError("Non-grid session")


def matrices(project, spec, dates, calendar):
    path = _link_path(project, spec)
    funds = spec["T2"]["routing"]["funds"]
    for d, rows in zip(dates, _aligned(_project(path, MATRIX, set(dates)), dates), strict=True):
        if len(rows) > 1:
            raise ValueError("Duplicate XLK linkage")
        if not rows or _clock(rows[0]["decision_at"]) > calendar[d]:
            yield None
            continue
        row, = rows
        symbols = row["symbols"]
        n = len(symbols)
        a = t2_dcc._unpack(row["dcc"], n)
        if (row["reference"] != "XLK" or n < 2 or len(set(symbols)) != n or set(symbols) - set(funds)
                or row["stable_updates"] < t2_dcc.WARMUP or not np.isfinite(a).all()
                or np.max(abs(a)) > 1 + 1e-8 or not np.allclose(a.diagonal(), 1, rtol=0, atol=1e-8)):
            raise ValueError("Invalid XLK residual correlation")
        yield row


def decisions(project, spec, calendar):
    days, first = grid(spec, calendar)
    dates = days[first:]
    b = spec["T2"]
    fields = tuple(spec["policy"]["T2"][k] for k in ("primary", "control"))
    predictions = _t1_forecasts(project, spec, calendar)
    market = environment(t2_etf_state._rows(_state_path(project, spec)), days, calendar)
    broad = industries(t2_etf_state._rows(_industry_path(project, spec)), b["sectors"], days, calendar)
    tech_rows = _project(_tech_path(project, spec), (*FORECAST, *fields), set(dates))
    panels = _aligned(tech_rows, dates)
    links = matrices(project, spec, dates, calendar)
    for _ in range(first):
        next(market)
        next(broad)
    for day, env, state, rows, link in zip(dates, market, broad, panels, links, strict=True):
        at = calendar[day]
        age = -1 if env is None else env["age_sessions"]
        panel = technology(rows, b["routing"], at, age, fields)
        assets = predictions.get(day, {})
        missing = {s: assets[s]["missing_reason"] if s in assets else "no_visible_same_session_forecast"
                   for s in t1_market.SYMBOLS if s not in assets or assets[s]["own_return_5d"] is None}
        yield dict(as_of=at, T1=dict(environment=env, forecasts=assets, missing=missing),
                   T2=dict(industry=state, technology=panel, dcc_digest=storage.digest(link) if link else None))


def counts(row, spec):
    a, b = row["T1"], row["T2"]
    tech_day = b["technology"]
    sector = b["industry"]
    env = a["environment"]
    yield "days"
    if env:
        yield "market_age_" + str(env["age_sessions"])
    for name in t1_market.SYMBOLS:
        if name not in a["missing"]:
            yield "forecast_" + name
    if not a["missing"]:
        yield "both_market_forecasts"
    if sector and sector["ranks"]:
        yield "industry_ranks"
        yield "industry_age_" + str(sector["age_sessions"])
        if len(sector["ranks"]) == len(spec["T2"]["sectors"]):
            yield "all_sectors"
    if b["dcc_digest"]:
        yield "linkage"
    if tech_day:
        out = tech_day[spec["policy"]["T2"]["primary"]]
        if out["funds"]:
            yield "fund_ranks"
            for s in out["funds"]:
                yield "fund_" + s
        if out["themes"]:
            yield "theme_ranks"
        if len(out["funds"]) == len(spec["T2"]["routing"]["funds"]):
            yield "all_funds"
        if len(out["themes"]) == len(spec["T2"]["routing"]["anchors"]):
            yield "all_themes"
        if (not a["missing"] and env and sector and sector["ranks"] and b["dcc_digest"]
                and out["funds"] and out["themes"]):
            yield "joint_available"


def _design(key, spec):
    p = spec["policy"]
    return dict(protocol=p, protocol_id=storage.digest(p), plan=key, fit_identity=spec["T2"]["fit"])


def _header(key, spec):
    g = spec["grid"]
    return dict(plan=key, stage=storage.digest(dict(stage="evaluation", spec=_design(key, spec))),
                scope="development", cutoff_exclusive=END, sources=spec["sources"], first=g["first_clock"],
                last=g["last_clock"], days=g["oof_sessions"], t3_plan=spec["reference"]["t3_plan"])


def _receipt(project, key, spec):
    root = preset.folder(project, "results", key)
    rc = storage.read(safe_child(root, "receipt.json"))
    if any(rc.get(k) != v for k, v in _header(key, spec).items()):
        raise ValueError("Invalid T1/T2 decision receipt")
    _bound(safe_child(root, PAYLOAD), rc["sha256"])
    return rc


def verify(project, key, spec):
    rc = _receipt(project, key, spec)
    path = project.path("training", "development", "research_trials.sqlite3")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        found = db.execute("""SELECT 1 FROM attempts WHERE design_id=? AND status='completed'
                AND json_extract(result, '$.receipt_digest')=? LIMIT 1""",
                           (rc["stage"], storage.digest(rc))).fetchone()
    if not found:
        raise ValueError("Unconfirmed T1/T2 delivery")
    return rc


def prepare(project, key, spec, calendar, meter):
    dest = preset.folder(project, "results", key)
    design = _design(key, spec)
    with study.track(project.scope("training", "development"), "evaluation", design,
                     planned_fit=spec["T2"]["fit"]["run"]) as trial:
        def build(tmp):
            n = Counter()
            windows = session_windows(project, spec, calendar)
            days, first = grid(spec, calendar)
            with t2_etf._compressed(tmp, PAYLOAD) as stream:
                for d, row in zip(days[first:], decisions(project, spec, calendar), strict=True):
                    validate_clocks(row, calendar[d], windows[d])
                    n.update(counts(row, spec))
                    t2_etf._write_line(stream, row)
            if (n.pop("days", 0) != spec["grid"]["oof_sessions"] or not n["joint_available"]
                    or any(not n["fund_" + s] for s in spec["T2"]["routing"]["funds"])):
                raise ValueError("Incomplete T1/T2 development signal coverage")
            storage.write(tmp / "receipt.json", dict(_header(key, spec), coverage=dict(n),
                                                     sha256=storage.file_hash(tmp / PAYLOAD)))
        created = storage.publish(dest, build)
        rc = _receipt(project, key, spec)
        if not created:
            # A prior attempt may have published the atomic bundle but missed its SQLite commit.
            # Authenticate its decisions against the same frozen feeds before recording a recovery.
            try:
                verify(project, key, spec)
            except ValueError:
                path = safe_child(dest, PAYLOAD)
                for old, new in zip(t2_etf_state._rows(path), decisions(project, spec, calendar), strict=True):
                    if old != new:
                        raise ValueError("Published signal content differs from its frozen inputs")
        trial.result = dict(attempt=trial.attempt, stage=trial.key, classification=trial.classification,
                            plan=key, receipt_digest=storage.digest(rc), new_fits=0, new_oof=0, replays=0,
                            incremental_bytes=storage.tree_bytes(dest) if created else 0, resources=meter.snapshot())
        return trial.result


def read(project, key, spec, calendar):
    """Recover matrices from their original immutable release, never from a copied matrix table."""
    rc = verify(project, key, spec)
    days, first = grid(spec, calendar)
    dates = days[first:]
    n = Counter()
    path = safe_child(preset.folder(project, "results", key), PAYLOAD)
    windows = session_windows(project, spec, calendar)
    stored = t2_etf_state._rows(path)
    for d, row, matrix in zip(dates, stored, matrices(project, spec, dates, calendar), strict=True):
        at = calendar[d]
        a, b = row["T1"], row["T2"]
        if row["as_of"] != at or b["dcc_digest"] != (storage.digest(matrix) if matrix else None):
            raise ValueError("Misaligned T1/T2 release")
        validate_clocks(row, at, windows[d])
        for v in a["forecasts"].values():
            v["cash_relative_5d"] = v["own_return_5d"]
        panel = b["technology"]
        if panel:
            models = [panel[spec["policy"]["T2"][k]] for k in ("primary", "control")]
            for kind in ("funds", "themes"):
                p, q = (m[kind] for m in models)
                if set(p) != set(q) or any(not -1 <= v <= 1 for v in (*p.values(), *q.values())):
                    raise ValueError("Unequal rank coverage")
        n.update(counts(row, spec))
        b["dcc"] = matrix
        yield row
    if n.pop("days", 0) != rc["days"] or dict(n) != rc["coverage"]:
        raise ValueError("Incomplete T1/T2 signal delivery")
