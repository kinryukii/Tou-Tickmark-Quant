"""Frozen decision projection for T7. Never materialize a second forecast or an account ledger."""
from collections import Counter
import json

import numpy as np

from . import (storage, study, t3_backtest_rules as rules, t3_backtest_sources as sources,
               t3_long_inputs as li, t3_long_metrics as metrics)
from .layout import safe_child


def _number(v):
    return None if np.isnan(v) else float(v)


def _observable(g, i, fields):
    names = list(g.names["enhanced"])
    return {k: _number(g.x["enhanced"][i, names.index(k)]) for k in fields}


def summarize(d, g, forecasts, policy):
    """Use only fields known at the decision. No ex-post filtering or replacement of winners."""
    mask = metrics.eligible(d, g)
    idx = np.flatnonzero(mask)
    if (any(k not in forecasts or len(forecasts[k]) != len(mask) for k in policy["fields"])
            or np.any(g.rank[idx] < 1) or np.any(g.entry[idx] <= g.decision[idx])
            or np.any(g.end[idx] <= g.entry[idx]) or np.any(g.end[idx] >= li.END)):
        raise ValueError("Unaligned T3 decision input " + g.name)
    by_day = np.searchsorted(g.day[idx], np.arange(len(d.days) + 1))
    for j in range(d.starts[0], len(d.days)):
        clock = d.clocks[j]
        ids = idx[by_day[j]:by_day[j + 1]]
        if any(g.decision[i] != clock for i in ids):
            raise ValueError("Decision clock mismatch")
        slate = [rules.Score(str(g.asset[i]), {k: _number(forecasts[k][i]) for k in policy["fields"]})
                 for i in ids]
        result = rules.select(g.name, policy, slate)
        if policy["role"] == "primary":
            result["universe"] = sorted(x.asset for x in slate)
            # Preserve the full-slate choice. A separate common-slate diagnostic never drives a target.
            required = set(policy["accounts"].values())
            shared = [x for x in slate if all(x.values[k] is not None for k in required)]
            result["matched"] = rules.select(g.name, {"fields": sorted(required)}, [
                rules.Score(x.asset, {k: x.values[k] for k in required}) for x in shared])
        if policy.get("stress_exclude"):
            asset = policy["stress_exclude"]
            remaining = [x for x in slate if x.asset != asset]
            result["excluded_present"] = len(remaining) < len(slate)
            if result["excluded_present"]:
                result["without_excluded"] = rules.select(g.name, policy, remaining)
        if policy.get("observe"):
            # WCLD has no dedicated fitted estimator. Report coverage only, without manufacturing a score.
            obs = [_observable(g, i, policy["observe"]) for i in ids]
            result["feature_support"] = {k: sum(r[k] is not None for r in obs) for k in policy["observe"]}
        yield clock, result


def decisions(ctx, policy):
    calendar = ctx.ready[1]["calendar"]
    start = ctx.summary["first_oof"]
    groups = policy["groups"]
    days = {calendar[day]: {} for day in sorted(calendar) if day >= start}
    seen = set()
    for group, d, g, scores in sources.project_groups(ctx, groups):
        if group not in groups or group in seen or g.name != group:
            raise ValueError("Wrong historical T3 cohort")
        seen.add(group)
        for clock, summary in summarize(d, g, scores, groups[group]):
            if clock not in days or group in days[clock]:
                raise ValueError("Unregistered or repeated decision clock")
            days[clock][group] = summary
    if seen != set(groups):
        raise ValueError("Incomplete T3 cohort set")
    for clock, view in days.items():
        if not (set(rules.FUNDED) | set(rules.WATCH)).issubset(view):
            raise ValueError("Missing primary panel")
        for book in rules.PORTFOLIOS:
            rules.targets(clock, groups, view, book)
        yield {"as_of": clock, "groups": view}


def folder(project, plan_id):
    return li.path(project, "results", "backtest-signals", li.digest_key(plan_id))


def verify(project, plan_id):
    root = folder(project, plan_id)
    rc = storage.read(safe_child(root, "receipt.json"))
    payload = safe_child(root, "decisions.jsonl")
    if (rc["plan"] != plan_id or rc["cutoff_exclusive"] != li.END or rc["scope"] != "development"
            or not rc["first"] <= rc["last"] < li.END or rc["days"] < 1
            or storage.file_hash(payload) != rc["sha256"]):
        raise ValueError("Unverified T3 decision stream")
    return rc


def prepare(ctx, plan_id, policy):
    """Explicit later action only. No model fitting, order generation or portfolio replay."""
    root = folder(ctx.project, plan_id)
    design = dict(protocol=policy, protocol_id=storage.digest(policy), plan=plan_id,
                  fit_identity=ctx.summary["fit_identity"])
    with study.track(li.scope(ctx.project), "evaluation", design,
                     planned_fit=ctx.summary["fits"]["controls"]) as trial:
        def build(tmp):
            counts = Counter()
            first, last = None, None
            dest = tmp / "decisions.jsonl"
            with dest.open("wb") as out:
                for row in decisions(ctx, policy):
                    out.write(storage.encode(row) + b"\n")
                    first, last = first or row["as_of"], row["as_of"]
                    counts["days"] += 1
                    for n in rules.FUNDED:
                        main = policy["groups"][n]["leader"]
                        counts[n] += int(bool(row["groups"][n]["arms"][main]["top"]))
            if (first != ctx.summary["first_clock"] or last != ctx.summary["last_clock"]
                    or counts["days"] != ctx.summary["oof_sessions"]
                    or not all(counts[n] > 0 for n in rules.FUNDED)):
                raise ValueError("Incomplete primary decision delivery")
            storage.write(tmp / "receipt.json", dict(plan=plan_id, stage=trial.key, scope="development",
                          cutoff_exclusive=li.END, first=first, last=last, sha256=storage.file_hash(dest),
                          days=counts.pop("days"), primary_coverage=dict(counts)))
        created = storage.publish(root, build)
        rc = verify(ctx.project, plan_id)
        if rc["stage"] != trial.key:
            raise ValueError("Wrong scoring plan registration")
        trial.result = dict(rc, created=bool(created), new_fits=0, new_oof=0, replays=0,
                            incremental_bytes=storage.tree_bytes(root) if created else 0)
        return trial.result


def t7_rows(project, plan_id, book, account_id, budget):
    """Use the same T7 account and budget snapshots on all three paths."""
    rc = verify(project, plan_id)
    groups = rules.routes()
    previous = None
    count = 0
    path = safe_child(folder(project, plan_id), "decisions.jsonl")
    with path.open("rb") as f:
        for line in f:
            item = json.loads(line)
            at = item["as_of"]
            if (not rc["first"] <= at <= rc["last"] < li.END or previous is not None and at <= previous
                    or previous is None and at != rc["first"]):
                raise ValueError("Invalid decision sequence")
            x = rules.targets(at, groups, item["groups"], book)
            yield dict(x, account_id=account_id, equity_budget=budget)
            previous = at
            count += 1
    if count != rc["days"] or previous != rc["last"]:
        raise ValueError("Incomplete T7 handoff")
