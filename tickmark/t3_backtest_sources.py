"""Resolve the locked T3 development inputs. Configuration reads metadata, never forecast rows."""
from types import SimpleNamespace

from . import (pipeline, storage, t3_backtest_rules as rules, t3_continuous_fit as continuous,
               t3_fold_projection as projection, t3_long_bank as bank, t3_long_compare as paired,
               t3_long_features as features, t3_long_inputs as li, t3_long_members as members,
               t3_long_rank as rank, t3_long_read as read, t3_long_runner as runner,
               t3_long_wide as wide, t3_sector_train as controls, t3_signal_study as study)
from .layout import safe_child


def daily(project, key):
    directory = li.path(project, "analysis", study.NAME, "daily", li.digest_key(key))
    receipt = storage.read(safe_child(directory, "receipt.json"))
    spec = receipt["protocol"]
    protocol = spec["protocol"]
    if (receipt["report"] != key or storage.digest(dict(stage="evaluation", spec=spec)) != key
            or storage.digest(protocol) != spec["protocol_id"] or protocol["target"] != "T3"
            or protocol["design"] != li.NAME + "-" + study.NAME + "-daily"
            or protocol["cutoff_exclusive"] != li.END or pipeline.CUTOFF != li.END
            or set(protocol["upstream"]) != set(study.SCOPES)):
        raise ValueError("Expected the exact registered daily T3 development version")
    return spec


def model_fields(route, tag):
    if tag == "features":
        return [k for k in route["fields"] if k not in ("rs20", "extra")]
    return ["extra"] if "extra" in route["fields"] else []


def required_stages(groups):
    return {"ranking": [g for g in rules.FUNDED if "extra" in groups[g]["fields"]],
            "features": [g for g in rules.THEMES if model_fields(groups[g], "features")],
            "leaf34": [g for g in rules.THEMES if "extra" in groups[g]["fields"]]}


def _check_dates(tags, days):
    if (not tags or tags[-1] != "terminal" or len(tags) < 2 or tags[:-1] != sorted(set(tags[:-1]))
            or any(x not in days or x >= li.END for x in tags[:-1])):
        raise ValueError("Wrong historical fold calendar")


def _group_metadata(item, name, calendar, expected, fields):
    key, roots, proof = item
    block = read.checked_group(roots, key, name, expected=proof["groups"][name]["manifest"])
    if block["target"] != expected:
        raise ValueError("Unexpected T3 target for " + name)
    _check_dates([x["tag"] for x in block["folds"]], calendar)
    active = [x for x in block["folds"][:-1] if x["rows"]]
    if not active:
        raise ValueError("Missing active folds for " + name)
    for x in active:
        loc = safe_child(roots["results"], name, x["tag"], "oof.parquet")
        if not x["oof"] or not loc.is_file() or not loc.stat().st_size:
            raise ValueError("Missing OOF partition " + str(loc))
    # Check the registered column names and units before a long job. Projection revalidates every fold.
    last = active[-1]
    rec = safe_child(roots["training"], name, last["tag"], "receipt.json")
    if storage.file_hash(rec) != last["receipt"]:
        raise ValueError("Invalid sample fold receipt")
    cols = storage.read(rec)
    if (cols["terminal"] or cols["origin"] != calendar[last["tag"]] or cols["fit"] != key
            or cols["oof"] != last["oof"] or any(cols["units"].get(f) != "excess_return" for f in fields)):
        raise ValueError("Missing requested prediction or invalid fold " + name)
    return len(active)


def _control_metadata(item, calendar):
    key, roots, proof = item
    if controls.verified_manifest(roots, key) != proof:
        raise ValueError("Wrong continuous control manifest")
    _check_dates([x["window"] for x in proof["folds"]], calendar)
    for fold in proof["folds"][:-1]:
        tag = fold["window"]
        target = safe_child(roots["results"], tag, "receipt.json")
        if storage.file_hash(target) != fold["oof_receipt"]:
            raise ValueError("Unknown control forecast receipt")
        rec = storage.read(target)
        path = safe_child(target.parent, "oof.parquet")
        if (rec["origin"] != calendar[tag] or rec["fit"] != key or rec["rows"] != fold["rows"]
                or rec["fit_receipt"] != fold["fit_receipt"] or path.stat().st_size != rec["bytes"]):
            raise ValueError("Incomplete control forecasts")
    return len(proof["folds"]) - 1


def resolve(project, ref):
    """Bind inputs by identity and publisher, without scanning for a latest model."""
    spec = daily(project, ref["daily_report"])
    b = li.binding(project, ref["cash_supplement"], ref["industry"])
    if storage.digest(b) != spec["input"]:
        raise ValueError("Different T3 delivery")
    early = li.digest_key(spec["early"])
    upstream = spec["protocol"]["upstream"]
    original = {scope: study.source(project, b, early, scope, version)[1]["protocol"]
                for scope, version in upstream.items()}
    ready = continuous.market.panels(project, b, early)
    calendar = ready[1]["calendar"]
    dates = sorted(calendar)
    theme_days = sorted(li.verified(project, b)[1]["calendar"])
    interval = [dates[0], dates[-1], len(dates)] if dates else []
    if (not dates or not theme_days or theme_days != dates[-len(theme_days):] or dates[-1] >= li.END or any(str(clock)[:10] != day for day, clock in calendar.items())
            or original["sector"]["calendar"] != interval
            or original["themes"]["calendar"] != [*interval, theme_days[0]]):
        raise ValueError("Development coverage differs from the registered studies")
    names = members.verified(project, b)[1]["mapping"]
    routes = rules.routes()
    if not (set(rules.THEMES) | set(rules.MONITORS)).issubset(names):
        raise ValueError("Unbound T3 observation group")
    stages = required_stages(routes)
    items, counts, fit_identity = {}, {}, {}
    for tag, module in (("controls", None), ("ranking", rank), ("features", features),
                        ("leaf34", wide.Full("themes"))):
        if tag in ("controls", "ranking"):
            scope = "sector"
            key, _, roots, _ = continuous.design(project, b, early, module, ready=ready)
        else:
            scope = "themes"
            key, _, roots = runner.design(project, b, module)
        item = paired.source(key, roots)
        digest = storage.digest(item[2])
        if (digest != spec["fit_identity"].get(key) or digest != original[scope]["fit_identity"].get(key)):
            raise ValueError("Unregistered predecessor " + tag)
        items[tag] = item
        fit_identity[key] = digest
        if tag == "controls":
            counts[tag] = _control_metadata(item, calendar)
        else:
            counts[tag] = {}
            for n in stages[tag]:
                target = n if tag == "ranking" else li.PLAN["anchors"][names[n]]
                fields = model_fields(routes[n], tag)
                counts[tag][n] = _group_metadata(item, n, calendar, target, fields)
    start = items["controls"][2]["folds"][0]["window"]
    summary = dict(reference=ref, history=upstream, early=early, input=spec["input"],
                   source_dates=[dates[0], dates[-1]], decision_days=len(dates), theme_start=theme_days[0],
                   calendar_hash=storage.digest(calendar), first_oof=start, first_clock=calendar[start],
                   last_clock=calendar[dates[-1]], oof_sessions=len(dates) - dates.index(start),
                   panels={k: v["panel"] for k, v in original.items()},
                   anchors={n: li.PLAN["anchors"][names[n]] for n in [*rules.THEMES, *rules.MONITORS]},
                   folds=counts, fits={n: item[0] for n, item in items.items()}, fit_identity=fit_identity,
                   intraday_observation={k: v["source"]["intraday-" + k] for k, v in original.items()})
    return SimpleNamespace(project=project, b=b, ready=ready, items=items, summary=summary)


def saved(d, g, source, fields):
    loaded = projection.load(d, g, source, fields, weights=False)
    if set(loaded.values) != set(fields) or any(u != "excess_return" for u in loaded.units.values()):
        raise ValueError("Incompatible prediction type")
    return loaded.values


def project_groups(ctx, groups):
    """Used by future, explicitly requested preparation only. Never call fit or select from outcomes."""
    key, roots, manifest = ctx.items["controls"]
    ref = read.reference(key, roots, weights=False)
    if manifest != ref.manifest:
        raise ValueError("Control archive changed")
    for n in (*rules.FUNDED, *rules.WATCH):
        d = continuous.deep.Extended(ctx.project, ctx.b, ctx.ready, n)
        g = d.group(n)
        values = read.aligned(d, g, ref)
        if "extra" in groups[n]["fields"]:
            values.update(saved(d, g, ctx.items["ranking"], ["extra"]))
        values["rs20"] = g.rs
        yield n, d, g, values
    del d, g, ref, values
    d = bank.Bank(ctx.project, ctx.b)
    for n in (*rules.THEMES, *rules.MONITORS):
        g = d.group(n)
        if g.target != ctx.summary["anchors"][n]:
            raise ValueError("Mismatched group anchor")
        values = {"rs20": g.rs}
        for tag in ("features", "leaf34"):
            fields = model_fields(groups[n], tag)
            if fields:
                values.update(saved(d, g, ctx.items[tag], fields))
        yield n, d, g, values
