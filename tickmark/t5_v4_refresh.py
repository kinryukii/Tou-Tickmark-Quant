"""T5 development: the live portion of T3's original five-session sector OOF scores."""
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timezone
import json
from math import isfinite

import pyarrow.parquet as pq

from . import (pipeline, storage, t3_backtest as backtest, t3_backtest_delivery as delivery,
               t3_backtest_rules as rules, t3_continuous_fit as continuous,
               t3_long_inputs as li, t3_sector_train as controls)
from .layout import safe_child

STOP = "2026-01-01"
VERSION = "t5-v4-active-t3-controls-v1"
CLOCKS = ("decision_at", "feature_at", "available_at", "end_at")


def _source(project, t3_plan):
    plan = storage.read(safe_child(backtest.plan_root(project, t3_plan), "plan.json"))
    policy, spec = plan["policy"], plan["inputs"]
    if (storage.digest(plan) != t3_plan or plan["schema"] != backtest.SCHEMA
            or storage.digest(policy) != storage.digest(rules.policy())
            or policy["scope"] != "development" or policy["formal_test"] is not False
            or policy["live"] is not False or policy["cutoff_exclusive"] != STOP
            or STOP != li.END or pipeline.CUTOFF != STOP or not spec["first_clock"] <= spec["last_clock"] < STOP):
        raise ValueError("T5 refresh needs the locked development T3 policy")
    receipt = delivery.verify(project, t3_plan)
    if ((receipt["first"], receipt["last"], receipt["days"]) !=
            (spec["first_clock"], spec["last_clock"], spec["oof_sessions"])):
        raise ValueError("Inconsistent T3 release")
    fit = li.digest_key(spec["fits"]["controls"])
    roots = {r: li.path(project, r, continuous.market.NAME, continuous.deep.CONTROL, fit)
             for r in ("training", "results")}
    manifest = controls.verified_manifest(roots, fit)
    if (storage.digest(manifest) != spec["fit_identity"][fit]
            or manifest["folds"][-1]["window"] != "terminal"
            or any(x["window"] >= STOP for x in manifest["folds"][:-1])):
        raise ValueError("T3 control archive does not match the parent")
    methods = {s: policy["groups"][s]["accounts"]["candidate"] for s in rules.FUNDED}
    # Read the registered linear weights, or the registered single specialist directly.
    weights = {s: policy["models"].get(method, {method: 1.0}) for s, method in methods.items()}
    binding = dict(version=VERSION, cutoff=STOP, plan=t3_plan, release=receipt["sha256"],
                   fit=fit, manifest=spec["fit_identity"][fit], methods=methods, weights=weights,
                   unit=policy["target_unit"], module=storage.file_hash(__file__),
                   valid="available_at <= review < end_at, latest same security and primary sector",
                   eligible="same T3 candidate universe, independently of rank winner or score sign")
    return binding, policy, roots, manifest, receipt


def binding(project, t3_plan):
    """Protocol metadata only. Do not refit or rebuild the T3 ranking panel."""
    return _source(project, t3_plan)[0]


def _calendar(project, t3_plan, receipt, methods, assets):
    # The handoff stores full primary universes but only the highest names' scores.
    # Use it for point-in-time eligibility and a cross-check, never as a zero-filled forecast.
    calendar = {}
    with safe_child(delivery.folder(project, t3_plan), "decisions.jsonl").open("rb") as src:
        for line in src:
            item = json.loads(line)
            at = item["as_of"]
            if not receipt["first"] <= at <= receipt["last"] < STOP or at in calendar:
                raise ValueError("Invalid primary decision clock")
            day = {}
            for sector, method in methods.items():
                group = item["groups"][sector]
                top = dict(group["arms"][method]["top"])
                for asset in assets.intersection(group["universe"]):
                    if asset in day:
                        raise ValueError("Ambiguous sector at T3 origin")
                    day[asset] = (sector, top.get(asset))
            calendar[at] = day
    if len(calendar) != receipt["days"] or list(calendar) != sorted(calendar):
        raise ValueError("Incomplete T3 decision chronology")
    return calendar


def _bounds(pf):
    for i in range(pf.num_row_groups):
        group = pf.metadata.row_group(i)
        if not group.num_rows:
            continue
        for name in CLOCKS:
            stat = group.column(pf.schema.names.index(name)).statistics
            if name == "feature_at" and stat and stat.null_count == group.num_rows:
                continue
            if (not stat or not stat.has_min_max or stat.max >= STOP
                    or (name != "feature_at" and stat.null_count != 0)):
                raise ValueError("Unproven T3 development bounds")


def _fold(roots, manifest, fold, origin, columns):
    fit, tag = manifest["fit"], fold["window"]
    train = safe_child(roots["training"], tag, "receipt.json")
    if tag != origin[:10] or storage.file_hash(train) != fold["fit_receipt"]:
        raise ValueError("Wrong T3 fit fold")
    doc = storage.read(train)
    if (doc["fit"] != fit or doc["origin"] != origin or doc["terminal"]
            or any(m["last_maturity"] >= origin for m in doc["models"].values())):
        raise ValueError("T3 forecast trained on late labels")
    out = safe_child(roots["results"], tag)
    if storage.file_hash(safe_child(out, "receipt.json")) != fold["oof_receipt"]:
        raise ValueError("Wrong T3 score receipt")
    path = safe_child(out, "oof.parquet")
    pf = pq.ParquetFile(path)
    _bounds(pf)
    rc = controls.checked(out, "oof.parquet", fit, origin)
    meta = pf.schema_arrow.metadata
    if (rc["fit_receipt"] != fold["fit_receipt"] or rc["rows"] != fold["rows"]
            or pf.metadata.num_rows != rc["rows"] or meta[b"fit"] != fit.encode()
            or meta[b"origin"] != origin.encode() or meta[b"unit"] != b"decimal_excess_return"
            or meta[b"data"] != manifest["version"].encode()):
        raise ValueError("Inconsistent T3 score partition")
    for batch in pf.iter_batches(columns=columns, use_threads=False, batch_size=2048):
        yield from batch.to_pylist()


def _signal(row, method, weights, fit, origin, check):
    at, feature, start, end = (row[k] for k in CLOCKS)
    if not (origin <= at < start < end < STOP) or not row["sample_id"]:
        raise ValueError("Invalid active T3 score interval")
    missing = False
    for arm in weights:
        value, reason = row[arm], row[arm + "_reason"]
        if (value is None) == (reason is None) or (value is not None and not isfinite(value)):
            raise ValueError("Invalid T3 prediction or missing indicator")
        missing |= value is None
    if missing:
        if check is not None:
            raise ValueError("Published T3 nomination missing from OOF")
        return None
    value = sum(row[arm] * weight for arm, weight in weights.items())
    if not feature or feature > at or not isfinite(value) or (check is not None and value != check):
        raise ValueError("Late T3 feature or score mismatch")
    return dict(asset=row["asset"], sector=row["benchmark"], sample_id=row["sample_id"],
                decision_at=at, feature_at=feature, available_at=start, end_at=end,
                prediction=value, fit=fit, origin=origin, method=method)


def _rows(project, source, policy, roots, manifest, receipt, assets):
    calendar = _calendar(project, source["plan"], receipt, source["methods"], assets)
    times = list(calendar)
    width = policy["fits"]["fold_sessions"]
    arms = sorted({k for values in source["weights"].values() for k in values})
    columns = ["sample_id", "asset", "benchmark", "rank", *CLOCKS, *arms, *(k+"_reason" for k in arms)]
    folds = manifest["folds"][:-1]
    for fold, j in zip(folds, range(0, len(times), width), strict=True):
        clocks = set(times[j:j+width])
        origin = times[j]
        for row in _fold(roots, manifest, fold, origin, columns):
            at, asset, sector = row["decision_at"], row["asset"], row["benchmark"]
            if at not in clocks or not 1 <= row["rank"] <= policy["population"]["score_rank"]:
                raise ValueError("Invalid controls validation window")
            if asset not in calendar[at] or sector not in source["methods"]:
                continue
            expected, check = calendar[at].pop(asset)
            if expected != sector:
                raise ValueError("Inconsistent T3 sector")
            result = _signal(row, source["methods"][sector], source["weights"][sector],
                             source["fit"], origin, check)
            if result is not None:
                yield result
        if any(calendar[t] for t in clocks):
            raise ValueError("Missing T3 OOF identities")


class Panel:
    def __init__(self, rows):
        self.index = defaultdict(list)
        for row in rows:
            self.index[(row["asset"], row["sector"])].append(row)
        self.starts = {}
        for key, group in self.index.items():
            group.sort(key=lambda x: x["available_at"])
            starts = [x["available_at"] for x in group]
            if len(set(starts)) != len(starts):
                raise ValueError("Duplicate T3 renewal")
            self.starts[key] = starts

    def lookup(self, at, asset, sector):
        if not isinstance(at, datetime) or at.utcoffset() is None:
            raise ValueError("T5 expects an aware review clock")
        stamp = at.astimezone(timezone.utc).isoformat()
        if stamp >= STOP:
            raise ValueError("Outside T5 development")
        key = (asset, sector)
        j = bisect_right(self.starts.get(key, ()), stamp)-1
        if j < 0:
            return None
        row = self.index[key][j]
        return dict(row) if row["decision_at"] < stamp < row["end_at"] else None


def load(project, t3_plan, assets, expected=None):
    source = _source(project, t3_plan)
    if expected is not None and expected != source[0]:
        raise ValueError("T3 renewal protocol changed")
    return Panel(_rows(project, *source, set(assets)))
