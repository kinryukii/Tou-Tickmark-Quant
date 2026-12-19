"""Verified point-in-time inputs for the frozen T3 re-ranking study."""

from collections import defaultdict
from contextlib import closing
from itertools import groupby
import json
import math
import sqlite3

from . import data, labels, methods, storage, t3_history, t3_rff
from .layout import safe_child


def _registered_run(layout, run_id):
    registry = layout.path("training", "development", "research_trials.sqlite3")
    sql = """SELECT d.id, d.spec
        FROM designs d JOIN attempts a ON a.design_id = d.id
        WHERE d.stage = 'fit' AND a.status = 'completed'
          AND CASE WHEN json_valid(a.result) THEN json_extract(a.result, '$.run_id') END = ?
        ORDER BY a.ended DESC LIMIT 1"""
    with closing(sqlite3.connect(registry.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute(sql, (run_id,)).fetchone()
    if row is None:
        raise ValueError("No completed T3 fit was registered for the supplied RFF identity")
    trial_id, raw = row
    spec = json.loads(raw)
    if storage.digest({"stage": "fit", "spec": spec}) != trial_id or storage.digest(spec) != run_id:
        raise ValueError("RFF run identity does not match the registered fit")
    return spec


def admit(layout, rff_id, cutoff):
    """Admit declared development provenance before opening any OOF payload."""
    rff_id = t3_rff._identity(rff_id)
    limit = min(data._day(cutoff), data.HARD_STOP)
    spec = _registered_run(layout, rff_id)
    protocol = spec["protocol"]
    if (protocol["target"], protocol["research"], protocol["clock"], protocol["label"]) != (
            "T3", t3_rff.NAME, t3_history.REPLAY, t3_rff.LABEL):
        raise ValueError("The registered run does not implement the required frozen T3 RFF protocol")
    recorded_cutoff = data._day(spec["cutoff"])
    if spec["cutoff"] != recorded_cutoff or recorded_cutoff > limit:
        raise ValueError("The RFF run exceeds the authorized development cutoff")

    baseline_id = t3_rff._identity(protocol["baseline_run"])
    delivery, resolved, _, _, plan, sample = t3_rff._sources(layout, baseline_id, recorded_cutoff)
    if (delivery != spec["delivery_id"] or resolved != recorded_cutoff
            or plan["dataset"] != protocol["baseline_dataset"]
            or methods._utc(sample["cutoff"]) != methods._utc(resolved, cutoff=True)):
        raise ValueError("RFF, baseline, approved delivery or cutoff identities disagree")
    if plan["fold_count"] < 1 or sample["rows"] < 1:
        raise ValueError("No frozen development fold or sample was registered")
    return dict(rff_id=rff_id, baseline_id=baseline_id, cutoff=resolved, delivery_id=delivery,
                fold_count=plan["fold_count"], rows=sample["rows"], baseline_dataset=plan["dataset"])


def _check_scores(*scores):
    if any(score is not None and not math.isfinite(score) for score in scores):
        raise ValueError("A frozen score is not finite")


def _realized(prices, asset, industry, first, last, maturity, relative):
    if relative is None:
        if maturity is not None:
            raise ValueError("Frozen label maturity without its outcome")
        return None
    stock_in, stock_out = (data._initial(prices, asset, session) for session in (first, last))
    peer_in, peer_out = (data._initial(prices, industry, session) for session in (first, last))
    endpoints = (stock_in, stock_out, peer_in, peer_out)
    if (stock_in["tri_segment"] != stock_out["tri_segment"]
            or peer_in["tri_segment"] != peer_out["tri_segment"]
            or max(bar["published_at"] for bar in endpoints) != maturity):
        raise ValueError("Frozen label availability or total-return segment differs from the delivery")
    outcome = labels.t3_return(stock_in["tri_open"], stock_out["tri_close"],
                               peer_in["tri_open"], peer_out["tri_close"])
    if outcome["y"] != relative:
        raise ValueError("Reconstructed relative outcome differs from the frozen label")
    return outcome["own_return"]


def _days_for_fold(original, fourier, fold, prices, members, cutoff):
    predictions = original["predictions"]
    fields = ("sample_id", "asset", "decision_at", "available_at", "end_at", "benchmark",
              "label_available_at", "label_missing_reason", "target", "unit", "feature_version", "label_version")
    aligned = zip(predictions["equal"], predictions["learned"], fourier, strict=True)
    for decision, rows in groupby(aligned, key=lambda parts: parts[0]["decision_at"]):
        day = decision[:10]
        i = prices.index.get(day)
        if i is None or i + 5 >= len(prices.days) or prices.sessions[day][2] != decision:
            raise ValueError("Frozen T3 decision is outside the authorized session calendar")
        first, last = prices.days[i + 1], prices.days[i + 5]
        entry, end = prices.sessions[first][0], prices.sessions[last][1]
        if not decision < entry < end < cutoff:
            raise ValueError("Frozen T3 five-session outcome exceeds the development window")

        industry_rows = defaultdict(list)
        seen = set()
        for equal, learned, rff in rows:
            if (any(equal[field] != rff[field] or equal[field] != learned[field] for field in fields)
                    or equal["fold"] != fold or learned["fold"] != fold or equal["y"] != learned["y"]
                    or (equal["available_at"], equal["end_at"]) != (entry, end)):
                raise ValueError("Frozen RFF and incumbent OOF rows are incompatible")
            asset, industry = equal["asset"], equal["benchmark"]
            if asset in seen:
                raise ValueError("Duplicate frozen security on a T3 decision date")
            seen.add(asset)
            membership = data._membership(members.get(asset, ()), day, decision)
            if (membership is None or membership["benchmark"] != industry or not membership["trade_eligible"]
                    or equal["sample_id"] != f"T3|{asset}|{decision}|{industry}"):
                raise ValueError("Frozen score does not match point-in-time candidate membership")
            rank = membership["rank"]
            if not isinstance(rank, int) or rank < 1:
                raise ValueError("Frozen candidate is missing a valid point-in-time rank")

            e, h, r = equal["prediction"], learned["prediction"], rff["scores"]["rff_ridge"]
            _check_scores(e, h, r)
            maturity, relative = equal["label_available_at"], equal["y"]
            if maturity is not None and not end <= maturity < cutoff:
                raise ValueError("Frozen T3 label is immature at the authorized cutoff")
            own = _realized(prices, asset, industry, first, last, maturity, relative)
            industry_rows[industry].append((asset, rank, e, h, r, own, relative, maturity))

        yield decision, end, fold, tuple((industry, tuple(sorted(candidates)))
                                          for industry, candidates in sorted(industry_rows.items()))


def iter_days(layout, binding):
    """Stream complete decisions without fitting or retaining past OOF folds."""
    cutoff = binding["cutoff"]
    baseline = layout.path("training", "development", "t3", "historical", "models", "runs",
                           binding["baseline_id"])
    baseline_results = layout.path("results", "development", "t3", "historical", "models")
    t3_scope = ("development", "t3", "rff-ridge", binding["rff_id"])
    training = layout.path("training", *t3_scope)
    results = layout.path("results", *t3_scope)
    manifest, resolved, _, members, prices = t3_history.load(layout.data, cutoff, include_unclassified=True)
    if (manifest["version"], resolved) != (binding["delivery_id"], cutoff):
        raise ValueError("Frozen T3 historical delivery changed after admission")
    upper = methods._utc(cutoff, cutoff=True).isoformat()

    previous = None
    seen = 0
    baseline_folds = methods.iter_evaluation_folds(baseline, result_store=baseline_results)
    for fold, original in zip(range(binding["fold_count"]), baseline_folds, strict=True):
        start = original["weight"]["start"]
        count = len(original["predictions"]["equal"])
        if not start < upper or not count:
            raise ValueError("Frozen fold falls outside the admitted development window")
        name = f"fold-{fold:05d}"
        expected = dict(run_id=binding["rff_id"], fold=fold, validation_start=start, prediction_rows=count)
        fourier, receipt = t3_rff._reused_fold(safe_child(training, name), safe_child(results, name), expected)
        mature_through = receipt["labels_mature_through"]
        if mature_through is not None and not mature_through < start:
            raise ValueError("Frozen RFF fit used a label unavailable at its prediction fold")
        seen += count
        for decision in _days_for_fold(original, fourier, fold, prices, members, upper):
            if previous is not None and decision[0] <= previous:
                raise ValueError("Frozen folds overlap or split a T3 decision date")
            previous = decision[0]
            yield decision
    if seen != binding["rows"]:
        raise ValueError("Frozen re-ranking inputs did not cover the admitted OOF rows")

