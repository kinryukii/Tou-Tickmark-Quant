"""Development test of the T3 nomination and relative-strength review rule."""
from collections import Counter, defaultdict
from itertools import groupby
from statistics import mean

from . import data, methods, storage, study, t3_challenger, t3_expanded_input
from . import t3_rank_evaluation as evaluate
from .t3_rank_study import FROZEN_RUN, _old_reference, _report, _strength

DESIGN = "historical-t3-nomination-review-v1"
TRADE_RANK = 150
METHODS = ("A", "double", "triple", "reviewed")
FINAL_ID = "2b68fae99b62c916847df3728100ca0e2eb286a796fbdde78ba7588eebf3efde"


def _final_receipt(layout, cutoff):
    folder = layout.path("training", "development", "t3", "challenger", "models", "final", FINAL_ID)
    receipt = storage.read(folder / "receipt.json")
    expected = {*methods.DEFAULT_PAIR, methods.T3_CHALLENGER}
    if (receipt["design"]["source_oof_run"] != FROZEN_RUN or set(receipt["model_sha256"]) != expected
            or receipt["last_label_available"][:10] >= cutoff
            or storage.digest(receipt["design"]) != FINAL_ID):
        raise ValueError("Frozen three-model final receipt does not match the designated OOF run")
    for name, digest in receipt["model_sha256"].items():
        if storage.file_hash(folder / (name + ".joblib")) != digest:
            raise ValueError("Frozen final estimator checksum failed")
    return receipt["model_sha256"]


def status(layout, cutoff):
    _old_reference(layout, cutoff)
    return {"target": "T3", "design": DESIGN, "cutoff": cutoff,
            "frozen_oof": FROZEN_RUN, "frozen_final": FINAL_ID, "trade_rank_inclusive": TRADE_RANK,
            "daily_inventory": t3_expanded_input.inventory(layout.data, cutoff),
            "account": data.preflight(layout.data, cutoff=cutoff)}


def _load_scores(run, result_store):
    readers = [methods.iter_method_folds(run, name, result_store=result_store)
               for name in (*methods.DEFAULT_PAIR, methods.T3_CHALLENGER)]
    result = {}
    for folds in zip(*readers, strict=True):
        if len({fold["receipt"]["validation_start"] for fold in folds}) != 1:
            raise ValueError("Frozen T3 fold clocks differ")
        for a, b, c in zip(*(fold["predictions"] for fold in folds), strict=True):
            if not a["sample_id"] == b["sample_id"] == c["sample_id"]:
                raise ValueError("Unpaired frozen T3 predictions")
            p = (a["prediction"], b["prediction"], c["prediction"])
            if None not in p:
                result[a["sample_id"]] = (mean(p[:2]), mean(p), a["y"], a["simple_baseline"])
    return result


def _load_rows(loaded, predictions):
    rows, coverage = [], Counter()
    prices = loaded[-1]
    for raw in data._iter_loaded(loaded, 32, member_items=t3_challenger._member_items(loaded)):
        if not raw["trade_eligible"] or not 1 <= raw["rank"] <= TRADE_RANK:
            continue
        coverage["trade_roster_stock_days"] += 1
        if not raw["benchmark"]:
            coverage["missing_industry_stock_days"] += 1
            continue
        key = raw["sample_id"]
        baseline = _strength(raw, prices)
        known = predictions.get(key)
        if known is not None and (raw["y"], baseline) != known[2:]:
            raise ValueError("Frozen outcomes or strength do not match current sample identity")
        coverage["strength_score_stock_days"] += int(baseline is not None)
        coverage["common_model_strength_stock_days"] += int(baseline is not None and known is not None)
        rows.append({"day": raw["decision_at"][:10], "asset": raw["asset"], "industry": raw["benchmark"],
                     "y": raw["y"], "own_return": raw["own_return"], "industry_return": raw["benchmark_return"],
                     "A": baseline, "double": known[0] if known else None, "triple": known[1] if known else None})
    rows.sort(key=lambda r: (r["day"], r["industry"], r["asset"]))
    return rows, dict(coverage)


def _policy(group):
    """At least three ex-ante choices; decline ambiguous bottom ties."""
    ranking = evaluate.ordering(group, "triple")
    weak = evaluate.ordering(group, "A")
    unique_bottom = len(weak) > 1 and weak[-2]["A"] > weak[-1]["A"]
    trigger = len(group) >= 3 and unique_bottom and ranking[0]["asset"] == weak[-1]["asset"]
    reviewed = [ranking[1], ranking[0], *ranking[2:]] if trigger else ranking
    for idx, row in enumerate(reviewed):
        row["reviewed"] = len(reviewed) - idx
    return ranking, reviewed, len(group) >= 3 and not unique_bottom


def _changes_for(rows):
    coverage, changes = Counter(), defaultdict(list)
    for (day, industry), bucket in groupby(rows, key=lambda r: (r["day"], r["industry"])):
        group = [r for r in bucket if None not in (r["A"], r["double"], r["triple"])]
        coverage["sector_dates"] += 1
        if not group:
            coverage["no_common_prediction"] += 1
            continue
        if len(group) <= 2:
            coverage[f"{len(group)}_common_choices"] += 1
        else:
            coverage["at_least_three_common_choices"] += 1
        triple, guarded, ties = _policy(group)
        coverage["review_skipped_ambiguous_weakest"] += int(ties)
        dual = evaluate.ordering(group, "double")
        for comparison, before, after in (("mlp_added", dual[0], triple[0]),
                                          ("weakest_review", triple[0], guarded[0])):
            if before["asset"] == after["asset"]:
                continue
            changes[comparison].append({
                "comparison": comparison, "day": day, "industry": industry, "candidates": len(group),
                "original_asset": before["asset"], "replacement_asset": after["asset"],
                "original_own_return": before["own_return"], "replacement_own_return": after["own_return"],
                "original_relative_return": before["y"], "replacement_relative_return": after["y"],
            })
    return changes, dict(coverage)


def _change_metrics(log, dates, alternatives):
    metrics = {}
    paths = []
    for name in alternatives:
        entries = log.get(name, ())
        days = defaultdict(list)
        values, original, replacement = [], [], []
        for e in entries:
            if None in (e["original_relative_return"], e["replacement_relative_return"],
                        e["original_own_return"], e["replacement_own_return"]):
                continue
            before = e["original_own_return"]
            after = e["replacement_own_return"]
            diff = (after - before) * 10000
            check = (e["replacement_relative_return"] - e["original_relative_return"]) * 10000
            if abs(diff - check) > 1e-7:
                raise ValueError("Within-industry own-return and excess-return differences disagree")
            values.append(diff)
            original.append(before * 10000)
            replacement.append(after * 10000)
            days[e["day"]].append(diff)
        paths.append({day: mean(scores) for day, scores in days.items()})
        metrics[name] = {
            "triggered": len(entries), "paired": len(values), "paired_dates": len(days),
            "mean_increment_bps_by_action": mean(values) if values else None,
            "mean_increment_bps_by_date": mean(paths[-1].values()) if days else None,
            "original_own_mean_bps": mean(original) if values else None,
            "replacement_own_mean_bps": mean(replacement) if values else None,
            "better": sum(x > 0 for x in values), "worse": sum(x < 0 for x in values),
        }
    observed = [[path.get(day, float("nan")) for path in paths] for day in dates]
    return {"actions": metrics, "paired_date_block_intervals_bps": evaluate._bands(observed, alternatives)}


def run(layout, config, meter):
    from . import t3_nomination_holdings

    cutoff = config["development_end_exclusive"]
    admitted = status(layout, cutoff)
    spec = {
        "input": admitted,
        "protocol": {
            "target": "T3", "design": DESIGN, "trade_pool": "absolute_pit_13f_rank_le_150_no_refill",
            "same_candidate_panel_for_four_way": True, "order_ties": "permanent_security_identifier",
            "guard": "unique_relative_strength_bottom_and_minimum_three_ex_ante_choices",
            "incumbent": "independent_paths_raw_triple_rank_five_session_reviews",
            "weights": {"double": [0.5, 0.5], "triple": [1 / 3] * 3},
            "bootstrap": {"block_sessions": [5, 20, 40], "replications": 999, "family_coverage": 0.95},
            "source_code": {name: storage.file_hash(module.__file__) for name, module in
                            (("evaluation", evaluate), ("holdings", t3_nomination_holdings), ("data", data),
                             ("methods", methods), ("expanded", t3_expanded_input))},
            "runner": storage.file_hash(__file__),
        },
    }
    scope = layout.scope("training", "development")
    with study.track(scope, "fit", spec) as trial:
        verified = _final_receipt(layout, cutoff)
        loaded, daily = t3_expanded_input.load(layout.data, cutoff, expected_inventory=admitted["daily_inventory"],
                                              include_unclassified=True)
        predictions = _load_scores(*_old_reference(layout, cutoff))
        manifest, _, sessions, _, _ = loaded
        dates = [day for day in sorted(sessions) if manifest["first_decision"] <= day <= manifest["last_decision"]]
        rows, stock_days = _load_rows(loaded, predictions)
        del loaded, predictions
        changes, cohorts = _changes_for(rows)
        if not stock_days.get("common_model_strength_stock_days"):
            raise ValueError("No in-roster common folded predictions")
        variants = ("mlp_added", "weakest_review")
        comparison = evaluate.score(rows, METHODS, dates)
        strength = evaluate.score(rows, ("A",), dates)
        holdings = t3_nomination_holdings.compare(rows, dates)
        identity = storage.digest([trial.key, daily["delivery_id"]])
        results = layout.path("results", "development", "t3", "nomination", identity)
        def publish(f):
            storage.write_lines(f / "changes.jsonl", (entry for n in variants for entry in changes.get(n, ())))
        results.parent.mkdir(parents=True, exist_ok=True)
        storage.publish(results, publish)
        trace = results / "changes.jsonl"
        expected_trace = list(row for name in variants for row in changes.get(name, ()))
        if list(storage.read_lines(trace)) != expected_trace:
            raise ValueError("Existing nomination actions differ from the registered replay")
        analysis = layout.path("analysis", "development", "t3", "nomination", identity, "report.json")
        report = {
            "status": "complete", "classification": "exploratory_development_exposed",
            "design": DESIGN, "cutoff": cutoff, "study": trial.key, "source": daily["delivery_id"],
            "frozen_oof": FROZEN_RUN, "frozen_final": FINAL_ID, "frozen_model_checksums": verified,
            "new_fit_count": 0, "candidate_coverage": stock_days, "nomination_cohorts": cohorts,
            "strength_on_full_available_support": strength, "four_way_common_support": comparison,
            "changed_nominations": _change_metrics(changes, dates, variants), "holding_paths": holdings,
            "account": admitted["account"], "trace": str(trace), "trace_sha256": storage.file_hash(trace),
        }
        _report(analysis, report)
        trial.result = {"report": str(analysis), "new_fit_count": 0, "resources": meter.snapshot()}
    return {"status": "complete", "report": str(analysis), "trace": str(trace),
            "new_fit_count": 0, "candidate_coverage": stock_days,
            "nomination_cohorts": cohorts, "resources": meter.snapshot()}
