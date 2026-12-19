"""Expanded historical T3 comparison registered before consuming development observations."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import islice
from math import ceil
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
import json

from . import data, methods, storage, study, t3_final, t3_history, t3_industry_features
from .evaluation import rank_ic

LABEL = "T3-contiguous-gross-open-to-fifth-close-v1"
VARIANTS = ("original", "original_plus_mlp", "industry", "industry_plus_mlp")
OLD_LAST = "2025-12-19"
OLD_FIRST = "2021-05-13"
OLD_ROWS = 25199
MIN_EXTRA_DATES = 100
MIN_EXTRA_ROW_SHARE = 0.20
ENGINE = "expanded-historical-t3-factorial-v1"


def _progress(message, **fields):
    import sys
    print(json.dumps({"stage": message, **fields}, ensure_ascii=False), file=sys.stderr, flush=True)


def status(layout, cutoff):
    from . import t3_expanded_input

    return {
        "target": "T3", "design": ENGINE, "cutoff": cutoff,
        "historical_inventory": t3_expanded_input.inventory(layout.data, cutoff),
        "legacy_daily_delivery": t3_history.identity(layout.data, cutoff),
        "account_delivery": data.preflight(layout.data, cutoff=cutoff),
        "variants": VARIANTS,
    }


def _member_items(loaded):
    """Only inspect memberships whose effective or published intervals can intersect a date."""
    _, _, sessions, members, _ = loaded
    days = sorted(sessions)
    inc, dec = defaultdict(list), defaultdict(list)
    ordered = sorted(members.items())
    for asset, records in ordered:
        ids = [r.get("membership_id") or r["valid_from"] for r in records]
        if len(ids) != len(set(ids)):
            # Let the shared evaluator resolve revisions, including shortened intervals.
            return lambda day: ordered
        for row in records:
            first = bisect_left(days, row["valid_from"])
            last = bisect_right(days, row["valid_to"])
            if first < last:
                inc[first].append(asset)
                dec[last].append(asset)

    active = Counter()
    offset = 0

    def select(day):
        nonlocal offset
        index = bisect_left(days, day)
        if offset > index + 1:
            raise ValueError("Historical membership dates must be consumed in order")
        while offset <= index:
            active.update(inc.get(offset, ()))
            for asset in dec.get(offset, ()):
                active[asset] -= 1
                if not active[asset]:
                    del active[asset]
            offset += 1
        return ((asset, members[asset]) for asset in sorted(active))

    return select


def _check_index(loaded):
    """Measure the old and indexed roster traversal on the same declared history panel."""
    manifest, _, sessions, members, _ = loaded
    days = [day for day in sorted(sessions) if manifest["first_decision"] <= day <= manifest["last_decision"]]
    days = list(islice(days[::max(1, len(days) // 30)], 30))
    evidence = {}
    hashes = []
    for label in ("scan_all", "interval_index"):
        t0 = perf_counter()
        if label == "interval_index":
            select = _member_items(loaded)
        else:
            ordered = sorted(members.items())
            select = lambda day: ordered
        examined = 0
        selected = []
        for day in days:
            clock = sessions[day][2]
            for asset, records in select(day):
                examined += len(records)
                row = data._membership(records, day, clock)
                if row is not None:
                    selected.append((day, asset, row["membership_id"]))
        hashes.append(storage.digest(selected))
        evidence[label] = {"seconds": round(perf_counter() - t0, 6),
                           "membership_versions_examined": examined}
    if hashes[0] != hashes[1]:
        raise ValueError("Interval indexing changes the candidate cross-section")
    return {"dates": len(days), "identical_candidate_ids": True, **evidence}


def _make_rows(loaded, spool):
    manifest, _, _, _, prices = loaded
    candidates = data._iter_loaded(loaded, 32, member_items=_member_items(loaded))
    by_year = defaultdict(Counter)
    exclusions = Counter()
    mature_days = set()
    scheduled_days = set()
    with spool.open("w", encoding="utf-8", newline="\n") as stream:
        for row, context in t3_industry_features.iter_context(candidates, prices):
            when = row["decision_at"][:10]
            counts = by_year[when[:4]]
            counts["candidate"] += 1
            if not row["benchmark"]:
                exclusions["missing_admissible_industry"] += 1
                continue
            scheduled_days.add(when)
            features = row["features"]
            ready = not row["missing_reason"]
            counts["stock_features"] += int(ready)
            counts["observed_label"] += int(row["y"] is not None)
            counts["industry_features"] += int(context["features"] is not None)
            if row["missing_reason"]:
                exclusions["stock_feature: " + row["missing_reason"].partition(":")[0]] += 1
            if row["label_missing_reason"]:
                exclusions["label: " + row["label_missing_reason"].partition(":")[0]] += 1
            if context["missing_reason"]:
                exclusions["industry: " + context["missing_reason"]] += 1
            if ready and row["y"] is not None:
                counts["mature_for_fit"] += 1
                mature_days.add(when)
            fields = ("sample_id", "asset", "decision_at", "available_at", "end_at", "benchmark",
                      "target", "unit", "label_available_at", "label_missing_reason",
                      "features_available_at", "missing_reason", "baseline", "y")
            record = {key: row[key] for key in fields}
            record["features"] = features if ready else None
            record["label_version"] = LABEL
            record["context"] = context["features"]
            record["context_available"] = context["features_available_at"]
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    if not mature_days:
        raise ValueError("No jointly usable historical stocks, sector returns, and mature outcomes")
    total = sum(c["mature_for_fit"] for c in by_year.values())
    added_dates = sum(d < OLD_FIRST or d > OLD_LAST for d in mature_days)
    return {
        "calendar": [manifest["first_decision"], manifest["last_decision"]],
        "by_year": {year: dict(counts) for year, counts in sorted(by_year.items())},
        "missing": dict(exclusions), "mature_for_fit": total,
        "scheduled_decision_dates": len(scheduled_days),
        "mature_decision_dates": len(mature_days), "eligible_dates": [min(mature_days), max(mature_days)],
        "old_daily_mature_rows": OLD_ROWS, "old_daily_mature_dates": [OLD_FIRST, OLD_LAST],
        "dates_outside_old_window": added_dates,
        "materially_changed": added_dates >= MIN_EXTRA_DATES or abs(total - OLD_ROWS) >= (OLD_ROWS * MIN_EXTRA_ROW_SHARE),
    }


def _rows(spool, industry):
    with spool.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            context = row.pop("context")
            at = row.pop("context_available")
            row["feature_version"] = ENGINE
            if industry:
                row["feature_version"] += "/" + t3_industry_features.FEATURE_VERSION
                if row["features"] is not None:
                    # Known absence is encoded independently of the numeric industry values.
                    present = context is not None and at is not None
                    if present and at > row["decision_at"]:
                        raise ValueError("Industry context includes information released after decision")
                    tail = context if present else [0.0] * len(t3_industry_features.FEATURES)
                    row["features"] = [*row["features"], *tail, float(present)]
                    if present:
                        row["features_available_at"] = max(row["features_available_at"], at)
            yield row


def _prediction_groups(runs, result_store):
    names = (*methods.DEFAULT_PAIR, methods.T3_CHALLENGER)
    readers = [methods.iter_method_folds(run, name, result_store=result_store)
               for run in runs for name in names]
    current = None
    sector_rows = defaultdict(list)
    fields = ("sample_id", "decision_at", "available_at", "end_at", "asset", "benchmark", "y")
    for matching_folds in zip(*readers, strict=True):
        if len({fold["receipt"]["validation_start"] for fold in matching_folds}) != 1:
            raise ValueError("The comparison has misaligned validation folds")
        for sides in zip(*(fold["predictions"] for fold in matching_folds), strict=True):
            row = sides[0]
            for side in sides[1:]:
                if any(side[k] != row[k] for k in fields):
                    raise ValueError("Method results disagree on sample or return identity")
            day = row["decision_at"][:10]
            if current is not None and day != current:
                yield current, sector_rows
                sector_rows = defaultdict(list)
            current = day
            values = [side["prediction"] for side in sides]
            if row.get("simple_baseline") is None or any(v is None for v in values):
                continue
            a, b, mlp, ai, bi, mi = values
            scores = (mean((a, b)), mean((a, b, mlp)), mean((ai, bi)), mean((ai, bi, mi)),
                      mlp, row["simple_baseline"])
            sector_rows[row["benchmark"]].append((row["asset"], scores, row["y"]))
    if current is not None:
        yield current, sector_rows


def _heads(rows, index, *, bottom=False):
    target = (min if bottom else max)(score[index] for _, score, _ in rows)
    selected = tuple((a, y) for a, score, y in rows if score[index] == target)
    return tuple(a for a, _ in selected), (mean(y for _, y in selected)
                                            if all(y is not None for _, y in selected) else None)


def _summarize(buckets, names):
    return {name: {"days": len(rows), "industry_dates": sum(len(day) for day in rows),
                   "date_equal_mean": mean(mean(day) for day in rows) if rows else None}
            for name, rows in zip(names, buckets, strict=True)}


def _update_buffer(group, incumbent):
    ordered = sorted(group, key=lambda row: (-row[1][0], row[0]))
    top = ordered[0]
    buffered = next((row for row in ordered[:2] if row[0] == incumbent), top)
    return top, buffered


def _evaluate(runs, result_store):
    names = (*VARIANTS, "mlp_only", "relative_strength_20")
    daily_ics, daily_buys, daily_avoids = ([[] for name in names] for _ in range(3))
    changes = {name: Counter() for name in names[1:]}
    usable = Counter()
    buffer = Counter()
    incumbent = {}
    buffer_deltas = []
    for date_index, (_, sectors) in enumerate(_prediction_groups(runs, result_store)):
        # Five-session marks are diagnostics. Keep the displayed incumbent separate from the account ledger.
        if date_index % 5 == 0:
            current = {}
            for sector, group in sectors.items():
                top_pick, buffered_pick = _update_buffer(group, incumbent.get(sector))
                current[sector] = buffered_pick[0]
                present = sector in incumbent
                buffer["reviews_with_incumbent"] += int(present)
                buffer["original_changes"] += int(present and top_pick[0] != incumbent[sector])
                buffer["buffered_changes"] += int(present and buffered_pick[0] != incumbent[sector])
                if present and top_pick[2] is not None and buffered_pick[2] is not None:
                    buffer_deltas.append(buffered_pick[2] - top_pick[2])
            incumbent = current
        day_ic, day_buy, day_avoid = ([[] for name in names] for _ in range(3))
        for group in sectors.values():
            scored = [(s, y) for _, s, y in group if y is not None]
            usable["common_scored_stock_days"] += len(scored)
            ics = [rank_ic([(s[i], y) for s, y in scored]) for i, _ in enumerate(names)]
            if all(ic is not None for ic in ics):
                for values, ic in zip(day_ic, ics, strict=True):
                    values.append(ic)
            if len(group) < 2:
                continue
            usable["eligible_industry_dates"] += 1
            top = [_heads(group, i) for i, _ in enumerate(names)]
            bottom = [_heads(group, i, bottom=True) for i, _ in enumerate(names)]
            if all(y is not None for _, y in top):
                for values, (_, y) in zip(day_buy, top, strict=True):
                    values.append(y)
            if all(y is not None for _, y in bottom):
                for values, (_, y) in zip(day_avoid, bottom, strict=True):
                    values.append(y)
            for name, (chosen, outcome) in zip(names[1:], top[1:], strict=True):
                base_asset, base_outcome = top[0]
                stats = changes[name]
                stats["changed_selection"] += int(chosen != base_asset)
                if chosen != base_asset and None not in (outcome, base_outcome):
                    stats["scored_changed_selection"] += 1
                    stats["sum_delta_bps"] += (outcome - base_outcome) * 10000
        for dest, src in ((daily_ics, day_ic), (daily_buys, day_buy), (daily_avoids, day_avoid)):
            for rows, day in zip(dest, src, strict=True):
                if day:
                    rows.append(day)
    replacement = {}
    for name, values in changes.items():
        n = values["scored_changed_selection"]
        replacement[name] = {**values, "mean_delta_bps": values["sum_delta_bps"] / n if n else None}
    return {
        "denominators": dict(usable), "within_sector_rank_ic": _summarize(daily_ics, names),
        "top_stock_relative_return": _summarize(daily_buys, names),
        "lowest_stock_relative_return": _summarize(daily_avoids, names),
        "different_top_stock_vs_original": replacement,
        "top_two_incumbent_buffer_diagnostic": {
            **dict(buffer), "paired_marks": len(buffer_deltas),
            "buffer_minus_original_mean_bps": mean(buffer_deltas) * 10000 if buffer_deltas else None,
            "rule": "hold shadow incumbent if rank is one or two at every fifth scheduled decision",
        },
        "portfolio_evidence": "paired_gross_five_session_stock_returns_no_account_replay",
    }


def train(layout, config, meter):
    from . import t3_expanded_input

    cutoff = config["development_end_exclusive"]
    scope = layout.scope("training", "development")
    training = layout.path("training", "development", "t3", "challenger", "models")
    results = layout.path("results", "development", "t3", "challenger", "models")
    names = (*methods.DEFAULT_PAIR, methods.T3_CHALLENGER)
    inventory = t3_expanded_input.inventory(layout.data, cutoff)
    spec = {
        "cutoff": cutoff,
        "input_inventory": inventory,
        "legacy_input": t3_history.identity(layout.data, cutoff),
        "protocol": {"target": "T3", "design": ENGINE, "labels": LABEL,
                     "estimators": {**{n: methods.PARAMS[n] for n in methods.DEFAULT_PAIR},
                                    methods.T3_CHALLENGER: methods.T3_CHALLENGER_PARAMS},
                     "folds": [config["first_train_dates"], config["fold_dates"]],
                     "variants": VARIANTS, "weights": [0.5, 1 / 3],
                     "coverage_gap": [MIN_EXTRA_DATES, MIN_EXTRA_ROW_SHARE],
                     "optimizations": ["single_packed_mature_prefix", "calendar_membership_index_and_single_row_projection"],
                     "scoring": "paired_rank_ic_and_ex_ante_top_bottom_on_common_cross_sections",
                     "buffer_diagnostic": "retain_incumbent_if_top_two_every_fifth_scheduled_decision",
                     "implementation": {f.__name__: storage.file_hash(f.__file__) for f in
                                        (t3_expanded_input, t3_industry_features, methods)},
                     "runner": storage.file_hash(__file__)},
    }
    with study.track(scope, "fit", spec) as trial:
        training.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".challenger-input-", dir=training) as temporary:
            spool = Path(temporary) / "rows.jsonl"
            _progress("admit_expanded_input")
            loaded, source = t3_expanded_input.load(layout.data, cutoff, expected_inventory=inventory)
            delivery = loaded[0]["version"]
            _progress("expanded_source_admitted", delivery=delivery,
                      extension_asset_days=source["admitted_extension_asset_days"])
            index_metrics = _check_index(loaded)
            _progress("verified_second_optimization", **index_metrics)
            coverage = _make_rows(loaded, spool)
            del loaded
            _progress("coverage_ready", mature=coverage["mature_for_fit"],
                      dates=coverage["eligible_dates"], extended=coverage["materially_changed"])
            last_fold = ceil((coverage["scheduled_decision_dates"] - config["first_train_dates"])
                             / config["fold_dates"])
            if last_fold < 1:
                raise ValueError("Insufficient decision dates for representative-fold preflight")
            representative = []
            options = {}
            for industry in (False, True):
                version = ENGINE + ("/" + t3_industry_features.FEATURE_VERSION if industry else "")
                options[industry] = dict(
                    data_version=delivery, cutoff=cutoff, min_train_dates=config["first_train_dates"],
                    fold_dates=config["fold_dates"], feature_version=version, label_version=LABEL,
                    methods=names, result_store=results, resource_snapshot=meter.snapshot)
                t0 = perf_counter()
                probe = methods.run_methods(_rows(spool, industry), training,
                                            only_fold=last_fold, **options[industry])
                if set(probe["representative_folds"]) != set(names):
                    raise ValueError("Representative fold did not fit or recover all configured estimators")
                measure = {"industry_environment": industry, "fold": last_fold,
                           "seconds": round(perf_counter() - t0, 3),
                           "data_matrix_bytes": probe["training_matrix_bytes"],
                           "resource": meter.snapshot()}
                representative.append(measure)
                _progress("representative_fold_verified", **measure)
            fits = []
            for industry in (False, True):
                _progress("walk_forward", industry_environment=industry)
                fit = t3_final.run_and_refit(
                    _rows(spool, industry), training, scope_root=scope, target="T3", origin=None,
                    **options[industry],
                )
                if fit["final_refit"]["status"] != "complete":
                    raise ValueError("Insufficient mature data for OOF and reloaded final estimators")
                fits.append(fit)
                _progress("fit_complete", industry_environment=industry, run=Path(fit["run_dir"]).name,
                          folds=fit["fold_count"], new_fits=fit["fit_count"],
                          matrix_bytes=fit["training_matrix_bytes"],
                          matrix_pack_seconds=fit["training_matrix_pack_seconds"])
        runs = [Path(fit["run_dir"]) for fit in fits]
        account = data.preflight(layout.data, cutoff=cutoff)
        evidence = _evaluate(runs, results)
        ids = [p.name for p in runs]
        report_id = storage.digest([trial.key, delivery, ids, account])
        path = layout.path("analysis", "development", "t3", "challenger", report_id, "report.json")
        report = {
            "design": ENGINE, "classification": "exploratory_development_exposed",
            "cutoff": cutoff, "input": delivery, "sources": source, "coverage": coverage,
            "optimization_round_two": {
                "dates": index_metrics["dates"],
                "identical_candidate_ids": index_metrics["identical_candidate_ids"],
                **{key: index_metrics[key]["membership_versions_examined"]
                   for key in ("scan_all", "interval_index")},
            },
            "results": evidence,
            "runs": ids, "final_refits": [fit["final_refit"]["id"] for fit in fits],
            "account_replay": {"status": "not_run", "delivery_preflight": account},
        }
        if path.exists():
            if storage.encode(storage.read(path)) != storage.encode(report):
                raise ValueError("Existing comparison report disagrees with reproduced evidence")
        else:
            storage.atomic_write(path, report)
        trial.result = {"input": delivery, "report": str(path), "run_ids": ids,
                        "representative_fold_measurements": representative, "index_measurement": index_metrics}
    return {"status": "development_fit_complete", "report": str(path), "coverage": coverage,
            "runs": ids, "new_fold_fits": [fit["fit_count"] for fit in fits],
            "new_final_fits": [fit["final_refit"]["fit_count"] for fit in fits],
            "resources": meter.snapshot()}
