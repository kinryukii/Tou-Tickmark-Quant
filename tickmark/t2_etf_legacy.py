"""Replay the old ETF Ridge algorithm on the extended daily-only archive."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, time, timezone
from importlib.metadata import version
from itertools import groupby
from math import ceil, isfinite
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from . import data, evaluation, labels, methods, pipeline, storage, study
from . import t1_fit, t1_history, t2_etf_data, t2_history, t2_pool, t2_samples
from .layout import safe_child

SCOPE = "development"
FEATURE_VERSION = "t2-legacy-etf-daily-only-v1"
LABEL_VERSION = "t2-legacy-etf-relative-5d-adjusted-archive-v1"
METHOD = "ridge"
FEATURES = tuple(t2_samples.BASE_FEATURES[:4])
FOLD_DATES = 63
DESIGN = {
    "target": "T2",
    "variant": "legacy_etf_daily_bridge",
    "methods": {METHOD: methods.PARAMS[METHOD]},
    "target_label": "sector ETF minus SPY, next open to fifth close using archive-adjusted total-return levels",
    "feature_inputs": list(FEATURES) + ["sector_indicators"],
    "feature_clock": "previous full session, 60-session long lookback, 21-session same-source dollar volume",
    "label_maturity": "open of the session after the fifth close",
    "comparison": ["20-session relative strength", "frozen dual-frequency Ridge OOF on original labeled overlap"],
    "coverage_gate": {"minimum_growth_fraction": 0.25, "or_minimum_extra_eligible_dates": 252},
    "fold_rule": "expanding with 63 decision sessions in each validation fold, chronological label purge",
    "scope": "historical development archive; earlier SPY session grid and all archive prices are replay proxies",
    "relation_to_original": "same endpoint arithmetic and Ridge algorithm; four daily fields only, "
                            "retrospective adjusted label basis, proxy maturity and quarterly OOF cadence",
}


def _last_original(project, cutoff):
    path = project.path("training", SCOPE, "research_trials.sqlite3")
    if not path.is_file():
        raise ValueError("No registered historical dual-frequency ETF Ridge result")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("""
            SELECT json_extract(a.result, '$.run')
            FROM attempts a JOIN designs d ON a.design_id=d.id
            WHERE a.status='completed' AND d.stage='fit'
              AND json_extract(a.result, '$.target')='T2'
              AND json_extract(d.spec, '$.protocol.feature_version')=?
              AND json_extract(d.spec, '$.cutoff')=?
            ORDER BY a.id DESC LIMIT 1
        """, (t2_history.FEATURE_VERSION, cutoff)).fetchone()
    if not row or not row[0]:
        raise ValueError("No registered historical dual-frequency ETF Ridge result")
    return row[0]


def preflight(project, config, *, snapshot=None, legacy_etf_run=None):
    current = t2_etf_data.preflight(project, config, snapshot=snapshot)
    if not current["ready"]:
        return current
    cutoff = current["cutoff"]
    try:
        reference = legacy_etf_run or _last_original(project, cutoff)
        original = t2_pool._run(project, "T2", reference, cutoff)
        if original[3]["feature_version"] != t2_history.FEATURE_VERSION:
            raise ValueError("Expected the original dual-frequency historical T2 model")
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        return {**current, "ready": False, "status": "waiting_for_legacy_t2_reference", "missing": [str(error)]}
    return {**current, "status": "legacy_etf_daily_inputs_frozen", "legacy_etf_run": reference}


def _session_clocks(sessions, decisions, calendar):
    eastern = ZoneInfo("America/New_York")
    opened, closed = [], []
    for day, clock in zip(sessions, decisions, strict=True):
        if day in calendar:
            op, cl, decision = calendar[day]
            if decision != clock:
                raise ValueError("ETF archive and official calendar decision clocks differ")
        else:
            # Only date ordering is observed for this part of the archive.
            op = datetime.combine(datetime.fromisoformat(day).date(), time(9, 30), eastern)
            op = op.astimezone(timezone.utc).isoformat()
            cl = clock
        opened.append(op)
        closed.append(cl)
    return opened, closed


def _samples(archive, calendar, cutoff):
    import numpy as np

    days, decisions, symbols = (archive[k] for k in ("sessions", "decision_at", "symbols"))
    if not days or days[-1] >= cutoff:
        raise ValueError("The bridge archive may contain only admitted development sessions")
    opened, closed = _session_clocks(days, decisions, calendar)
    start, close, raw, volume, sources = (archive[k] for k in (
        "adjusted_open", "adjusted_close", "raw_close", "volume", "volume_source"))
    market = symbols.index("SPY")
    universe = [(j, symbol) for j, symbol in enumerate(symbols) if j != market]
    inception = {j: int(valid[0]) if (valid := np.flatnonzero(np.isfinite(close[:, j]))).size else len(days)
                 for j, _ in universe}
    indicators = {j: tuple(float(j == k) for k, _ in universe) for j, _ in universe}
    prices = {}
    for i in range(len(days) - 1):
        for j, symbol in enumerate(symbols):
            if isfinite(close[i, j]):
                prices[symbol, days[i]] = ({"tri_close": float(close[i, j]), "close": float(raw[i, j]),
                                           "volume": float(volume[i, j]), "published_at": opened[i+1]},)
    for i in range(len(days) - 6):
        clock, mature = decisions[i], opened[i+6]
        if mature[:10] >= cutoff:
            continue
        eligible_outcome = np.all(np.isfinite(close[i+1:i+6]), axis=0) & np.isfinite(start[i+1])
        for j, symbol in universe:
            if i < inception[j]:
                continue
            x, baseline, known = None, None, None
            reason = ""
            try:
                if i < 61 or not isfinite(close[i-61, j]) or not isfinite(close[i-61, market]):
                    raise LookupError("prior_60_session_price_unavailable")
                s = sources[i-21:i, j]
                daily, known = t2_samples._daily_features(prices, symbol, "SPY", days, i-1, clock)
                baseline = daily[1]
                if not s[0] or not np.all(s == s[0]) or not all(v is not None and isfinite(v) for v in daily):
                    raise LookupError("incomparable_or_missing_turnover")
                x = [*daily, *indicators[j]]
            except LookupError as error:
                reason = str(error)
                if reason.startswith("missing point-in-time price"):
                    reason = "incomplete_daily_inputs"
            y = None
            if eligible_outcome[market] and eligible_outcome[j]:
                y = labels.sector_return(start[i+1, j], close[i+5, j], start[i+1, market], close[i+5, market])
            yield {
                "sample_id": f"T2|{FEATURE_VERSION}|{symbol}|{days[i]}",
                "asset": symbol, "target": "T2", "benchmark": "SPY", "unit": "return",
                "decision_at": clock, "available_at": opened[i+1], "end_at": closed[i+5],
                "clock": "historical_archive_proxy_previous_full_session", "horizon": "5_sessions",
                "feature_version": FEATURE_VERSION, "label_version": LABEL_VERSION,
                "features": x, "features_available_at": known, "simple_baseline": baseline,
                "missing_reason": reason, "y": y, "label_available_at": mature if y is not None else None,
                "label_missing_reason": "" if y is not None else "incomplete_five_session_etf_or_spy_outcome",
            }


def _reference_scores(original):
    original_dates, original_scores = set(), {}
    for row, forecast in t2_pool._one_method(original, METHOD):
        if row["y"] is not None and not row["missing_reason"]:
            original_dates.add(row["decision_at"])
            if forecast is not None:
                key = (row["decision_at"], row["asset"], row["available_at"], row["end_at"])
                original_scores[key] = (forecast, row["y"])
    return len(original_dates), original_scores


def _score(original_scores, bridge):
    rank_sum, rank_n, coverage = Counter(), Counter(), Counter()
    error_sum = Counter()
    for at, group in groupby(t2_pool._one_method(bridge, METHOD), key=lambda entry: entry[0]["decision_at"]):
        available, overlap = [], []
        for row, new in group:
            y, baseline = row["y"], row["simple_baseline"]
            if new is None or y is None or baseline is None:
                continue
            available.append((y, new, baseline))
            old = original_scores.get((at, row["asset"], row["available_at"], row["end_at"]))
            if old is not None:
                overlap.append((old[1], new, old[0], y))
        panels = [("all_archive", available, ("ridge", "relative_strength_20")),
                  ("paired_original_label", overlap, ("bridge_ridge", "prior_dual_frequency_ridge"))]
        if len(available) == len(t2_etf_data.SYMBOLS) - 1:
            panels.append(("all_11_archive", available, ("ridge", "relative_strength_20")))
        for subset, entries, names in panels:
            coverage[subset] += len(entries)
            for i, name in enumerate(names, 1):
                rank = evaluation.rank_ic([(values[i], values[0]) for values in entries])
                if rank is not None:
                    rank_sum[subset, name] += rank
                    rank_n[subset, name] += 1
                error_sum[subset, name] += sum(abs(values[i] - values[0]) for values in entries)
        error_sum["paired_original_label", "abs_label_difference"] += sum(
            abs(archive_y-original_y) for original_y, _, _, archive_y in overlap)
    results = defaultdict(dict)
    for subset, name in sorted(error_sum):
        count = coverage[subset]
        dates = rank_n[subset, name]
        value = {"rows": count, "mean_absolute_error": error_sum[subset, name] / count if count else None}
        if name != "abs_label_difference":
            value.update(rank_ic_dates=dates, mean_rank_ic=rank_sum[subset, name] / dates if dates else None)
        results[subset][name] = value
    return dict(results)


def _representative_fold(rows, minimum, width):
    decisions = sorted({r["decision_at"] for r in rows})
    maturity_by_date = {r["decision_at"]: r["label_available_at"] for r in rows
                        if r["y"] is not None and r["features"] is not None}
    maturity = sorted(maturity_by_date.values())
    if len(maturity) < minimum:
        raise ValueError("Insufficient mature daily-only ETF history")
    for fold, start in enumerate(decisions[minimum::width], 1):
        if maturity[minimum-1] < start:
            return fold
    raise ValueError("No representative forward fold for daily-only ETF history")


def run(project, config, meter, *, snapshot=None, legacy_etf_run=None):
    state = preflight(project, config, snapshot=snapshot, legacy_etf_run=legacy_etf_run)
    if not state["ready"]:
        return state, 2
    cutoff, reference = state["cutoff"], state["legacy_etf_run"]
    source = t2_pool._run(project, "T2", reference, cutoff)
    training = project.scope("training", SCOPE)
    results = project.path("results", SCOPE, "t2", "models")
    model_store = project.path("training", SCOPE, "t2", "models")
    for suffix in ("", "-journal", "-wal", "-shm"):
        safe_child(training, "research_trials.sqlite3" + suffix)
    protocol = {
        **DESIGN, "feature_version": FEATURE_VERSION, "label_version": LABEL_VERSION,
        "first_train_dates": config["first_train_dates"], "fold_dates": FOLD_DATES,
        "implementation": pipeline._implementation("t2_etf_legacy", "t2_etf_data", "t1_history", "t2_samples",
                                                    "data", "labels", "methods", "evaluation", "t1_fit"),
        "versions": {p: version(p) for p in ("numpy", "scikit-learn", "pyarrow", "joblib")},
        "resources": config.get("t2_resource_limits", {}),
    }
    spec = {"delivery_id": state["delivery_id"], "cutoff": cutoff, "protocol": protocol,
            "frozen_dual_frequency_oof": reference}
    with study.track(training, "fit", spec) as trial:
        observer = t1_fit._FoldMeter(meter, training, protocol["resources"], True)
        archive = t2_etf_data.load(project, state)
        calendar_binding = state["binding"]["calendar"]
        calendar_paths = [safe_child(project.data, name) for name in calendar_binding]
        calendar = t1_history._calendar(calendar_paths, cutoff)
        if any(t2_etf_data._stat(path) != calendar_binding[path.relative_to(project.data).as_posix()]
               for path in calendar_paths):
            raise ValueError("The registered ETF bridge calendar changed")
        rows = list(_samples(archive, calendar, cutoff))
        eligible = [r for r in rows if r["y"] is not None and r["features"] is not None]
        daily_counts = Counter(r["decision_at"][:10] for r in eligible)
        old_count, original_scores = _reference_scores(source)
        if not old_count:
            raise ValueError("The original ETF Ridge has no eligible fitted dates")
        increase = len(daily_counts) - old_count
        gate = DESIGN["coverage_gate"]
        triggered = (increase >= gate["or_minimum_extra_eligible_dates"]
                     or increase >= ceil(old_count * gate["minimum_growth_fraction"]))
        coverage = {"previous_eligible_dates": old_count, "current_eligible_dates": len(daily_counts),
                    "extra_eligible_dates": increase, "gate_triggered": triggered, "eligible_rows": len(eligible),
                    "all_11_sectors_eligible_dates": sum(n == len(archive["symbols"])-1 for n in daily_counts.values()),
                    "scheduled_rows": len(rows), "first_eligible_decision": min(daily_counts, default=None),
                    "last_eligible_decision": max(daily_counts, default=None),
                    "eligible_by_sector": dict(Counter(r["asset"] for r in eligible))}
        report = {"cutoff": cutoff, "study_id": trial.key, "reference_dual_frequency_run": reference,
                  "archive_delivery": state["delivery_id"], "classification": "exploratory_development_exposed",
                  "coverage": coverage, "design": DESIGN, "formal_test_used": False}
        status, fit_count, formal_bytes = "coverage_gate_not_met", 0, 0
        final = {}
        representative = None
        if triggered:
            kwargs = dict(data_version=state["delivery_id"], cutoff=cutoff, methods=(METHOD,),
                          min_train_dates=protocol["first_train_dates"], fold_dates=protocol["fold_dates"],
                          upstream=(storage.digest(protocol),), resource_snapshot=observer.snapshot,
                          result_store=results)
            fold = _representative_fold(rows, kwargs["min_train_dates"], kwargs["fold_dates"])
            pilot = methods.run_methods(iter(rows), model_store, only_fold=fold, **kwargs)
            run_path = Path(pilot["run_dir"])
            representative = t1_fit._representative(run_path, results, pilot)
            observer.snapshot()
            fitted = methods.run_methods(iter(rows), model_store, **kwargs)
            current = t2_pool._run(project, "T2", run_path.name, cutoff)
            final = t1_fit._final(project, SCOPE, LABEL_VERSION, current[2], current[4],
                                 {r["sample_id"]: r["features"] for r in eligible}, cutoff, observer, target="T2")
            if final["train_rows"] != len(eligible):
                raise ValueError("Daily bridge final fit and admitted rows differ")
            report.update(run=run_path.name, prediction=_score(original_scores, current))
            status = "daily_bridge_fit_complete"
            fit_count = pilot["fit_count"] + fitted["fit_count"] + final["fit_count"]
            formal_bytes = pilot["incremental_bytes"] + fitted["incremental_bytes"] + final["incremental_bytes"]
        report_path = project.path("analysis", SCOPE, "t2", trial.key, "report.json")
        if report_path.is_file():
            if storage.read(report_path) != report:
                raise ValueError("Daily bridge results differ from the same frozen design")
        else:
            storage.atomic_write(report_path, report)
            formal_bytes += report_path.stat().st_size
        trial.result = {"target": "T2", "variant": DESIGN["variant"], "status": status, "study_id": trial.key,
                        "run": report.get("run"), "report": str(report_path), "eligible_rows": len(eligible)}
        receipt = project.path("training", SCOPE, "t2", "attempts", f"{trial.attempt}.json")
        result = {**trial.result, "coverage": coverage, "receipt": str(receipt), "fit_count": fit_count,
                  "incremental_bytes": formal_bytes, "representative_fold": representative,
                  "final_model": final.get("model_path"), "reload_verified": final.get("reload_verified"),
                  "resources": observer.snapshot()}
        storage.atomic_write(receipt, result)
    return result, 0
