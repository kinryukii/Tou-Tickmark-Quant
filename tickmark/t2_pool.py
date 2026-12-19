"""T2 development on the point-in-time 13F pool and a frozen T3 comparator."""
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import re

from . import account, data, evaluation, methods, pipeline, storage, study, t1_fit, t2_history, t3_history
from .layout import safe_child

SCOPE = "development"
METHOD = methods.T2_POOL_METHOD
PARAMS = {"alpha": 10.0, "sector_effect_scale": 0.25, "shrink_members": 4.0}
FEATURE_VERSION = "t2-pool-daily-and-last30-v1"
LABEL_VERSION = "t2-pit-13f-covered-pool-open-to-fifth-close-v2"
MIN_POOL_COVERAGE = 0.95
MIN_SECTOR_COVERAGE = 0.80
STOCK_CAP = 0.10
SECTOR_CAP = 0.35
SHIFT_CAP = 0.025
TURNOVER_LIMIT = 0.05
DESIGN = {
    "label": "equally weighted industry minus the equally weighted price-covered 13F pool",
    "roster": "effective 13F rank 1-300, including unclassified stocks in the parent pool",
    "coverage": {
        "decision_roster": "select by previous and decision-day comparable prices before using forward returns",
        "pool_min_covered_weight": MIN_POOL_COVERAGE, "sector_min_covered_weight": MIN_SECTOR_COVERAGE,
        "missing_outcomes": "use the observed equal-weight pool return for missing holdings, keeping fixed decision weights",
        "maturity": "no earlier than the historical publication time of the fifth close",
        "portfolio_proxy": "requires complete outcomes for all selected stocks",
    },
    "features": "the 10 already-frozen daily and last-30-minute T2 inputs, pool sector count and sector indicators",
    "candidate_use": "data-covered historical proxy; exposed development history",
    "methods": {METHOD: PARAMS},
    "portfolio": {
        "signals": "same frozen equal T3 OOF, positive stocks only, equally weighted within each industry",
        "fixed_budget": "equal budgets across eligible industries subject to common caps",
        "natural_budget": "budgets proportional to positive T3 stock counts subject to common caps",
        "T2_overlay": "shift from lowest to highest available T2 score, using the same stocks",
        "stock_cap": STOCK_CAP, "sector_cap": SECTOR_CAP,
        "per_sector_shift_cap": SHIFT_CAP, "one_way_overlay_limit": TURNOVER_LIMIT,
        "costs": account.COST_SCENARIOS,
        "clock": "non-overlapping five-session portfolios; standalone open and close per cohort",
        "largest_stock_check": "remove industry's largest natural stock; break equal-weight ties by published 13F rank then security ID",
    },
}


class HierarchicalRidge:
    """Shared coefficients and penalized sector deviations, with small groups pooled."""

    def __init__(self, *, alpha, sector_effect_scale, shrink_members):
        self.alpha = alpha
        self.sector_effect_scale = sector_effect_scale
        self.shrink_members = shrink_members

    def _design(self, x):
        import numpy as np

        count = x[:, 10:11]
        reliability = count / (count + self.shrink_members)
        common = self.scaler_.transform(x[:, :10]) * reliability
        industry = x[:, 11:] * (self.sector_effect_scale * np.sqrt(reliability))
        return np.column_stack((common, industry))

    def fit(self, x, y):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        self.scaler_ = StandardScaler().fit(x[:, :10])
        self.regressor_ = Ridge(alpha=self.alpha).fit(self._design(x), y)
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, x):
        return self.regressor_.predict(self._design(x))


def _run(project, target, ident, cutoff):
    if not ident or not re.fullmatch(r"[a-f0-9]{64}", ident):
        raise ValueError(f"Choose the complete frozen {target} OOF run ID")
    prefix = (target.lower(), "historical", "models") if target == "T3" else ("t2", "models")
    run = project.path("training", SCOPE, *prefix, "runs", ident)
    results = project.path("results", SCOPE, *prefix)
    plan = storage.read(safe_child(run, "manifest.json"))
    sample_dir = safe_child(results, "datasets", plan["dataset"])
    dataset = storage.read(safe_child(sample_dir, "manifest.json"))
    payload_sha = dataset.pop("sha256")
    if (storage.digest(plan) != ident or storage.digest(dataset) != sample_dir.name
            or dataset["target"] != target or data._day(dataset["cutoff"][:10]) != cutoff):
        raise ValueError(f"{target} OOF identity or cutoff mismatch")
    return run, results, plan, dataset, safe_child(sample_dir, "evaluation_inputs.jsonl"), payload_sha


def preflight(project, config, *, t2_etf_run, t3_run, snapshot=None):
    cutoff = config["development_end_exclusive"]
    state = t2_history.preflight(project, cutoff, snapshot)
    if not state["ready"]:
        return state
    try:
        t2 = _run(project, "T2", t2_etf_run, cutoff)
        t3 = _run(project, "T3", t3_run, cutoff)
        daily = t3_history.identity(project.data, cutoff)
        if (t2[3]["data_version"] != state["delivery_id"]
                or t2[3]["feature_version"] != t2_history.FEATURE_VERSION
                or t3[3]["feature_version"] != t3_history.REPLAY
                or t3[3]["data_version"] != daily):
            raise ValueError("The frozen predictions do not bind to the selected historical inputs")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        return {**state, "ready": False, "missing": [str(exc)], "status": "pool_inputs_not_ready"}
    return {**state, "status": "pool_inputs_frozen", "t2_etf_run": t2_etf_run, "t3_run": t3_run,
            "t3_daily_delivery": daily, "account_input_preflight": data.preflight(project.data, cutoff=cutoff)}


def _returns(prices, asset, first, last):
    entry, exit_ = prices.get((asset, first)), prices.get((asset, last))
    if not entry or not exit_ or entry[0]["tri_segment"] != exit_[0]["tri_segment"]:
        return None
    return (exit_[0]["tri_close"] / entry[0]["tri_open"] - 1,
            max(entry[0]["published_at"], exit_[0]["published_at"]))


def _pool_row(prices, asset, day, prior, first, last, clock):
    # Coverage is decided before asking for either forward price.
    old, now = prices.get((asset, prior)), prices.get((asset, day))
    if not old or not now or now[0]["published_at"] > clock or old[0]["published_at"] > clock:
        return False, None
    if old[0]["tri_segment"] != now[0]["tri_segment"]:
        return False, None
    return True, _returns(prices, asset, first, last)


def _basket(outcomes, min_coverage=1.0, *, fill=None):
    observed = [outcome for outcome in outcomes if outcome is not None]
    if not observed or len(observed) / len(outcomes) < min_coverage:
        return None
    actual = sum(ret for ret, _ in observed)
    published = max(clock for _, clock in observed)
    if fill is None:
        return actual / len(observed), published
    return ((actual + (len(outcomes) - len(observed)) * fill[0]) / len(outcomes),
            max(published, fill[1]))


def _samples(project, state, delivery):
    base_rows = t2_history.prepare(project, state)
    manifest, limit, sessions, members, prices = t3_history.load(
        project.data, state["cutoff"], include_unclassified=True)
    if manifest["version"] != state["t3_daily_delivery"]:
        raise ValueError("The price and membership freeze changed after registration")
    days = sorted(sessions)
    by_day = {day: i for i, day in enumerate(days)}
    by_asset = sorted(members.items())
    rows, panels, cover = [], {}, Counter()
    for clock, cross_section in groupby(base_rows, key=lambda r: r["decision_at"]):
        day = clock[:10]
        if day not in by_day or not manifest["first_decision"] <= day <= manifest["last_decision"]:
            continue
        i = by_day[day]
        first, last = days[i+1], days[i+5]
        sectors = defaultdict(list)
        rank, group, outcomes = {}, {}, {}
        for asset, records in by_asset:
            member = data._membership(records, day, clock)
            if member is None or not 1 <= member["rank"] <= 300:
                continue
            cover["active_13f_stock_days"] += 1
            covered, outcome = _pool_row(prices, asset, day, days[i-1], first, last, clock)
            if not covered:
                continue
            rank[asset], group[asset], outcomes[asset] = member["rank"], member["sector"], outcome
            if member["sector"]:
                sectors[member["sector"]].append(asset)
        if not rank:
            continue
        cover["covered_13f_stock_days"] += len(rank)
        cover["forward_covered_stock_days"] += sum(outcome is not None for outcome in outcomes.values())
        cover["unclassified_covered_stock_days"] += sum(not industry for industry in group.values())
        end_publication = sessions[last][2]
        parent = _basket(list(outcomes.values()), MIN_POOL_COVERAGE)
        cover["pool_days"] += 1
        cover["complete_pool_days"] += int(all(outcome is not None for outcome in outcomes.values()))
        cover["pool_days_with_admitted_labels"] += int(parent is not None and max(parent[1], end_publication)[:10] < limit)
        removed = {min(assets, key=lambda asset: (rank[asset], asset)) for assets in sectors.values()}
        reduced_parent = _basket([outcome for asset, outcome in outcomes.items() if asset not in removed],
                                 MIN_POOL_COVERAGE)
        panel = {
            "clock": (sessions[first][0], sessions[last][1]), "rank": rank, "group": group,
            "outcomes": outcomes, "sample_every_fifth_session": i % 5 == 0, "leave_one_out": {},
        }
        panels[clock] = panel
        for old in cross_section:
            sector = old["asset"]
            n = len(sectors[sector])
            features = old["features"]
            if (old["available_at"], old["end_at"]) != panel["clock"]:
                raise ValueError("T2 and T3 historical decision horizons are misaligned")
            if old["features"] is not None and n:
                features = [*features[:10], n, *features[11:]]
            else:
                features = None
            sector_outcomes = [outcomes[asset] for asset in sectors[sector]]
            actual = _basket(sector_outcomes, MIN_SECTOR_COVERAGE, fill=parent) if parent else None
            maturity = max(actual[1], parent[1], end_publication) if actual else None
            paired = maturity and maturity[:10] < limit
            cover["sector_labels_with_neutral_mark"] += int(bool(paired) and any(v is None for v in sector_outcomes))
            reduced = [outcomes[asset] for asset in sectors[sector] if asset not in removed]
            without = _basket(reduced, MIN_SECTOR_COVERAGE, fill=reduced_parent) if reduced_parent else None
            if without and max(without[1], reduced_parent[1], end_publication)[:10] < limit:
                panel["leave_one_out"][sector] = without[0] - reduced_parent[0]
            rows.append({
                **old, "benchmark": "PIT_13F_COVERED_POOL", "delivery_id": delivery,
                "sample_id": f"T2|{LABEL_VERSION}|{sector}|{clock}",
                "feature_version": FEATURE_VERSION, "label_version": LABEL_VERSION, "features": features,
                "missing_reason": "" if features is not None else (old["missing_reason"] or "no_covered_sector_members"),
                "y": actual[0] - parent[0] if paired else None,
                "label_available_at": maturity if paired else None,
                "label_missing_reason": "" if paired else "fixed_basket_below_coverage_or_immature",
                "member_count": n,
            })
    return rows, panels, dict(cover)


def _one_method(source, name):
    run, results, plan, _, path, checksum = source
    if storage.file_hash(path) != checksum:
        raise ValueError("OOF sample checksum differs from its frozen manifest")
    metadata = iter(methods._read_rows(path))
    for fold in range(plan["fold_count"]):
        _, predictions = methods._read_fold(safe_child(run, name, f"fold-{fold:05d}"),
                                            run.name, name, fold, result_store=results)
        for score in methods._read_rows(predictions):
            row = next(metadata)
            keys = ("sample_id", "asset", "decision_at", "available_at", "end_at", "target")
            if any(row[k] != score[k] for k in keys):
                raise ValueError("OOF prediction and admitted sample differ")
            yield row, score["prediction"]
    if next(metadata, None) is not None:
        raise ValueError("Frozen OOF predictions omit sample coverage")


def _frozen_scores(project, state, panels):
    cutoff = state["cutoff"]
    sectors, t3_scores = defaultdict(dict), defaultdict(dict)
    old = _run(project, "T2", state["t2_etf_run"], cutoff)
    for row, prediction in _one_method(old, "ridge"):
        when = row["decision_at"]
        if when in panels and (row["available_at"], row["end_at"]) == panels[when]["clock"]:
            sectors[when][row["asset"]] = (prediction, row["y"])
    t3 = _run(project, "T3", state["t3_run"], cutoff)
    for fold in methods.iter_evaluation_folds(t3[0], fixed_weight=0.5, result_store=t3[1]):
        for row in fold["predictions"]["equal"]:
            when = row["decision_at"]
            panel = panels.get(when)
            if (panel and row["coverage"] == "paired"
                    and row["prediction"] is not None and row["prediction"] > 0
                    and (row["available_at"], row["end_at"]) == panel["clock"]
                    and panel["group"].get(row["asset"]) == row["benchmark"]):
                t3_scores[when][row["asset"]] = row["prediction"]
    return sectors, t3_scores


def _budgets(seeds, limits, total):
    remaining, result = set(seeds), {}
    while remaining:
        divisor = sum(seeds[k] for k in sorted(remaining))
        wanted = {k: total * seeds[k] / divisor for k in sorted(remaining)}
        full = {k for k, value in wanted.items() if value > limits[k]}
        if not full:
            return result | wanted
        for k in sorted(full):
            result[k] = limits[k]
            total -= limits[k]
        remaining -= full
    return result


def _shift(natural, caps, scores):
    weights = dict(natural)
    ordered = sorted((scores[k], k) for k in scores.keys() & natural.keys())
    budget = TURNOVER_LIMIT
    if len(ordered) < 2:
        return weights
    covered_weight = sum(natural[k] for _, k in ordered)
    if covered_weight <= 0:
        return weights
    center = sum(score * natural[k] for score, k in ordered) / covered_weight
    donors = [k for score, k in ordered if score < center]
    recipients = [k for score, k in reversed(ordered) if score > center]
    for bottom in donors:
        for top in recipients:
            if budget <= 1e-12:
                return weights
            sell = weights[bottom] - max(0, natural[bottom] - SHIFT_CAP)
            buy = min(caps[top], natural[top] + SHIFT_CAP) - weights[top]
            delta = min(sell, buy, budget)
            if delta > 0:
                weights[bottom] -= delta
                weights[top] += delta
                budget -= delta
    return weights


def _portfolio(panel, positive_scores, signals, *, remove_largest=False):
    grouped = defaultdict(list)
    for stock in sorted(positive_scores):
        grouped[panel["group"][stock]].append(stock)
    if remove_largest:
        grouped = {sector: [a for a in stocks if a != min(stocks, key=lambda s: (panel["rank"][s], s))]
                   for sector, stocks in grouped.items() if len(stocks) > 1}
    counts = {sector: len(stocks) for sector, stocks in sorted(grouped.items())}
    if not counts:
        return None
    caps = {sector: min(SECTOR_CAP, STOCK_CAP * size) for sector, size in counts.items()}
    total = min(1, sum(caps.values()))
    fixed = _budgets(dict.fromkeys(counts, 1), caps, total)
    natural = _budgets(counts, caps, total)
    variants = {"fixed": fixed, "natural": natural}
    variants.update({name: _shift(natural, caps, industry_scores) for name, industry_scores in signals.items()})
    if any(panel["outcomes"][asset] is None for stocks in grouped.values() for asset in stocks):
        return None
    result = {}
    for name, weights in variants.items():
        gross = sum(weights[sector] * sum(panel["outcomes"][asset][0] for asset in stocks) / len(stocks)
                    for sector, stocks in sorted(grouped.items()))
        result[name] = {"gross": gross,
                        "one_way_shift": sum(abs(weights[k] - natural[k]) for k in weights) / 2, **{
            scenario: gross - (2 * total + gross) * (float(cost["fee_bps"]) + float(cost["slippage_bps"])) / 10000
            for scenario, cost in account.COST_SCENARIOS.items()
        }}
    return result


def _allocation(panels, t3, etf, pool=None):
    variants = {"fixed", "natural", "natural_etf"}
    if pool is not None:
        variants.add("natural_pool")
    total, pairs, first, last, candidates = Counter(), 0, None, None, 0
    for decision, panel in sorted(panels.items()):
        if not panel["sample_every_fifth_session"] or not t3.get(decision):
            continue
        old = {sector: val for sector, (val, _) in etf.get(decision, {}).items() if val is not None}
        new = (pool or {}).get(decision, {})
        if not old or (pool is not None and not new):
            continue
        signals = {"natural_etf": old}
        if pool is not None:
            signals["natural_pool"] = new
        candidates += 1
        paths = {label: _portfolio(panel, t3[decision], signals, remove_largest=remove)
                 for label, remove in (("all", False), ("leave_largest_out", True))}
        if paths["all"] is None:
            continue
        first, last, pairs = first or decision, decision, pairs + 1
        for label, result in paths.items():
            if result is None:
                continue
            total[label, "n"] += 1
            for name in sorted(variants - {"natural", "fixed"}):
                shift = result[name]["one_way_shift"]
                total[label, "changed", name] += int(shift > 1e-12)
                total[label, "shift", name] += shift
            for cost in ("gross", *account.COST_SCENARIOS):
                for name in sorted(variants - {"fixed"}):
                    baseline = "fixed" if name == "natural" else "natural"
                    total[label, cost, name] += result[name][cost] - result[baseline][cost]
    return {"eligible_cohorts": candidates, "complete_cohorts": pairs, "first_decision": first, "last_decision": last,
            "mean_increment_bps_by_cohort": {label: {
                "cohorts": total[label, "n"],
                "overlay_changed_cohorts": {name: total[label, "changed", name]
                                           for name in sorted(variants - {"natural", "fixed"})},
                "mean_one_way_shift_bps": {name: 10000 * total[label, "shift", name] / total[label, "n"]
                                           for name in sorted(variants - {"natural", "fixed"})},
                **{cost: {name: 10000 * total[label, cost, name] / total[label, "n"]
                          for name in sorted(variants - {"fixed"})} for cost in ("gross", *account.COST_SCENARIOS)}
            } for label in ("all", "leave_largest_out") if total[label, "n"]}}


def _predictive(rows, panels, etf, predicted):
    dates = defaultdict(list)
    for row in rows:
        if row["y"] is not None:
            dates[row["decision_at"]].append(row)
    score_groups = defaultdict(list)
    for when, group in dates.items():
        paired = []
        transferred = []
        for row in group:
            sector, actual = row["asset"], row["y"]
            old, etf_realized = etf.get(when, {}).get(sector, (None, None))
            new = predicted.get(when, {}).get(sector)
            outside = panels[when]["leave_one_out"].get(sector)
            if etf_realized is not None:
                transferred.append((etf_realized, actual))
            if old is not None and new is not None:
                paired.append((old, new, actual, outside))
        inputs = {"ETF_realized_to_pool_realized": transferred,
                  "ETF_OOF": [(a, y) for a, _, y, _ in paired],
                  "pool_OOF": [(b, y) for _, b, y, _ in paired],
                  "pool_OOF_leave_largest_out": [(b, y) for _, b, _, y in paired if y is not None],
                  "ETF_OOF_leave_largest_out": [(a, y) for a, _, _, y in paired if y is not None]}
        for name, pairs in inputs.items():
            ic = evaluation.rank_ic(pairs)
            if ic is not None:
                score_groups[name].append(ic)
    return {name: {"date_count": len(ics), "mean_rank_ic": sum(ics) / len(ics)}
            for name, ics in sorted(score_groups.items())}


def train(project, config, meter, *, t2_etf_run, t3_run, snapshot=None):
    from importlib.metadata import version

    state = preflight(project, config, t2_etf_run=t2_etf_run, t3_run=t3_run, snapshot=snapshot)
    if not state["ready"]:
        return state, 2
    cutoff = state["cutoff"]
    implementation = pipeline._implementation("t2_pool", "t2_history", "t3_history", "methods",
                                               "t1_fit", "account", "evaluation", "data")
    inputs = {k: state[k] for k in ("delivery_id", "t3_daily_delivery", "t2_etf_run", "t3_run")}
    protocol = {**DESIGN, "target": "T2", "feature_version": FEATURE_VERSION, "label_version": LABEL_VERSION,
                "first_train_dates": config["first_train_dates"], "fold_dates": config["fold_dates"],
                "resources": config.get("t2_resource_limits", {}),
                "versions": {n: version(n) for n in ("numpy", "scikit-learn", "pyarrow", "joblib")},
                "implementation": implementation}
    spec = {"delivery_id": storage.digest(inputs), "inputs": inputs, "cutoff": cutoff, "protocol": protocol}
    training = project.scope("training", SCOPE)
    for suffix in ("", "-journal", "-wal", "-shm"):
        safe_child(training, "research_trials.sqlite3" + suffix)
    with study.track(training, "fit", spec) as trial:
        observer = t1_fit._FoldMeter(meter, training, protocol["resources"], True)
        rows, panels, coverage = _samples(project, state, spec["delivery_id"])
        observer.snapshot()
        etf, t3 = _frozen_scores(project, state, panels)
        baseline = _allocation(panels, t3, etf)
        results = project.path("results", SCOPE, "t2", "models")
        fitted = methods.run_methods(iter(rows), project.path("training", SCOPE, "t2", "models"),
                result_store=results, methods=(METHOD,), data_version=spec["delivery_id"],
                cutoff=cutoff, min_train_dates=protocol["first_train_dates"], fold_dates=protocol["fold_dates"],
                upstream=(storage.digest(protocol),), resource_snapshot=observer.snapshot)
        run = Path(fitted["run_dir"])
        plan = storage.read(safe_child(run, "manifest.json"))
        representative = t1_fit._representative(run, results, fitted, method=METHOD)
        source = _run(project, "T2", run.name, cutoff)
        pool_scores = defaultdict(dict)
        for row, val in _one_method(source, METHOD):
            if val is not None:
                pool_scores[row["decision_at"]][row["asset"]] = val
        features = {r["sample_id"]: r["features"] for r in rows if r["features"] is not None}
        final = t1_fit._final(project, SCOPE, LABEL_VERSION, plan, source[4], features,
                              cutoff, observer, target="T2", method=METHOD)
        eligible = Counter(r["asset"] for r in rows if r["sample_id"] in features and r["y"] is not None)
        if final["train_rows"] != sum(eligible.values()):
            raise ValueError("T2 pool final model omitted eligible rows")
        members_by_sector = defaultdict(list)
        for row in rows:
            if row["sample_id"] in features and row["y"] is not None:
                members_by_sector[row["asset"]].append(row["member_count"])
        report = {
            "study_id": trial.key, "classification": "exploratory_development_exposed", "design": DESIGN,
            "cutoff": cutoff, "run": run.name, "dataset": plan["dataset"], "inputs": inputs,
            "coverage": {**coverage, "sample_rows": len(rows), "eligible_rows_by_sector": dict(sorted(eligible.items())),
                         "feature_rows": len(features), "scorable_rows": sum(eligible.values()),
                         "effective_members_by_sector": {sector: {
                             "mean": sum(counts) / len(counts), "min": min(counts), "max": max(counts),
                             "mean_largest_member_weight": sum(1/n for n in counts) / len(counts),
                         } for sector, counts in sorted(members_by_sector.items())},
                         "training_through": final["through"], "first_eligible_decision": min(
                             r["decision_at"] for r in rows if r["sample_id"] in features and r["y"] is not None)},
            "prediction_rank": _predictive(rows, panels, etf, pool_scores),
            "frozen_ETF_on_T3": baseline,
            "four_way_on_common_cohorts": _allocation(panels, t3, etf, pool_scores),
            "portfolio_evidence": "standalone five-session marked-return portfolios and round-trip cost proxy",
            "account_replay": {"status": "not_run", "input_preflight": state["account_input_preflight"],
                               "requires": "complete USD as-traded execution, volume, settlement and corporate-action tape"},
            "formal_test_used": False,
        }
        report_path = project.path("analysis", SCOPE, "t2", trial.key, "report.json")
        if report_path.is_file():
            if storage.read(report_path) != report:
                raise ValueError("T2 pool evaluation changed for the same fixed inputs and protocol")
            report_bytes = 0
        else:
            storage.atomic_write(report_path, report)
            report_bytes = report_path.stat().st_size
        trial.result = {
            "target": "T2", "variant": "pool_sector", "run": run.name, "study_id": trial.key,
            "report": str(report_path), "final_model": final["model_path"], "final_model_sha256": final["model_sha256"],
        }
        receipt = project.path("training", SCOPE, "t2", "attempts", f"{trial.attempt}.json")
        result = {**trial.result, "receipt": str(receipt), "fit_count": fitted["fit_count"] + final["fit_count"],
                  "final_fit_count": final["fit_count"], "reload_verified": final["reload_verified"],
                  "representative_fold": representative, "resources": observer.snapshot(),
                  "incremental_bytes": report_bytes + fitted["incremental_bytes"] + final["incremental_bytes"],
                  "train_rows": final["train_rows"], "fold_count": fitted["fold_count"]}
        storage.atomic_write(receipt, result)
    return result, 0
