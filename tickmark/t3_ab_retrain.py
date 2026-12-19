"""Compare published T3 A/B versions and select a daily two-head fit in development."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from . import data, methods, storage, study, t3_challenger, t3_common_ab, t3_expanded_input
from . import t3_industry_features, t3_peer_rank_two_day as previous
from .layout import Layout, safe_child
from .resources import JobMeter
from .t3_dual_label_evaluation import Candidate
from .t3_nomination import TRADE_RANK


NAME = "unsmoothed-ab-retrain"
BLOCK = 60
INNER_SESSIONS = 180
FIRST_OUTER = "2023-01-01"
NATIVE_START = "2021-01-01"
PASSES = (
    ("older_sample_weight", "half_life", (504,)),
    ("sector_context", "context", (True,)),
    ("elastic_net_regularization", "alpha_multiple", (0.3, 3.0)),
    ("tree_complexity", "min_leaf", (40,)),
    ("fixed_blend", "weight_a", (0.25, 0.75)),
)
BASE_FEATURES = 8


@dataclass(frozen=True)
class Settings:
    half_life: int = 0
    context: bool = False
    alpha_multiple: float = 1.0
    min_leaf: int = 1
    weight_a: float = 0.5


BASE = Settings()


def progress(**message):
    print(storage.encode(message).decode(), flush=True)


def project(loaded, cutoff):
    manifest, _, sessions, _, prices = loaded
    days = [day for day in sorted(sessions)
            if manifest["first_decision"] <= day <= manifest["last_decision"]]
    position = {day: i for i, day in enumerate(days)}
    rows = {}
    counts = Counter()

    def samples():
        source = data._iter_loaded(loaded, 32, member_items=t3_challenger._member_items(loaded))
        for row, context in t3_industry_features.iter_context(source, prices):
            if not row["benchmark"]:
                counts["missing_industry"] += 1
                continue
            rows[row["sample_id"]] = row
            row["feature_version"] = "t3-eod-v1.1+" + t3_industry_features.FEATURE_VERSION
            row["label_version"] = t3_challenger.LABEL
            if not row["missing_reason"]:
                if len(row["features"]) != BASE_FEATURES:
                    raise ValueError("Unexpected base feature count")
                present = context["features"] is not None
                tail = context["features"] if present else [0.] * len(t3_industry_features.FEATURES)
                row["features"] = [*row["features"], *tail, float(present)]
                if present:
                    row["features_available_at"] = max(
                        row["features_available_at"], context["features_available_at"])
            yield row

    indexed, content = methods._rows_and_manifest(samples(), methods._utc(cutoff, cutoff=True))
    usable = [item for item in indexed if item[3] is not None and not item[2]["missing_reason"]]
    vector = np.asarray([item[3] for item in usable])
    actual = np.asarray([np.nan if item[2]["y"] is None else item[2]["y"] for item in usable])
    offsets = np.asarray([position[item[2]["decision_at"][:10]] for item in usable])
    # Dates are strictly ordered by the common decision clock. Missing labels never enter a fit.
    clocks = [methods._utc(sessions[day][2]) for day in days]
    maturity = np.asarray([item[1].timestamp() if item[1] else np.inf for item in usable])
    sample_ids = [item[2]["sample_id"] for item in usable]
    candidates = {}
    for i, sample_id in enumerate(sample_ids):
        row = rows[sample_id]
        if row["trade_eligible"] and 1 <= row["rank"] <= TRADE_RANK:
            candidates[i] = Candidate(row["asset"], row["rank"], row["benchmark"],
                                      row["baseline"], None, None, row["own_return"], row["y"])
    counts.update(projected_rows=len(indexed), finite_features=len(usable),
                  mature_for_final=int(np.isfinite(maturity).sum()), top150_with_features=len(candidates))
    return days, clocks, vector, actual, offsets, maturity, candidates, sample_ids, content, dict(counts)


class WalkForward:
    def __init__(self, panel):
        (self.days, self.clocks, self.x, self.y, self.offsets, self.maturity, self.candidates,
         self.ids, self.content, self.coverage) = panel
        self.day_stamps = np.array([clock.timestamp() for clock in self.clocks])
        self.cut = np.searchsorted(self.offsets, np.arange(len(self.days) + 1))
        self.candidate_indices = np.asarray(list(self.candidates))
        self.candidate_cut = np.searchsorted(self.offsets[self.candidate_indices],
                                             np.arange(len(self.days) + 1))
        self.mature = np.isfinite(self.maturity)
        self.mature_order = np.argsort(self.maturity, kind="stable")
        self.mature_times = self.maturity[self.mature_order]
        self.daily_maturity = np.full(len(self.days), -np.inf)
        np.maximum.at(self.daily_maturity, self.offsets[self.mature], self.maturity[self.mature])
        self.native = int(np.searchsorted(self.days, NATIVE_START))
        self.fits = Counter()
        self.measurements = defaultdict(float)
        self.models = {}

    def training_rows(self, start, recent_only):
        upper = self.day_stamps[start] if start < len(self.days) else np.inf
        count = np.searchsorted(self.mature_times, upper, side="left")
        rows = np.sort(self.mature_order[:count])
        minimum = self.cut[self.native] if recent_only else 0
        return rows[rows >= minimum] if minimum else rows

    def fit(self, head, cfg, start, train_rows, *, measured=True):
        model = methods._model(head)
        if head == "elastic_net":
            model.set_params(elasticnet__alpha=methods.PARAMS[head]["alpha"] * cfg.alpha_multiple)
        else:
            model.set_params(min_samples_leaf=cfg.min_leaf)
        width = self.x.shape[1] if cfg.context else BASE_FEATURES
        x_train = self.x[train_rows, :width]
        weights = (np.exp2((self.offsets[train_rows] - start) / cfg.half_life)
                   if cfg.half_life else None)
        arguments = ({"elasticnet__sample_weight": weights} if head == "elastic_net"
                     else {"sample_weight": weights}) if weights is not None else {}
        tick = perf_counter()
        model.fit(x_train, self.y[train_rows], **arguments)
        if measured:
            self.fits[head] += 1
            self.measurements[head] += perf_counter() - tick
        return model, width

    @lru_cache(maxsize=None)
    def prediction(self, head, half_life, context, parameter, start, recent_only):
        cfg = Settings(half_life=half_life, context=context)
        cfg = replace(cfg, alpha_multiple=parameter) if head == "elastic_net" else replace(cfg, min_leaf=parameter)
        train_rows = self.training_rows(start, recent_only)
        indices = self.indices(start)
        if train_rows.size < 2 or indices.size == 0:
            return np.full(indices.size, np.nan)
        model, width = self.fit(head, cfg, start, train_rows)
        return model.predict(self.x[indices, :width])

    def indices(self, start):
        end = min(start + BLOCK, len(self.days))
        return self.candidate_indices[self.candidate_cut[start]:self.candidate_cut[end]]

    def panel(self, cfg, start, *, recent_only=False):
        arguments = (cfg.half_life, cfg.context)
        a = self.prediction("elastic_net", *arguments, cfg.alpha_multiple, start, recent_only)
        b = self.prediction("shallow_gbr", *arguments, cfg.min_leaf, start, recent_only)
        result = defaultdict(dict)
        for i, pa, pb in zip(self.indices(start), a, b, strict=True):
            if np.isfinite(pa) and np.isfinite(pb):
                row = self.candidates[i]
                score = cfg.weight_a * pa + (1 - cfg.weight_a) * pb
                result[self.days[self.offsets[i]]][(row.industry, row.asset)] = row._replace(baseline=float(score))
        return result

    def preflight(self, meter):
        start = len(self.days) - min(BLOCK, len(self.days) // 3)
        indices = self.indices(start)
        train = self.training_rows(start, False)
        if len(train) < 100 or not len(indices):
            raise ValueError("Representative T3 fold lacks training or scored rows")
        start_clock = self.day_stamps[start]
        value = lambda flags: (
            np.sort(self.mature_order[:np.searchsorted(self.mature_times, start_clock, side="left")])
            if flags & 1 else np.flatnonzero(self.maturity < start_clock)
        )
        # Compare the entire representative fold at every change. From stage 1 onward,
        # restore row order before fitting and reuse the two deterministic head forecasts.
        def choose(flags):
            subset = value(flags)
            end = min(start + BLOCK, len(self.days))
            test = (self.indices(start) if flags & 2 else
                    np.flatnonzero([start <= offset < end and index in self.candidates
                                    for index, offset in enumerate(self.offsets)]))
            a, b = representative
            if flags & 4:
                score = a * 0.5 + b * 0.5
            else:
                score = np.asarray([pa * 0.5 + pb * 0.5 for pa, pb in zip(a, b, strict=True)])
            if flags & 8:
                groups = self.offsets[test]
            else:
                groups = np.asarray([self.offsets[i] for i in test])
            picks = {}
            for index, offset, rank in zip(test, groups, score, strict=True):
                row = self.candidates[index]
                key = (offset, row.industry)
                choice = (-rank, row.asset)
                if flags & 16:
                    picks[key] = min(picks.get(key, choice), choice)
                else:
                    picks.setdefault(key, []).append(choice)
            return subset, test, score, (picks if flags & 16 else {k: min(v) for k, v in picks.items()})

        tick = perf_counter()
        representative = tuple(self.fit(head, BASE, start, train, measured=False)[0].predict(
            self.x[indices, :BASE_FEATURES]) for head in methods.DEFAULT_PAIR)
        representative_fit_seconds = perf_counter() - tick
        rounds = []
        oracle = choose(0)
        for bit, name in enumerate(("indexed_maturity", "indexed_scoring_rows", "vectorized_blend",
                                     "vectorized_date_lookup", "one_pass_peer_selection")):
            before, after = (1 << bit) - 1, (1 << (bit + 1)) - 1
            if not (all(np.array_equal(a, b) for a, b in zip(oracle[:3], choose(after)[:3]))
                    and oracle[3] == choose(after)[3]):
                raise ValueError("Representative optimization changed rows, scores or choices")
            samples = []
            for flags in (before, after):
                tick = perf_counter()
                for _ in range(7):
                    choose(flags)
                samples.append((perf_counter() - tick) / 7)
            rounds.append({"round": bit + 1, "change": name, "before_ms": samples[0] * 1000,
                           "after_ms": samples[1] * 1000})
        return {"rounds": rounds, "fit_seconds": representative_fit_seconds,
                "train_rows": len(train), "score_rows": len(indices), "resources": meter.snapshot()}

    def select(self, target_start, previous_starts, compare):
        available = (self.day_stamps[target_start] if target_start < len(self.days) else np.inf)
        score_from = max(previous_starts[0], target_start - INNER_SESSIONS)
        include = (self.daily_maturity < available)
        # Exclude the last five decision sessions even when their labels are absent.
        end = target_start - 5 if target_start < len(self.days) else target_start
        inner_days = self.days[max(previous_starts[0], score_from - 5):end]
        decisions = set(self.days[score_from:end])
        active = [start for start in previous_starts if start + BLOCK > score_from - 5]

        def path(cfg):
            return {day: group for start in active for day, group in self.panel(cfg, start).items()
                    if day in positions and include[positions[day]]}

        positions = {day: offset for offset, day in enumerate(self.days) if day in inner_days}
        incumbent = BASE
        history = []
        for name, field, grid in PASSES:
            options = []
            original = path(incumbent)
            for value in grid:
                trial = replace(incumbent, **{field: value})
                candidate = path(trial)
                stats, daily = compare(inner_days, original, candidate)
                evaluated = [row for row in daily if row["date"] in decisions and
                             row["net_bps"]["high"] is not None]
                differences = [row["net_bps"]["high"] for row in evaluated]
                if len(differences) >= 40:
                    halves = np.array_split(differences, 2)
                    score = float(np.mean(differences))
                    stable = all(part.mean() > 0 for part in halves)
                else:
                    score, stable = None, False
                options.append((trial, score, stable, len(differences)))
            chosen = max((item for item in options if item[2]), key=lambda item: item[1], default=None)
            if chosen:
                incumbent = chosen[0]
            history.append({"round": name, "candidates": [
                {"settings": asdict(trial), "high_net_bps": score, "stable_two_halves": stable,
                 "paired_dates": paired} for trial, score, stable, paired in options],
                "selected": asdict(incumbent)})
        return incumbent, history


def period_report(calendar, reference, challenger, **kwargs):
    summary, daily = t3_common_ab.compare(calendar, reference, challenger, intervals=True, **kwargs)
    years = sorted({day[:4] for day in calendar})
    summary["by_year"] = {}
    for year in years:
        values = [row["net_bps"]["high"] for row in daily if row["date"].startswith(year)
                  and row["net_bps"]["high"] is not None]
        if values:
            summary["by_year"][year] = {"paired_dates": len(values), "high_net_bps": float(np.mean(values))}
    summary["first_paired"] = next((row["date"] for row in daily if row["gross_bps"] is not None), None)
    summary["last_paired"] = next((row["date"] for row in reversed(daily) if row["gross_bps"] is not None), None)
    return summary, daily


def evaluate_versions(layout, expanded):
    old, new, coverage = t3_common_ab.bound_inputs(layout, expanded)
    common_old, common_new = t3_common_ab.common(old, new)
    calendar = [day for day in sorted(expanded[2])
                if expanded[0]["first_decision"] <= day <= expanded[0]["last_decision"]]
    comparison, daily = period_report(calendar, common_old, common_new)
    coverage_only, added_daily = period_report(calendar, common_new, new, identical_slots=False)
    additions = Counter(key[0] for day, rows in new.items()
                        for key in rows.keys() - old.get(day, {}).keys())
    return {"coverage": coverage, "common": comparison, "expanded_same_model_pool_effect": coverage_only,
            "expanded_only_stock_days_by_peer": dict(additions), "new_model_fits": 0}, daily, added_daily


def score_outer(engine):
    starts = list(range(BLOCK, len(engine.days), BLOCK))
    outer = [start for start in starts if engine.days[start] >= FIRST_OUTER]
    if not outer or not 0 < outer[0] - starts[0] >= BLOCK:
        raise ValueError("Insufficient chronological separation of inner and outer folds")
    reference, selected, native, strength = {}, {}, {}, {}
    folds, predictions = [], []
    for start in outer:
        incumbent, rounds = engine.select(start, [s for s in starts if s < start], t3_common_ab.compare)
        reference.update(engine.panel(BASE, start))
        selected.update(engine.panel(incumbent, start))
        native.update(engine.panel(BASE, start, recent_only=True))
        fit_end = engine.day_stamps[start]
        eligible = engine.training_rows(start, False)
        folds.append({"start": engine.days[start], "end": engine.days[min(len(engine.days), start + BLOCK) - 1],
                      "max_train_label": engine.clocks[start].fromtimestamp(
                          float(engine.maturity[eligible].max()), engine.clocks[start].tzinfo).isoformat(),
                      "rows": int(eligible.size), "rounds": rounds})
        for i in engine.indices(start):
            row = engine.candidates[i]
            day = engine.days[engine.offsets[i]]
            key = (row.industry, row.asset)
            if key not in reference.get(day, {}) or key not in selected.get(day, {}):
                continue
            if row.baseline is not None:
                strength.setdefault(day, {})[key] = row
            predictions.append({"sample_id": engine.ids[i], "asset": row.asset, "peer": row.industry,
                                "decision_at": engine.clocks[engine.offsets[i]].isoformat(),
                                "fold_fit_at": engine.clocks[start].isoformat(), "unit": "return",
                                "base_ab": reference[day][key].baseline, "selected_ab": selected[day][key].baseline,
                                "base_ab_without_pre2021": native.get(day, {}).get(key, row._replace(baseline=None)).baseline})
        progress(stage="outer_fold", date=engine.days[start], settings=asdict(incumbent),
                 cumulative_fits=sum(engine.fits.values()))
    calendar = engine.days[outer[0]:]
    fit_pair = t3_common_ab.common(reference, selected)
    native_pair = t3_common_ab.common(native, reference)
    strength_pair = t3_common_ab.common(strength, selected)
    sides = (("selected_minus_fixed_ab", fit_pair), ("all_history_minus_post2020", native_pair),
             ("selected_minus_simple_peer_strength", strength_pair))
    evidence, paths = {}, {}
    for name, pair in sides:
        evidence[name], paths[name] = period_report(calendar, *pair)
    candidate, rounds = engine.select(len(engine.days), starts, t3_common_ab.compare)
    lower = (evidence["selected_minus_fixed_ab"]["block_bounds"].get("20", {})
             .get("challenger_minus_reference", {}).get("lower_95pct_one_sided_familywise_bps"))
    chosen = candidate if lower is not None and lower > 0 else BASE
    return chosen, candidate, rounds, folds, evidence, paths, predictions


def refit(directory, engine, chosen, key, input_version, meter):
    all_rows = engine.training_rows(len(engine.days), False)
    cutoff = methods._utc(previous.CUTOFF, cutoff=True)
    if not len(all_rows) or engine.maturity[all_rows].max() >= cutoff.timestamp():
        raise ValueError("Final T3 training has absent or immature outcomes")
    receipt = {
        "design": key, "delivery": input_version, "content": engine.content, "cutoff_exclusive": previous.CUTOFF,
        "settings": asdict(chosen), "train_rows": int(len(all_rows)),
        "first_decision": engine.days[engine.offsets[all_rows[0]]],
        "last_decision": engine.days[engine.offsets[all_rows[-1]]],
        "last_label_available": cutoff.fromtimestamp(float(engine.maturity[all_rows].max()), cutoff.tzinfo).isoformat(),
        "training_ids_sha256": storage.digest([engine.ids[i] for i in all_rows]),
    }

    def publish(staging):
        hashes = {}
        for head in methods.DEFAULT_PAIR:
            model, width = engine.fit(head, chosen, len(engine.days), all_rows)
            path = staging / (head + ".joblib")
            joblib.dump(model, path, compress=3)
            hashes[head] = storage.file_hash(path)
        storage.write(staging / "receipt.json", {**receipt, "model_sha256": hashes, "feature_count": width,
                                                 "resources": meter.snapshot()})

    new = storage.publish(directory, publish)
    verified = storage.read(directory / "receipt.json")
    if any(verified[k] != v for k, v in receipt.items()):
        raise ValueError("Final fit receipt does not match the selected configuration")
    for name, digest in verified["model_sha256"].items():
        path = safe_child(directory, name + ".joblib")
        if storage.file_hash(path) != digest:
            raise ValueError("Frozen model checksum failed")
        model = joblib.load(path)
        if not np.isfinite(model.predict(engine.x[all_rows[-3:], :verified["feature_count"]])).all():
            raise ValueError("Frozen model could not produce a finite score")
    return verified, int(new) * len(methods.DEFAULT_PAIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = storage.read(safe_child(root, "config", "project.json"))
    cutoff = config["development_end_exclusive"]
    if cutoff != previous.CUTOFF or cutoff != data.HARD_STOP:
        raise ValueError("T3 development cutoff differs from the bound prediction runs")
    layout = Layout.from_config(root, config)
    inventory = t3_expanded_input.inventory(layout.data, cutoff)
    protocol = {
        "target": "T3", "cutoff_exclusive": cutoff, "existing_versions": previous.SOURCES,
        "evaluation": "prior unsmoothed equal A/B, same date-stock-peer, one equal-weight slot/peer",
        "cost": {"type": "five staggered historical bar sleeves, own t-5 same-peer replacement",
                 "round_trip_bps": previous.ROUND_TRIP_BPS},
        "blocks": {"sessions": BLOCK, "first_outer_not_before": FIRST_OUTER,
                   "inner_sessions": INNER_SESSIONS, "min_inner_paired": 40, "purge_last_sessions": 5},
        "fit": {"fixed_comparator": asdict(BASE), "base_estimators": {n: methods.PARAMS[n] for n in methods.DEFAULT_PAIR},
                "rounds": PASSES, "round_acceptance": "positive high-cost net in both chronological halves",
                "refit_gate": "20-session one-sided 95% lower bound of outer selection policy vs fixed A/B above zero",
                "training_scope": "all permitted finite-feature rows with known matured label; "
                                  "positive weight for every row; pre-2021 ablation is diagnostic"},
        "classification": "revised_exposed_development_historical_bar_proxy",
    }
    spec = {"protocol": protocol, "inventory": inventory, "sklearn": sklearn.__version__, "numpy": np.__version__,
            "implementation": {module.__name__: storage.file_hash(module.__file__) for module in
                               (data, methods, t3_challenger, t3_common_ab, t3_expanded_input,
                                t3_industry_features, previous)},
            "runner": storage.file_hash(__file__)}
    key = storage.digest(spec)
    training, results, analysis = (layout.path(role, "development", "t3", NAME, key)
                                   for role in ("training", "results", "analysis"))
    report_path = safe_child(analysis, "report.json")
    if report_path.is_file() and not args.versions_only:
        report = storage.read(report_path)
        if report["design"] != key or any(storage.file_hash(Path(p)) != h for p, h in report["file_hashes"].items()):
            raise ValueError("Published T3 report failed integrity checks")
        progress(stage="verified_existing", report=str(report_path))
        return
    meter = JobMeter()
    with study.track(layout.scope("training", "development"), "fit", spec) as trial, threadpool_limits(limits=1):
        registration = safe_child(training, "design.json")
        if not registration.is_file():
            storage.atomic_write(registration, spec)
        if storage.digest(storage.read(registration)) != key:
            raise ValueError("Invalid T3 research registration")
        progress(stage="registered", identity=key, cutoff=cutoff)
        expanded, delivery = t3_expanded_input.load(layout.data, cutoff, expected_inventory=inventory)
        version_path = safe_child(analysis, "versions.json")
        versions_dir = safe_child(results, "versions")
        if not version_path.is_file():
            evidence, daily, added = evaluate_versions(layout, expanded)

            def publish(staging):
                for name, path in (("common", daily), ("coverage", added)):
                    storage.write_lines(staging / (name + ".jsonl"), path)

            storage.publish(versions_dir, publish)
            storage.atomic_write(version_path, {"design": key, "delivery": delivery["delivery_id"], **evidence,
                                               "file_hashes": {str(p): storage.file_hash(p) for p in
                                                               (versions_dir / "common.jsonl", versions_dir / "coverage.jsonl")}})
        versions = storage.read(version_path)
        if (versions["design"] != key or versions["delivery"] != delivery["delivery_id"] or
                any(storage.file_hash(Path(p)) != h for p, h in versions["file_hashes"].items())):
            raise ValueError("T3 version comparison receipt failed integrity verification")
        progress(stage="versions_compared", report=str(version_path), **versions["common"]["net_bps"])
        if args.versions_only:
            trial.result = {"status": "versions_compared", "report": str(version_path)}
            return
        engine = WalkForward(project(expanded, cutoff))
        del expanded
        performance = engine.preflight(meter)
        storage.atomic_write(safe_child(training, "preflight.json"), performance)
        progress(stage="preflight", rows=engine.coverage, resources=performance["resources"])
        chosen, candidate, rounds, folds, evidence, paths, predictions = score_outer(engine)
        selection = safe_child(training, "selection.json")
        storage.atomic_write(selection, {"candidate": asdict(candidate), "frozen": asdict(chosen),
                                         "terminal_rounds": rounds, "folds": folds, "evidence": evidence})
        progress(stage="configuration_frozen", settings=asdict(chosen), candidate=asdict(candidate))
        final_path = safe_child(training, "final")
        receipt, final_fits = refit(final_path, engine, chosen, key, delivery["delivery_id"], meter)
        evaluation_path = safe_child(results, "evaluation")

        def publish(staging):
            storage.write_lines(staging / "oof.jsonl", predictions)
            for name, path in paths.items():
                storage.write_lines(staging / (name + ".jsonl"), path)

        storage.publish(evaluation_path, publish)
        tracked_files = (version_path, selection, final_path / "receipt.json",
                         *(final_path / (head + ".joblib") for head in methods.DEFAULT_PAIR),
                         evaluation_path / "oof.jsonl", *(evaluation_path / (name + ".jsonl") for name in paths))
        storage.atomic_write(report_path, {"design": key, "trial": trial.key, "protocol": protocol,
                                          "delivery": delivery, "coverage": engine.coverage,
                                          "versions": str(version_path), "preflight": performance,
                                          "selection": str(selection), "evaluation": evidence,
                                          "model_receipt": str(final_path / "receipt.json"),
                                          "final": receipt, "final_fits": final_fits,
                                          "head_fits_including_final": dict(engine.fits),
                                          "fit_seconds_by_head": dict(engine.measurements), "resources": meter.snapshot(),
                                          "file_hashes": {str(p): storage.file_hash(p) for p in tracked_files}})
        trial.result = {"status": "complete", "report": str(report_path), "final_train_rows": receipt["train_rows"]}
    progress(stage="complete", report=str(report_path))


if __name__ == "__main__":
    main()
