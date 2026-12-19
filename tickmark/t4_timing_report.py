"""Development evaluation for the matched T4 information and timing policies."""
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
from itertools import accumulate
import json

import numpy as np

from . import storage
from . import t4_research as archived
from . import t4_research_score as score


SIMPLE_RULES = ("immediate", "wait_10m", "deadline", "capacity")
BASELINES = (*SIMPLE_RULES, "frozen_108", "legacy_10m")
FIXED_COMPARISONS = tuple((name, "immediate") for name in BASELINES[1:])
COMPARISONS = (
    *FIXED_COMPARISONS,
    ("b_mars", "a_mars"),
    ("b_mars", "simple_frozen"),
    ("b_mars", "wait_matched"),
    *(("b_mars", name) for name in BASELINES),
    ("a_mars", "a_ridge"),
    ("b_mars", "b_ridge"),
    ("b_ridge", "a_ridge"),
    ("b_price_mars", "a_mars"),
    ("b_volume_mars", "a_mars"),
    ("b_mars", "b_price_mars"),
    ("b_mars", "b_volume_mars"),
    ("b_mars_capacity", "a_mars_capacity"),
    ("a_mars", "a_mars_capacity"),
    ("b_mars", "b_mars_capacity"),
    ("b_mars_dual", "a_mars_dual"),
    ("a_mars", "a_mars_dual"),
    ("b_mars", "b_mars_dual"),
    ("b_mars", "b_mars_rolling"),
    ("a_mars", "a_mars_rolling"),
    ("b_mars_rolling", "a_mars_rolling"),
)
STRATA = (("buy", "10"), ("sell", "10"), ("buy", "1000"), ("sell", "1000"))
ENDPOINTS = ("joint_cost_saving_bps", "joint_fill_fraction_change")
COST_PARTS = ("pre_start_bps", "post_start_bps", "unfilled_opportunity_bps")
PRIMARY = ("b_mars", "a_mars")
FROZEN_SIMPLE = ("b_mars", "simple_frozen")
MATCHED_WAIT = ("b_mars", "wait_matched")
WAIT_MATCH_SPEC = {
    "seed": 47, "relative_order_size_cutoffs": (0.1, 1.0, 10.0),
    "strata": ("side", "historical_relative_size_bin", "available_minutes"),
    "history": "strictly earlier completed OOF sessions",
    "fallback": "history-only capacity rule when no supported wait distribution exists",
}
FROZEN_SIMPLE_SPEC = {
    "candidates": SIMPLE_RULES, "initial": SIMPLE_RULES[0],
    "selection": "earlier OOF folds, common cost and fill support, equal session weights",
    "criterion": "minimum base cost subject to fill no more than 0.005 below immediate",
    "tie": "listed rule order", "stress": "reuse the base selection",
}


class WaitMatch:
    """Accumulate earlier OOF starts as bounded, ordered-session histograms."""

    def __init__(self):
        self._current_day = None
        self._history = defaultdict(Counter)
        self._today = defaultdict(Counter)
        self._distribution = {}

    def _advance(self, day):
        if self._current_day is not None and day < self._current_day:
            raise ValueError("T4 wait matching requires chronological sessions")
        if day != self._current_day:
            for group, counts in self._today.items():
                self._history[group].update(counts)
            self._today.clear()
            self._distribution.clear()
            self._current_day = day

    @staticmethod
    def _group(side, relative_size, deadline):
        ratio = float("nan") if relative_size is None else float(relative_size)
        ratio_bin = None if np.isnan(ratio) else bisect_right(WAIT_MATCH_SPEC["relative_order_size_cutoffs"], ratio)
        return side, ratio_bin, int(deadline)

    def observe(self, day, side, relative_size, deadline, start):
        self._advance(day)
        if not 0 <= start <= deadline or int(start) != start:
            raise ValueError("T4 historical waiting time is outside its order window")
        self._today[self._group(side, relative_size, deadline)][int(start)] += 1

    def choose(self, day, asset, side, relative_size, deadline, capacity_start, *, quantity=None):
        self._advance(day)
        group = self._group(side, relative_size, deadline)
        if group not in self._history:
            return dict(start=int(capacity_start), reason="wait_match_no_earlier_support", fallback_at=0)
        if group not in self._distribution:
            starts, counts = zip(*sorted(self._history[group].items()), strict=True)
            self._distribution[group] = starts, tuple(accumulate(counts))
        starts, cumulative = self._distribution[group]
        key = storage.encode((WAIT_MATCH_SPEC["seed"], day, asset, side, quantity, group))
        # An integer draw makes the sampled minute independent of the order in which plans are read.
        draw = int.from_bytes(sha256(key).digest(), "big") % cumulative[-1]
        return dict(start=starts[bisect_right(cumulative, draw)],
                    reason="wait_matched_earlier_oof", fallback_at=None)


class _SimpleSelection:
    def __init__(self):
        self.history = _SimpleMeans()

    def choose(self):
        if not self.history.days:
            return SIMPLE_RULES[0]
        feasible = [name for name in SIMPLE_RULES if self.history.fills[name] >= -.005 * self.history.days]
        return min(feasible, key=self.history.costs.__getitem__)

    def add(self, daily):
        if not daily.rows:
            return
        self.history.days += 1
        for name in SIMPLE_RULES:
            self.history.costs[name] += daily.costs[name] / daily.rows
            self.history.fills[name] += daily.fills[name] / daily.rows


class _SimpleMeans:
    def __init__(self):
        self.rows = 0
        self.days = 0
        self.costs = Counter()
        self.fills = Counter()

    def add(self, values):
        if not all(values[name][0] is not None and values[name][2] is not None for name in SIMPLE_RULES):
            return
        self.rows += 1
        base_cost, _, base_fill, _ = values[SIMPLE_RULES[0]]
        for name in SIMPLE_RULES:
            cost, _, fill, _ = values[name]
            self.costs[name] += cost - base_cost
            self.fills[name] += fill - base_fill


class _Group:
    def __init__(self, comparisons=COMPARISONS):
        self.comparisons = comparisons
        self.absolute = defaultdict(score._Absolute)
        self.paired = defaultdict(score._Pair)
        self.coverage = defaultdict(set)
        self.counts = Counter()
        self.actions = defaultdict(Counter)
        self.fallbacks = defaultdict(Counter)
        self.gaps = defaultdict(Counter)
        self.cost_parts = defaultdict(lambda: defaultdict(score._Means))
        self.plan_evidence = defaultdict(Counter)
        self.baseline_availability = defaultdict(Counter)

    def record(self, day, row, scenario, stage, simple):
        entries = row["policies"]
        allowed = BASELINES if stage == "baseline" else tuple(entries)
        entries = {name: entries[name] for name in allowed if name in entries}
        if simple is not None:
            entries["simple_frozen"] = entries[simple]
        values = {name: score._values(entry[scenario]) for name, entry in entries.items()}
        self.counts["all_plans"] += 1
        self.coverage["all_assets"].add(row["asset"])
        self.coverage["all_sessions"].add(day)
        for kind in ("reference_evidence", "terminal_evidence"):
            seen = row.get(kind)
            state = "unknown" if seen is None else "present" if seen else "missing"
            self.plan_evidence[kind][state] += 1
        for name, state in row.get("baseline_availability", {}).items():
            self.baseline_availability[name][state] += 1
        for name, entry in entries.items():
            action, outcome = entry["action"], entry[scenario]
            self.absolute[name].add(day, action, outcome, values[name])
            self.gaps[name][("cost", outcome["cost_reason"])] += 1
            self.gaps[name][("fill", outcome["fill_reason"])] += 1
            parts = [outcome.get(field) for field in COST_PARTS]
            if all(value is not None for value in parts):
                for field, value in zip(COST_PARTS, parts, strict=True):
                    self.cost_parts[name][day].add(field, value)
            start = action["start"]
            period = ("deadline" if start == row["deadline"] else
                      "within_ten_minutes" if start <= 10 else "after_ten_minutes")
            self.actions[name][period] += 1
            if action["fallback_at"] is not None:
                reason = action.get("fallback_reason") or (action["reason"] if name == "wait_matched" else
                                                            "missing_features_or_score")
                self.fallbacks[name][reason] += 1
        comparisons = FIXED_COMPARISONS if stage == "baseline" else self.comparisons
        for pair in comparisons:
            name, baseline = pair
            if name not in values or baseline not in values:
                continue
            left, right = values[name], values[baseline]
            self.paired[(pair, "all_with_both_actions")].add(day, left, right)
            changed = entries[name]["action"]["start"] != entries[baseline]["action"]["start"]
            if changed:
                self.paired[(pair, "changed_start")].add(day, left, right)
            both = all(left[i] is not None and right[i] is not None for i in (0, 2))
            legacy = row.get("legacy_input_supported_at_v_start")
            if name == "v_mars" and legacy is not None:
                scope = "legacy_inputs_supported" if legacy else "legacy_inputs_missing"
                self.paired[(pair, scope)].add(day, left, right)
                if both:
                    self.coverage[pair, scope, "assets"].add(row["asset"])
            matched = baseline == "wait_matched" and entries[baseline]["action"]["fallback_at"] is None
            if matched:
                self.paired[(pair, "matched_wait_supported")].add(day, left, right)
            if both:
                subsets = ("common", "changed" if changed else None, "matched" if matched else None)
                for subset in filter(None, subsets):
                    self.coverage[pair, subset, "assets"].add(row["asset"])
                    self.coverage[pair, subset, "sessions"].add(day)
        return values

    def summarize(self, days, scenario, side, quantity, stage):
        day_index = {day: idx for idx, day in enumerate(days)}
        draws = score._blocks(days)
        keys = dict(scenario=scenario, side=side, quantity=quantity, stage=stage)
        pairs = []
        inference = {}
        for (pair, subset), data in sorted(self.paired.items()):
            result, errors = score._pair_result(data, day_index, draws)
            name, baseline = pair
            scope = {"all_with_both_actions": "common", "changed_start": "changed",
                     "matched_wait_supported": "matched"}.get(subset, subset)
            pairs.append({
                **keys, "challenger": name, "baseline": baseline, "subset": subset,
                "all_plans": self.counts["all_plans"],
                "all_distinct_assets": len(self.coverage["all_assets"]),
                "all_distinct_sessions": len(self.coverage["all_sessions"]),
                "joint_distinct_assets": len(self.coverage[pair, scope, "assets"]),
                "joint_distinct_sessions": result["support"][ENDPOINTS[0]]["sessions"],
                **result,
            })
            if subset == "all_with_both_actions":
                inference[pair] = errors
        absolute = [
            {**keys, "policy": name, **stats.summary(), "start_times": dict(self.actions[name]),
             "fallback_reasons": dict(self.fallbacks[name]),
             "cost_breakdown": self._components(name),
             "evidence_reasons": {head: {reason: count for (kind, reason), count in self.gaps[name].items()
                                        if kind == head} for head in ("cost", "fill")}}
            for name, stats in sorted(self.absolute.items())
        ]
        coverage = {**keys, "all_plans": self.counts["all_plans"],
                    "all_distinct_assets": len(self.coverage["all_assets"]),
                    "all_distinct_sessions": len(self.coverage["all_sessions"]),
                    "plan_evidence": {kind: dict(counts) for kind, counts in self.plan_evidence.items()},
                    "baseline_availability": {name: dict(counts)
                                              for name, counts in self.baseline_availability.items()}}
        return absolute, pairs, inference, coverage

    def _components(self, name):
        sessions = self.cost_parts[name]
        if not sessions:
            return None
        means = {field: float(np.mean([stats.mean(field) for stats in sessions.values()]))
                 for field in COST_PARTS}
        return {**means, "scored_sessions": len(sessions),
                "scored_plans": sum(stats.counts[COST_PARTS[0]] for stats in sessions.values())}


def _stratum(days, ledgers, warmup, forward_sessions, side, quantity, comparisons, primary_pair):
    summaries = {(scenario, stage): _Group(comparisons) for scenario in score.SCENARIOS
                 for stage in ("baseline", "oof")}
    rules = {}
    selection = _SimpleSelection()
    for idx, (day, folder) in enumerate(zip(days, ledgers, strict=True)):
        oof = idx >= warmup
        if oof and (idx - warmup) % forward_sessions == 0:
            selected = selection.choose()
            rules[day] = selected
        daily = _SimpleMeans()
        with gzip.open(folder / "paths.jsonl.gz", "rb") as rows:
            for row in map(json.loads, rows):
                if (row["side"], row["quantity"]) != (side, quantity):
                    continue
                for scenario in score.SCENARIOS:
                    summaries[scenario, "baseline"].record(day, row, scenario, "baseline", None)
                    if oof:
                        values = summaries[scenario, "oof"].record(day, row, scenario, "oof", selected)
                        if scenario == "base":
                            daily.add(values)
        if oof:
            selection.add(daily)
    reports = {}
    for scenario in score.SCENARIOS:
        baseline = summaries[scenario, "baseline"].summarize(days, scenario, side, quantity, "baseline")
        oof = summaries[scenario, "oof"].summarize(days[warmup:], scenario, side, quantity, "oof")
        reports[scenario] = baseline[0] + oof[0], baseline[1] + oof[1], oof[2], (baseline[3], oof[3])
    return reports, rules, summaries["base", "oof"].coverage[primary_pair, "common", "sessions"]

def _simultaneous(rows, inference, pairing):
    # Use the same market-session draws for each order stratum. Split family alpha
    # across the two endpoints so bps and share fractions never mix in a maximum.
    confidence = 1 - (1 - score.CONFIDENCE) / len(ENDPOINTS)
    intervals = defaultdict(dict)
    for metric in ENDPOINTS:
        members = [inference.get(group, {}).get(pairing, {}).get(metric) for group in STRATA]
        if any(member is None for member in members):
            continue
        errors = np.asarray(members)
        complete = np.isfinite(errors).all(axis=0)
        if complete.sum() < score.MIN_VALID_DRAWS:
            continue
        margin = float(np.quantile(np.abs(errors[:, complete]).max(axis=0), confidence))
        for group, row in rows.items():
            estimate = row[metric]
            intervals[group][metric] = dict(lower=estimate - margin, upper=estimate + margin)
    return intervals


def _comparison_decisions(paired, inference, scenario, decision_pairs=None):
    indexed = {(row["side"], row["quantity"], (row["challenger"], row["baseline"])): row
               for row in paired if row["scenario"] == scenario and row["stage"] == "oof"
               and row["subset"] == "all_with_both_actions"}
    groups = {group: {"side": group[0], "quantity": group[1], "scenario": scenario} for group in STRATA}
    displayed = (((PRIMARY, "vs_clock"), (FROZEN_SIMPLE, "vs_frozen_simple"),
                  (MATCHED_WAIT, "vs_matched_wait")) if decision_pairs is None else
                 tuple((pair, "_vs_".join(pair)) for pair in decision_pairs))
    for pairing, field in displayed:
        rows = {group: indexed[(*group, pairing)] for group in STRATA if (*group, pairing) in indexed}
        intervals = _simultaneous(rows, inference, pairing)
        for group, decision in groups.items():
            row = rows.get(group)
            if row is None:
                decision[field] = None
                continue
            ci = dict(intervals.get(group, {}))
            passed = None if len(ci) != len(ENDPOINTS) else (
                ci[ENDPOINTS[0]]["lower"] >= 1 and ci[ENDPOINTS[1]]["lower"] >= -.005)
            decision[field] = {**row, "simultaneous_intervals": ci, "simultaneous_pass": passed}
    return list(groups.values())


def evaluate(days, ledgers, warmup, *, forward_sessions=20, comparisons=COMPARISONS,
             decision_pairs=None, primary_pair=PRIMARY, audit_members=("paths.jsonl.gz", "coverage.json")):
    """Reduce day ledgers one stratum at a time to bound the analysis working set."""
    days, ledgers = list(days), list(ledgers)
    if days != sorted(set(days)) or len(days) != len(ledgers) or not 0 <= warmup <= len(days):
        raise ValueError("T4 evaluation requires unique ordered sessions and one ledger per session")
    if not forward_sessions > 0:
        raise ValueError("T4 forward fold requires at least one session")
    audit = Counter()
    for day, folder in zip(days, ledgers, strict=True):
        state = archived._verify(folder, audit_members)
        if state["day"] != day:
            raise ValueError("T4 evaluation ledger session does not match its ordered input")
        audit.update(storage.read(folder / "coverage.json"))
    absolute, coverage = [], []
    pairs = {scenario: [] for scenario in score.SCENARIOS}
    inference = {scenario: {} for scenario in score.SCENARIOS}
    selections = {}
    weighted = set()
    for side, quantity in STRATA:
        group = side, quantity
        reports, selections[group], supported = _stratum(
            days, ledgers, warmup, forward_sessions, side, quantity, comparisons, primary_pair)
        weighted.update(supported)
        for scenario, (totals, pair_rows, errors, groups) in reports.items():
            absolute.extend(totals)
            if scenario == "base":
                coverage.extend(groups)
            pairs[scenario].extend(pair_rows)
            inference[scenario][group] = errors
    decisions = {scenario: _comparison_decisions(pairs[scenario], inference[scenario], scenario, decision_pairs)
                 for scenario in score.SCENARIOS}
    for scenario in score.SCENARIOS:
        for row in decisions[scenario]:
            row["frozen_simple_rules_by_fold"] = selections[row["side"], row["quantity"]]
    return {
        "decisions": decisions["base"], "stress_decisions": decisions["stress"],
        "oof_sessions": len(days[warmup:]), "weighted_oof_sessions": len(weighted),
        "absolute": absolute, "paired": pairs["base"] + pairs["stress"], "coverage": coverage,
        "audit": dict(audit), "simple_selection": FROZEN_SIMPLE_SPEC, "wait_matching": WAIT_MATCH_SPEC,
        "bootstrap": {"days": score.BLOCK_DAYS, "replicates": score.DRAWS, "confidence": score.CONFIDENCE,
                      "family": "shared date draws across four order types with two-endpoint correction"},
    }
