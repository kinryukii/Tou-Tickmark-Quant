"""Paired T4 sector summaries on shared trading sessions and execution evidence."""
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import json

import numpy as np

from . import storage
from . import t4_research as old
from . import t4_research_score as score

COMPARISONS = (
    ("wait_10m", "immediate"),
    ("ridge_delta", "ridge_paths"),
    ("mars", "ridge_delta"),
    ("mars_sector_bias", "mars"),
    ("mars_sector", "mars_sector_bias"),
    ("mars_sector", "mars"),
    ("mars_sector", "immediate"),
    ("mars_sector", "wait_10m"),
    ("mars_sector", "capacity"),
    ("mars_sector", "frozen_108"),
    ("tcn", "sequence_linear"),
)


def _policies(stage):
    return COMPARISONS[:1] if stage == "baseline" else COMPARISONS


def _group_fields(key):
    stage, scope, scenario, side, quantity = key
    return dict(stage=stage, sector=scope, scenario=scenario, side=side, quantity=quantity)


class _Coverage:
    def __init__(self):
        self.plans = 0
        self.sessions = set()
        self.assets = set()
        self.arms = defaultdict(Counter)

    def add(self, day, asset, entries, values, comparison):
        self.plans += 1
        self.sessions.add(day)
        self.assets.add(asset)
        for name, base in comparison:
            if name not in entries or base not in entries:
                continue
            left, right = entries[name]["action"], entries[base]["action"]
            a, b = values[name], values[base]
            item = self.arms[(name, base)]
            item["plans_with_both_actions"] += 1
            if left["fallback_at"] is None and right["fallback_at"] is None:
                item["no_fallback"] += 1
            changed = left["start"] != right["start"]
            item["changed_start"] += changed
            joint = a[0] is not None and a[2] is not None and b[0] is not None and b[2] is not None
            item["joint_cost_and_fill_evidence"] += joint
            item["changed_and_joint_evidence"] += joint and changed

    def summary(self, key):
        return {**_group_fields(key), "plans": self.plans, "distinct_sessions": len(self.sessions),
                "distinct_assets": len(self.assets),
                "comparisons": [{"challenger": n, "baseline": b, **v}
                                for (n, b), v in sorted(self.arms.items())]}


def evaluate(days, ledgers, warmup):
    """Keep an entire simultaneous-test family, one execution stratum at a time."""
    audit = Counter()
    for folder in ledgers:
        old._verify(folder, ("paths.jsonl.gz", "coverage.json"))
        audit.update(storage.read(folder / "coverage.json"))
    merged = {"coverage": [], "absolute": [], "paired": [], "subsets": []}
    scored = set()
    for scenario in score.SCENARIOS:
        for side in ("buy", "sell"):
            for quantity in ("10", "1000"):
                values, observed = _evaluate_stratum(days, ledgers, warmup, scenario, side, quantity)
                for key, records in values.items():
                    merged[key].extend(records)
                scored.update(observed)
    return {
        "weighted_oof_sessions": len(scored), **merged, "audit": dict(audit),
        "bootstrap": {"days": score.BLOCK_DAYS, "replicates": score.DRAWS,
                      "confidence": score.CONFIDENCE,
                      "simultaneous_family": "all supported OOF sectors and pairings within each scenario, side, and order size"},
    }


def _evaluate_stratum(days, ledgers, warmup, scenario, side, quantity):
    absolute, paired = {}, {}
    coverage = {}
    revised = {}
    oof = set()
    for index, (day, folder) in enumerate(zip(days, ledgers, strict=True)):
        with closing(gzip.open(folder / "paths.jsonl.gz", "rb")) as records:
            for line in records:
                row = json.loads(line)
                if row["side"] != side or row["quantity"] != quantity:
                    continue
                entries = row["policies"]
                stages = ("baseline", "oof") if index >= warmup else ("baseline",)
                if index >= warmup and any(entries.get(name, {}).get("action", {}).get("reason")
                                           in ("model_trigger", "deadline_attempt")
                                           for name in ("ridge_delta", "mars", "mars_sector")):
                    oof.add(day)
                for stage in stages:
                    comparison = _policies(stage)
                    display = sorted({name for pair in comparison for name in pair} & entries.keys())
                    values = {name: score._values(entries[name][scenario]) for name in display}
                    for sector in ("all", row["sector"]):
                        key = stage, sector, scenario, row["side"], row["quantity"]
                        if key not in coverage:
                            coverage[key] = _Coverage()
                        coverage[key].add(day, row["asset"], entries, values, comparison)
                        for name in display:
                            at = key, name
                            if at not in absolute:
                                absolute[at] = score._Absolute()
                            entry = entries[name]
                            absolute[at].add(day, entry["action"], entry[scenario], values[name])
                        for name, baseline in comparison:
                            if name not in values or baseline not in values:
                                continue
                            at = key, name, baseline
                            if at not in paired:
                                paired[at] = score._Pair()
                            paired[at].add(day, values[name], values[baseline])
                            a = entries[name]["action"]
                            b = entries[baseline]["action"]
                            matched = a["fallback_at"] is None and b["fallback_at"] is None
                            changed = a["start"] != b["start"]
                            if stage == "oof" and matched and (name, baseline) == ("tcn", "sequence_linear"):
                                scope = at, "both_predict"
                                if scope not in revised:
                                    revised[scope] = score._Pair()
                                revised[scope].add(day, values[name], values[baseline])
                            if stage == "oof" and changed:
                                scope = at, "changed_start"
                                if scope not in revised:
                                    revised[scope] = score._Pair()
                                revised[scope].add(day, values[name], values[baseline])
    day_index = {day: i for i, day in enumerate(days)}
    draws = score._blocks(days)
    comparisons = []
    families = defaultdict(dict)
    for (key, name, baseline), evidence in sorted(paired.items()):
        result, inference = score._pair_result(evidence, day_index, draws)
        row = {**_group_fields(key), "challenger": name, "baseline": baseline, **result}
        comparisons.append(row)
        stage, _, scenario, side, quantity = key
        if stage == "oof":
            for metric, errors in inference.items():
                families[(scenario, side, quantity)][(key, name, baseline, metric)] = errors
    simultaneous = _simultaneous(families)
    for row in comparisons:
        if row["stage"] != "oof":
            continue
        key = tuple(row[field] for field in ("stage", "sector", "scenario", "side", "quantity"))
        corrected = {}
        for metric in ("joint_cost_saving_bps", "joint_fill_fraction_change"):
            margin = simultaneous.get((key, row["challenger"], row["baseline"], metric))
            estimate = row[metric]
            if margin is not None and estimate is not None:
                corrected[metric] = dict(lower=estimate - margin, upper=estimate + margin)
        cost = row["joint_cost_saving_bps"]
        fill = row["joint_fill_fraction_change"]
        row["point_estimate_pass"] = bool(cost is not None and fill is not None and cost >= 1 and fill >= -.005)
        row["simultaneous_intervals"] = corrected
        row["simultaneous_pass"] = bool(len(corrected) == 2 and
                                         corrected["joint_cost_saving_bps"]["lower"] >= 1 and
                                         corrected["joint_fill_fraction_change"]["lower"] >= -.005)
    subsets = []
    for ((key, name, baseline), subset), evidence in sorted(revised.items()):
        result, _ = score._pair_result(evidence, day_index, draws)
        subsets.append({**_group_fields(key), "challenger": name, "baseline": baseline,
                        "subset": subset, **result})
    return {
        "coverage": [v.summary(k) for k, v in sorted(coverage.items())],
        "absolute": [{**_group_fields(k), "policy": n, **absolute.pop((k, n)).summary()}
                     for k, n in sorted(absolute)],
        "paired": comparisons, "subsets": subsets,
    }, oof


def _simultaneous(families):
    margins = {}
    for members in families.values():
        for metric in ("joint_cost_saving_bps", "joint_fill_fraction_change"):
            selected = {k: v for k, v in members.items() if k[-1] == metric}
            if not selected:
                continue
            errors = np.asarray(list(selected.values()))
            complete = np.isfinite(errors).all(axis=0)
            if complete.sum() < score.MIN_VALID_DRAWS:
                continue
            margin = float(np.quantile(np.abs(errors[:, complete]).max(axis=0), score.CONFIDENCE))
            margins.update(dict.fromkeys(selected, margin))
    return margins
