"""Fixed T4 decisions and read-only, date-bounded development controls."""
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
import gzip
import json
from math import isfinite
from pathlib import Path

from . import methods, pipeline, storage
from . import t4_research as archived
from . import t4_research_replay as replay
from .layout import safe_child


PRIOR_127 = "6673fb81fb0777c34c5fccbb37712b52dc72194c8bdee85c825ec7b450c9e355"
PRIOR_127_DESIGN = "execution-timing-sector-v1"
REFERENCE_DATES = ("2020-02-19", "2025-11-14")
NAMES = ("immediate", "wait_10m", "deadline", "capacity", "frozen_108", "legacy_10m")
_ARCHIVED_BASELINES = ("immediate", "wait_10m", "capacity", "frozen_108")


def _check_day(day):
    if date.fromisoformat(day).isoformat() != day or day >= methods.HARD_CUTOFF:
        raise ValueError("T4 baseline session outside the development boundary")


def _plan_key(plan):
    return plan.asset, plan.side, str(plan.quantity)


@lru_cache(maxsize=1)
def _legacy_index():
    """Open metadata only and verify the original ten-share OOF dependency."""
    name = archived.OLD_RUNS["legacy_two_action"]
    folder = pipeline.LAYOUT.path("analysis", "development", "t4", name)
    manifest = pipeline._verified_manifest(folder, ("report.json",))
    old = storage.read(folder / "report.json")
    spec = old["spec"]
    protocol = spec["protocol"]
    execution = protocol["execution"]
    if (manifest["design"] != name or old["registered_fit"] != name or
            spec["delivery_id"] != archived.DELIVERY or spec["cutoff"] != methods.HARD_CUTOFF or
            (old["first_decision_session"], old["last_decision_session"]) != REFERENCE_DATES or
            old["evidence_mode"] != "historical_bar_proxy" or old["independent_test_evidence"] or
            execution["quantity"] != 10 or execution["fixed_delay_minutes"] != 10 or
            protocol["zero_prediction"] != "immediate"):
        raise ValueError("T4 legacy baseline archive is incompatible with the registered replay")
    method, = protocol["catalog"]["methods"]
    store = pipeline.LAYOUT.path("training", "development", "t4", "models", "runs")
    indexed = {}
    for side, locator in old["walk_forward_runs"].items():
        run = safe_child(store, Path(locator).name)
        if run != Path(locator):
            raise ValueError("T4 legacy OOF archive points outside the registered run store")
        plan = storage.read(run / "manifest.json")
        folders = tuple(safe_child(run, method, f"fold-{fold:05d}") for fold in range(plan["fold_count"]))
        receipts = tuple(storage.read(safe_child(folder, "receipt.json")) for folder in folders)
        starts = tuple(methods._utc(receipt["validation_start"]).date().isoformat() for receipt in receipts)
        if not starts or tuple(sorted(set(starts))) != starts or not (
                REFERENCE_DATES[0] <= starts[0] <= starts[-1] <= REFERENCE_DATES[1]):
            raise ValueError("T4 legacy OOF fold dates are outside the registered development archive")
        indexed[side] = (run.name, method, starts, folders, receipts)
    return indexed


@lru_cache(maxsize=2)
def _legacy_fold(side, fold):
    run, method, starts, folders, receipts = _legacy_index()[side]
    if not receipts[fold]["fit_count"]:
        return {}
    store = pipeline.LAYOUT.path("results", "development", "t4", "models")
    receipt, path = methods._read_fold(folders[fold], run, method, fold, result_store=store)
    if receipt != receipts[fold]:
        raise ValueError("T4 legacy OOF receipt changed after indexing")
    after_last = (date.fromisoformat(REFERENCE_DATES[1]) + timedelta(days=1)).isoformat()
    end = starts[fold + 1] if fold + 1 < len(starts) else after_last
    actions = {}
    for row in methods._read_rows(path):
        clock = methods._utc(row["decision_at"])
        session = clock.date().isoformat()
        prediction = row["prediction"]
        if not starts[fold] <= session < end or row["fold"] != fold:
            raise ValueError("T4 legacy forecast is outside its verified forward fold")
        if prediction is None:
            continue
        if not isfinite(prediction):
            raise ValueError("T4 legacy archive contains a non-finite prediction")
        sample = f"T4|{row['asset']}|{clock.isoformat()}|{side}"
        if row["sample_id"] != sample or row["target"] != "T4":
            raise ValueError("T4 legacy prediction is not for the registered order")
        # The new plan starts sixty minutes after the open. Exact UTC/sample matches
        # below exclude all other half-hour reviews and never borrow a later score.
        if sample in actions:
            raise ValueError("Duplicate T4 legacy prediction for the same order minute")
        actions[sample] = prediction >= 0
    return actions


def _legacy_day(day):
    resolved = {}
    for side, (_, _, starts, _, _) in _legacy_index().items():
        fold = bisect_right(starts, day) - 1
        resolved[side] = _legacy_fold(side, fold) if fold >= 0 else {}
    return resolved


@dataclass
class DayBaselines:
    day: str
    engineering: bool
    frozen: dict
    legacy: dict

    def _choices(self, plan):
        if plan.day != self.day:
            raise ValueError("T4 baseline cannot use predictions from another session")
        frozen = self.frozen.get(_plan_key(plan))
        if frozen is not None and not 0 <= frozen < len(plan.schedule):
            raise ValueError("Frozen 108 chose a minute outside the current plan")
        legacy = None
        if plan.quantity == 10:
            at = methods._utc(plan.first_at).isoformat()
            sample = f"T4|{plan.asset}|{at}|{plan.side}"
            legacy = self.legacy.get(plan.side, {}).get(sample)
        return frozen, legacy

    def choices(self, plan):
        frozen, legacy = self._choices(plan)
        last = len(plan.schedule) - 1
        wait = min(10, last)
        actions = {"immediate": replay.trace(plan, fixed=0),
                   "wait_10m": replay.trace(plan, fixed=wait),
                   "deadline": replay.trace(plan, fixed=last),
                   "capacity": replay.trace(plan)}
        if frozen is not None:
            actions["frozen_108"] = replay.trace(plan, fixed=frozen)
        if legacy is not None:
            actions["legacy_10m"] = replay.trace(plan, fixed=0 if legacy else wait)
        return actions

    def availability(self, plan):
        frozen, legacy = self._choices(plan)
        if self.engineering:
            return dict.fromkeys(("frozen_108", "legacy_10m"), "development_archive_not_used")
        old_status = "unsupported_quantity" if plan.quantity != 10 else "no_matching_fitted_oof"
        return {"frozen_108": "available" if frozen is not None else "no_archived_plan_action",
                "legacy_10m": "available" if legacy is not None else old_status}


def for_day(day, engineering=False):
    """Load archived actions for a session only after the run is registered."""
    _check_day(day)
    if engineering or not REFERENCE_DATES[0] <= day <= REFERENCE_DATES[1]:
        return DayBaselines(day, engineering, {}, {})
    return DayBaselines(day, False, archived._frozen_starts(day, "full"), _legacy_day(day))


@dataclass
class PriorDayAudit:
    day: str
    expected_plans: int
    remaining: dict
    baseline_pairs: int = 0

    def compare(self, row):
        key = row["asset"], row["side"], row["quantity"]
        if key not in self.remaining:
            raise ValueError(f"T4 order missing from the 127 comparison roster on {self.day}")
        expected = self.remaining.pop(key)
        for name in _ARCHIVED_BASELINES:
            previous = expected.get(name)
            current = row["policies"].get(name)
            if previous is None and current is None:
                continue
            if previous is None or current is None or any(
                    field not in current[part] or current[part][field] != value
                    for part, fields in previous.items()
                    for field, value in fields.items()):
                raise ValueError(f"T4 baseline {name} differs from job 127 on {self.day}")
            self.baseline_pairs += 1

    def finish(self, trade_plans):
        if self.remaining or trade_plans != self.expected_plans:
            raise ValueError(f"T4 trade plan coverage differs from job 127 on {self.day}")
        return {"reference_127_plans": trade_plans, "reference_127_baseline_pairs": self.baseline_pairs}


def reference_127(day, engineering=False):
    """Load and verify a single day from job 127 for a bounded replay audit."""
    _check_day(day)
    if engineering or not REFERENCE_DATES[0] <= day <= REFERENCE_DATES[1]:
        return None
    folder = pipeline.LAYOUT.path("results", "development", "t4", PRIOR_127_DESIGN, PRIOR_127, "days", day)
    manifest = archived._verify(folder, ("paths.jsonl.gz", "coverage.json"))
    if manifest["day"] != day:
        raise ValueError("T4 job 127 ledger date mismatch")
    coverage = storage.read(folder / "coverage.json")
    reference = {}
    with gzip.open(folder / "paths.jsonl.gz", "rb") as rows:
        for row in map(json.loads, rows):
            key = row["asset"], row["side"], row["quantity"]
            if key in reference:
                raise ValueError("Duplicate T4 job 127 order identity")
            reference[key] = {name: row["policies"][name] for name in _ARCHIVED_BASELINES
                              if name in row["policies"]}
    if len(reference) != coverage["trade_plans"]:
        raise ValueError("T4 job 127 ledger does not reconcile to its coverage receipt")
    return PriorDayAudit(day, coverage["trade_plans"], reference)
