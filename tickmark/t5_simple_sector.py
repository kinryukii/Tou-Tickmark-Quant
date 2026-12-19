"""Extend a frozen sector panel on the final development session without replacing valid forecasts."""
import os
from datetime import timezone
from math import isfinite

from . import methods, storage, t1_anchor, t1_fit, t5_sector_oof as sector
from .layout import safe_child

ORIGIN = "2025-12-23"
DAY = "2025-12-31"
SECTOR_SCOPE_SHA256 = "6c4c9e5d026f96d09f21d5168e620514b742257232d8f349b05bc444143eea9a"
VERSION = "t5-final-sector-expanding-mean-20251223-v1"


def _binding(project, t12_plan, expected_run):
    names = os.environ.get("TICKMARK_T5_SUPPLEMENT_SECTORS", "").split()
    if storage.digest(names) != SECTOR_SCOPE_SHA256:
        raise ValueError("Set TICKMARK_T5_SUPPLEMENT_SECTORS to the frozen sector codes in order")
    parent = sector.binding(project, t12_plan)
    reference = parent["t1"]
    if (not expected_run or storage.digest(parent) != expected_run
            or parent["cutoff"] != sector.CUTOFF or not set(names).issubset(parent["sectors"])
            or reference["primary_forecast"]["method"] != t1_fit.PRIMARY):
        raise ValueError("Unexpected sector release")
    folder = project.path("results", "development", "t1", "models", "datasets", reference["dataset_id"])
    dataset = storage.read(safe_child(folder, "manifest.json"))
    digest = dataset.pop("sha256")
    if (storage.digest(dataset) != reference["dataset_id"]
            or methods._utc(dataset["cutoff"]) != methods._utc(sector.CUTOFF, cutoff=True)):
        raise ValueError("Wrong T1 dataset or cutoff")
    add = dict(version=VERSION, parent=expected_run, t12_plan=t12_plan,
               source_dataset=reference["dataset_id"], metadata_sha256=digest,
               forecast=reference["primary_forecast"]["id"], method=t1_fit.PRIMARY,
               t2_signal=parent["industry_signal_sha256"], sectors=names,
               cutoff=sector.CUTOFF, origin=ORIGIN, gap_day=DAY,
               scope="development", historical_proxy=True, new_fit=False,
               rule="Extend the expanding SPY mean using only labels mature strictly before the origin. "
                    "Use existing industry OOF at the same origin only when the parent has no active forecast.",
               module=storage.file_hash(__file__))
    return add, parent, safe_child(folder, "evaluation_inputs.jsonl")


def binding(project, t12_plan, expected_run):
    return _binding(project, t12_plan, expected_run)[0]


def _extend(calendar, history, previous):
    days = sorted(calendar)
    j = days.index(ORIGIN)
    if j + 5 >= len(days) or days[j+5] != DAY or DAY >= sector.CUTOFF:
        raise ValueError("Unexpected SPY horizon")
    at = calendar[ORIGIN][2]
    start = calendar[days[j+1]][0]
    end = calendar[DAY][1]
    if not at < start < end < sector.CUTOFF:
        raise ValueError("Invalid T5 bridge clock")
    query = dict(asset="SPY", decision_at=at, y=None)
    audit = dict(overlap=0, mature_labels=0, last_maturity=None,
                 decision_at=at, available_at=start, end_at=end)

    def stream():
        last = ""
        for row in history:
            if row["asset"] != "SPY":
                continue
            origin = sector.shared._clock(row["decision_at"])
            if not last < origin < at:
                raise ValueError("Unexpected SPY training chronology")
            last = origin
            item = dict(decision_at=origin, asset="SPY", y=None)
            if row["y"] is not None:
                mature = sector.shared._clock(row["label_available_at"])
                if mature < at:
                    if not origin < mature or not isfinite(row["y"]):
                        raise ValueError("Invalid SPY outcome")
                    item.update(y=row["y"], label_available_at=mature)
                    audit["mature_labels"] += 1
                    audit["last_maturity"] = max(audit["last_maturity"] or "", mature)
            yield item
        yield query

    for row, mean in t1_anchor.object_means(stream()):
        if row is query:
            break
        origin = row["decision_at"]
        if origin not in previous or previous[origin] != mean:
            raise ValueError("SPY overlap disagrees with registered historical mean")
        audit["overlap"] += 1
    if not previous or len(previous) != audit["overlap"] or mean is None or not isfinite(mean):
        raise ValueError("Incomplete SPY reconstruction")
    return dict(asset="SPY", unit="return", method=t1_fit.PRIMARY, decision_at=at,
                features_available_at=at, available_at=start, end_at=end, prediction=mean), audit


class Panel:
    def __init__(self, parent, supplement, audit):
        self.parent = parent
        self.supplement = supplement
        self.audit = audit

    def lookup(self, at, sector_name):
        row = self.parent.lookup(at, sector_name)
        if row is not None or sector_name not in self.supplement.rows or at.astimezone(timezone.utc).date().isoformat() != DAY:
            return row
        return self.supplement.lookup(at, sector_name)


def load(project, t12_plan, expected_run, expected=None):
    spec, parent, path = _binding(project, t12_plan, expected_run)
    if expected is not None and spec != expected:
        raise ValueError("Changed final-day sector binding")
    calendar = sector.t1_history._calendar(
        [safe_child(project.data, p) for p in parent["calendar"]], sector.CUTOFF)
    # iter_oof independently verifies the source run, bound algorithm hash, dataset
    # digest and file SHA before reading the registered primary predictions.
    previous = {}
    def spy():
        for row in t1_fit.iter_oof(project, "development", parent["t1"], method=t1_fit.PRIMARY):
            if row["asset"] == "SPY":
                at = sector.shared._clock(row["decision_at"])
                if at in previous:
                    raise ValueError("Repeated SPY decision")
                previous[at] = row["prediction"]
                yield row

    signals = project.path("results", "development", "t2", sector.t2_etf.VARIANT,
                           parent["industry_run"], "signals.jsonl.gz")
    bridge = []
    def industry():
        for row in sector.t2_etf_state._rows(signals):
            if row["session"] == ORIGIN:
                bridge.append(row)
            yield row

    original = sector.Panel(parent, sector._pair(calendar, spy(), industry(), parent["sectors"]))
    if len(bridge) != 1 or storage.file_hash(path) != spec["metadata_sha256"]:
        raise ValueError("Missing own-sector forecast or changed SPY labels")
    extension, audit = _extend(calendar, methods._read_rows(path), previous)
    supplement = sector.Panel(spec, sector._pair(calendar, [extension], bridge, spec["sectors"]))
    if any(len(supplement.rows[k]) != 1 for k in spec["sectors"]):
        raise ValueError("No same-clock T2 forecast")
    audit.update(parent_run=original.run_id, supplement_run=supplement.run_id)
    return Panel(original, supplement, audit)
