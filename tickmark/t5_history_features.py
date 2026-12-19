"""Serve the frozen historical features without rescanning raw quotes."""
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa

from . import storage, t5_data
from .layout import safe_child
from .t5_coverage import _batches, _version
from .t5_publish import calendar_receipt

MINUTE = timedelta(minutes=1)
SLOTS = 13
EPOCH = date(1970, 1, 1)
FIELDS = (t5_data.FEATURES[:2], t5_data.FEATURES[2:4])
WINDOW_CLOCK = "[review-31min,review-1min)"


class HistoricalFeatures:
    """The active year fits in compact arrays. Only the requested review is returned."""
    def __init__(self, data_root, *, cutoff=t5_data.HARD_STOP, reference=None):
        root = safe_child(data_root, "T5")
        if reference is None:
            reference = storage.read(safe_child(root, "coverage-reference.json"))
        parts = Path(reference["path"]).parts
        if len(parts) != 5 or parts[0] != "reconstruction" or parts[2:] != ("coverage", "verified", "counts.json"):
            raise ValueError("Invalid T5 projection reference")
        _version(parts[1])
        receipt = safe_child(root, *parts)
        if storage.file_hash(receipt) != _version(reference["sha256"]):
            raise ValueError("T5 projection reference changed")
        coverage = storage.read(receipt)
        clock = calendar_receipt(root)
        self.limit = coverage["cutoff"]
        if not (coverage["target"] == "T5" and coverage["calendar_id"] == clock["source_identity"]
                and self.limit <= t5_data._day(cutoff) <= t5_data.HARD_STOP):
            raise ValueError("T5 historical projections exceed the admitted boundary")
        calendar = t5_data.shared_calendar_parts(data_root, clock["shared_calendar"], self.limit)
        self.sessions, _ = t5_data._calendar(calendar, clock["source_identity"])
        days = sorted(self.sessions)
        self.previous = dict(zip(days[1:], days))
        daily_id = _version(coverage["daily"])
        self.daily_dir = safe_child(root, "historical-daily", daily_id, "features")
        self.daily_files = storage.read(safe_child(self.daily_dir, "receipt.json"))["files"]
        self.minute_parts = defaultdict(list)
        run_ids = coverage["minutes"]
        if not run_ids or len(set(run_ids)) != len(run_ids):
            raise ValueError("Missing or duplicate T5 historical feature versions")
        clocks = []
        for run in run_ids:
            folder = safe_child(root, "historical-minutes", _version(run))
            plan = storage.read(safe_child(folder, "plan.json"))
            result = storage.read(safe_child(folder, "result.json"))
            if not (storage.digest(plan) == run == result["plan"] and plan["target"] == "T5"
                    and plan["exclusive_cutoff"] <= self.limit and plan["paired_execution_eligible"] is False
                    and WINDOW_CLOCK in plan["reviews"]):
                raise ValueError("T5 minute feature clock or evidence changed")
            clocks.append([run, plan["bar_label"], plan["reviews"]])
            for part in result["partitions"]:
                year = int(part["year"])
                path = f"year={year}/projection.parquet"
                if part["path"] != path or f"{year}-01-01" >= self.limit:
                    raise ValueError("Unexpected T5 minute feature partition")
                self.minute_parts[year].append((safe_child(folder, *Path(path).parts), _version(part["sha256"])))
        self.source_ids = dict(calendar=clock["source_identity"], daily=daily_id, minute=storage.digest(run_ids),
                               minute_clock=storage.digest(clocks), minute_vintage=reference["sha256"])
        self.year = None
        self.daily = {}
        self.minute = {}

    def _load(self, path, digest, year, first, opens, closes, *, minute, output):
        names = FIELDS[minute]
        width = SLOTS if minute else 1
        start = (first - EPOCH).days
        for batch in _batches(path, digest, year, self.limit, minutes=minute, values=names):
            days = batch["session"].combine_chunks().cast(pa.date32()).cast(pa.int32()).to_numpy() - start
            if np.any(days < 0) or np.any(days >= len(opens)) or not opens[days].all():
                raise ValueError("T5 feature session is outside the pinned calendar")
            keys = days
            if minute:
                times = batch["decision_at"].combine_chunks().cast(pa.int64()).to_numpy()
                slot, remainder = np.divmod(times - opens[days], 1_800_000_000)
                if np.any(remainder) or np.any(slot <= 1) or np.any(slot >= width) or np.any(times >= closes[days]):
                    raise ValueError("T5 historical minute projection is off the review clock")
                keys = days * width + slot
            values = np.column_stack([batch[key].combine_chunks().to_numpy() for key in names])
            if not np.isfinite(values).all() or np.any(values[:, 1] < 0):
                raise ValueError("Invalid eligible T5 historical feature")
            encoded = batch["asset"].combine_chunks().dictionary_encode()
            codes = encoded.indices.to_numpy()
            for i, asset in enumerate(encoded.dictionary.to_pylist()):
                pick = codes == i
                selected = keys[pick]
                target = output.get(asset)
                if target is None:
                    target = output[asset] = np.full((len(opens) * width, 2), np.nan)
                if len(np.unique(selected)) != len(selected) or np.isfinite(target[selected, 0]).any():
                    raise ValueError("Duplicate eligible T5 historical feature")
                target[selected] = values[pick]

    def _activate(self, year):
        first = date(year, 1, 1)
        count = (date(year + 1, 1, 1) - first).days
        opens, closes = (np.zeros(count, dtype=np.int64) for _ in range(2))
        for day, (op, cl) in self.sessions.items():
            if day[:4] == str(year):
                index = (op.date() - first).days
                opens[index] = int(op.timestamp()) * 1_000_000
                closes[index] = int(cl.timestamp()) * 1_000_000
        self.year = None
        self.daily.clear()
        self.minute.clear()
        name = f"{year}.parquet"
        if name in self.daily_files:
            self._load(safe_child(self.daily_dir, name), _version(self.daily_files[name]), year, first,
                       opens, closes, minute=False, output=self.daily)
        for path, digest in self.minute_parts.get(year, ()):
            self._load(path, digest, year, first, opens, closes, minute=True, output=self.minute)
        self.year = year

    def lookup(self, asset, decision, sources):
        decision = t5_data._review_timestamp(decision)
        day = decision.date().isoformat()
        if (day >= self.limit or day not in self.sessions
                or any(sources.get(k) != v for k, v in self.source_ids.items())):
            raise ValueError("T5 feature identity, cutoff or session mismatch")
        op, cl = self.sessions[day]
        slot, rest = divmod(decision - op, 30 * MINUTE)
        if rest or not 1 <= slot < SLOTS or decision >= cl:
            raise ValueError("T5 historical feature request is off the review clock")
        if self.year != decision.year:
            self._activate(decision.year)
        index = (decision.date() - date(decision.year, 1, 1)).days
        daily = minute = None
        if asset in self.daily and np.isfinite(self.daily[asset][index, 0]):
            prior_close = self.sessions[self.previous[day]][1]
            daily = dict(asset=asset, source=sources["daily"], end_at=prior_close.isoformat(),
                         known_at=op.isoformat(), **dict(zip(FIELDS[0], self.daily[asset][index])))
        minute_index = index * SLOTS + slot
        if asset in self.minute and np.isfinite(self.minute[asset][minute_index, 0]):
            end = decision - MINUTE
            minute = dict(asset=asset, source=sources["minute"], end_at=end.isoformat(),
                          start_at=(end - 30 * MINUTE).isoformat(), known_at=decision.isoformat(),
                          clock_evidence=sources["minute_clock"], vintage_evidence=sources["minute_vintage"],
                          **dict(zip(FIELDS[1], self.minute[asset][minute_index])))
        missing = []
        if daily is None:
            missing.append("missing_historical_daily_feature")
        if minute is None:
            missing.append("missing_historical_minute_feature")
        return daily, minute, missing
