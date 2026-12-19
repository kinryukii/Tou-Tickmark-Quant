"""T1 five-session market and sector samples on frozen daily and minute deliveries."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from datetime import timedelta
import math
import re

from . import data, labels, minutes, storage
from .layout import safe_child

T1_MINUTES = "t1-minute-delivery-v1.json"
CASH_BASIS = "USD_zero_interest_proxy"
OUTPUTS = ("own_return", "cash_relative")
FEATURES = ("ret_1", "ret_5", "ret_20", "ret_60", "volatility_20", "dollar_volume_change_20",
            "overnight_total_return_gap", "research_pool_breadth", "research_pool_dispersion",
            "daily_member_coverage", "member_last30_return", "member_last30_realized_vol",
            "minute_member_coverage")
FEATURE_VERSION = "t1-eod-dual-frequency-v1"
# These provider directories have the native minute schema. Admission still binds
# the feed label, original vintage, publication delay, coverage and price basis.
MINUTE_SOURCES = {"syncster", "yahoo", "finnhub_archive", "tiingo_iex", "tiingo_consolidated"}
MINUTE_EVIDENCE = ("clock_evidence", "vintage_evidence", "coverage_evidence", "basis_evidence",
                   "source_label")


def _delivery(root, cutoff, *, require_cash_basis=True):
    daily, _, limit = data._manifest(root, cutoff)
    manifest = storage.read(safe_child(root, T1_MINUTES))
    if (manifest["schema"] != 1 or manifest["daily_delivery_id"] != data._delivery_id(daily)
            or (require_cash_basis and manifest.get("cash_basis") != CASH_BASIS)
            or not manifest["version"].strip()):
        raise ValueError("Invalid T1 minute version, linked daily delivery or USD cash basis")
    limit = min(limit, data._day(manifest["exclusive_cutoff"]))
    # Also apply any earlier minute freeze to the DAILY partitions before any payload read.
    if limit < min(cutoff, daily["exclusive_cutoff"]):
        data._manifest(root, limit)
    profiles = manifest["sources"]
    for source, profile in profiles.items():
        if source not in MINUTE_SOURCES or profile["bar_label"] not in ("start", "end"):
            raise ValueError("Unsupported minute feed or clock")
        if any(not isinstance(profile[k], str) or not profile[k].strip() for k in MINUTE_EVIDENCE):
            raise ValueError("Missing minute feed, vintage, coverage or price basis evidence")
        delay = profile["publication_delay_seconds"]
        if (isinstance(delay, bool) or not isinstance(delay, (float, int)) or not math.isfinite(delay)
                or delay < 0 or profile["price_basis"] != "as_traded"):
            raise ValueError("Invalid minute availability or unadjusted price basis")
    by_asset = defaultdict(list)
    paths = set()
    for entry in manifest["partitions"]:
        first, last, known = (data._day(entry[k]) for k in ("first", "last", "last_knowledge_date"))
        if first > last or known < last:
            raise ValueError("Invalid minute partition bounds")
        if first >= limit:
            continue
        if max(last, known) >= limit or first[:4] != last[:4]:
            raise ValueError("Physically split mixed-boundary minute partitions before reading")
        source, asset, quarter = (entry[k] for k in ("source", "asset", "quarter"))
        if (source not in profiles or not re.fullmatch(r"[A-Z0-9]{1,12}", asset)
                or not re.fullmatch(r"\d{4}Q[1-4]", quarter)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
            raise ValueError("Invalid minute partition identity or digest")
        path = safe_child(root, "美股分钟线", source, "year=" + first[:4], quarter, asset + ".parquet")
        if path in paths or not path.is_file():
            raise ValueError("Missing or duplicate frozen minute file: " + str(path))
        paths.add(path)
        by_asset[asset].append((first, last, path, entry, profiles[source]))
    if not paths:
        raise ValueError("No admitted development minute partitions")
    for parts in by_asset.values():
        parts.sort(key=lambda p: p[0])
        if any(p[1] >= q[0] for p, q in zip(parts, parts[1:])):
            raise ValueError("Overlapping minute coverage for a member; publish one frozen selection")
    identity = storage.digest({"daily": data._delivery_id(daily), "minutes": manifest})
    return daily, limit, identity, by_asset


def preflight(root, *, cutoff=data.HARD_STOP):
    root = safe_child(root)
    pf = data.preflight(root, cutoff=cutoff)
    pf.update(cash_basis=CASH_BASIS, daily_delivery_id=pf.get("delivery_id"))
    if not safe_child(root, T1_MINUTES).is_file():
        pf.update(ready=False, status="waiting_for_data", missing=[*pf["missing"], T1_MINUTES])
    if not pf["ready"]:
        return pf
    try:
        _, limit, identity, parts = _delivery(root, cutoff)
    except (KeyError, ValueError, TypeError, OSError) as error:
        return {**pf, "ready": False, "status": "waiting_for_data", "missing": [str(error)]}
    return {**pf, "cutoff": limit, "delivery_id": identity,
            "minute_partitions": sum(map(len, parts.values()))}


def _verify_minute(part):
    """Check all row-group clock bounds before hashing this physically admitted file."""
    import pyarrow.parquet as pq
    first, last, path, entry, _ = part
    parquet = pq.ParquetFile(path)
    if not set(minutes.FIELDS) <= set(parquet.schema.names):
        raise ValueError("Incomplete minute parquet fields")
    if getattr(parquet.schema_arrow.field("ts").type, "tz", None) != "UTC":
        raise ValueError("Minute timestamp must be UTC")
    index = parquet.schema.names.index("ts")
    for i in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(i).column(index).statistics
        if stats is None or not stats.has_min_max:
            raise ValueError("Minute partition needs timestamp bounds before hashing")
        if not first <= data._stamp(stats.min)[:10] <= data._stamp(stats.max)[:10] <= last:
            raise ValueError("Minute row group exceeds declared physical bounds")
    if storage.file_hash(path) != entry["sha256"]:
        raise ValueError("Minute payload differs from frozen digest")


def _partition_minutes(part, sessions, active, cutoff, block_size):
    """A single bounded scan for all member sessions in this physical partition."""
    first, last, path, entry, profile = part
    delay = timedelta(microseconds=math.ceil(profile["publication_delay_seconds"] * 1_000_000))
    windows = []
    for day in active[bisect_left(active, first):bisect_right(active, last)]:
        op, close, decision = map(labels.timestamp, sessions[day])
        start = close - timedelta(minutes=30)
        if start >= op and close + delay <= decision:
            windows.append((start, close))
    if not windows:
        return {}
    _verify_minute(part)
    quotes = minutes._quotes(path, source=entry["source"], quarter=entry["quarter"], asset=entry["asset"],
                             year=int(first[:4]), first=windows[0][0], last=windows[-1][1],
                             limit=labels.timestamp(cutoff+"T00:00:00+00:00"),
                             label=profile["bar_label"], block=block_size, windows=windows)
    observed = {}
    for day, group in groupby(quotes, key=lambda pair: pair[1]["session"]):
        first_open = previous = None
        variance = 0.0
        count = 0
        for stamp, quote in group:
            if quote["source"] != profile["source_label"]:
                raise ValueError("Minute row feed differs from the certified source label")
            if first_open is None:
                first_open = previous = float(quote["open"])
            current = float(quote["close"])
            variance += math.log(current / previous) ** 2
            previous = current
            count += 1
        # The shared reader enforces ordered, unique, on-grid timestamps.
        if count == 30:
            release = (stamp + minutes.STEP + delay).isoformat()
            observed[day] = (labels.total_return(first_open, previous), math.sqrt(variance), release)
    return observed


def _member(asset, record, prices, days, i, clock, minute):
    daily = None
    released = record["published_at"]
    if i:
        try:
            prev, cur = (data._asof(prices, asset, d, clock) for d in days[i-1:i+1])
        except LookupError:
            pass
        else:
            daily = labels.total_return(prev["tri_close"], cur["tri_close"])
            released = max(released, cur["published_at"], prev["published_at"])
    if minute is not None:
        released = max(released, minute[2])
    return daily, minute, released


@dataclass(slots=True)
class _Summary:
    members: int = 0
    daily_count: int = 0
    advancing: int = 0
    daily_mean: float = 0.0
    daily_m2: float = 0.0
    minute_count: int = 0
    minute_return: float = 0.0
    minute_vol: float = 0.0
    released: str = ""

    def add(self, daily, minute, released):
        self.members += 1
        self.released = max(self.released, released)
        if daily is not None:
            self.daily_count += 1
            self.advancing += daily > 0
            delta = daily - self.daily_mean
            self.daily_mean += delta / self.daily_count
            self.daily_m2 += delta * (daily - self.daily_mean)
        if minute is not None:
            self.minute_count += 1
            self.minute_return += minute[0]
            self.minute_vol += minute[1]

    def features(self):
        if not self.daily_count or not self.minute_count:
            raise LookupError("no PIT daily members" if not self.daily_count else "no complete PIT last-30-minute member")
        return (self.advancing/self.daily_count, math.sqrt(max(0.0, self.daily_m2)/self.daily_count),
                self.daily_count/self.members, self.minute_return/self.minute_count,
                self.minute_vol/self.minute_count, self.minute_count/self.members)


def _panels(indices, days, sessions, members, prices, partitions, limit, block_size):
    # Hold one member's compact minute summaries and one accumulator per object/day.
    panels = {days[i]: defaultdict(_Summary) for i in indices}
    for asset, versions in sorted(members.items()):
        eligible = {}
        for i in indices:
            day = days[i]
            record = data._membership(versions, day, sessions[day][2])
            if record is not None:
                eligible[day] = i, record
        active = list(eligible)
        minute = {}
        for part in partitions.get(asset, ()):
            minute.update(_partition_minutes(part, sessions, active, limit, block_size))
        for day, (i, record) in eligible.items():
            point = _member(asset, record, prices, days, i, sessions[day][2], minute.get(day))
            panels[day][None].add(*point)
            panels[day][record["benchmark"]].add(*point)
    return panels


def prepare_t1(root, *, cutoff=data.HARD_STOP, block_size=2048):
    """Return compact object/day rows. No raw minute panel or feature cache is written."""
    if block_size < 1 or cutoff > data.HARD_STOP:
        raise ValueError("Invalid T1 chunk size or development limit")
    root = safe_child(root)
    manifest, limit, identity, partitions = _delivery(root, cutoff)
    daily, _, sessions, members, prices = data._load(root, limit, account_fields=False)
    if daily != manifest:
        raise ValueError("Frozen daily delivery changed while preparing T1")
    days = sorted(sessions)
    first, final = manifest["first_decision"], manifest["last_decision"]
    if first not in sessions or final not in sessions or first > final or len(days) < 6 or final > days[-6]:
        raise ValueError("Calendar does not cover T1 decisions and their five-session horizons")
    indices = [i for i, day in enumerate(days[:-5]) if first <= day <= final]
    panels = _panels(indices, days, sessions, members, prices, partitions, limit, block_size)
    rows = []
    for i in indices:
        day = days[i]
        clock = sessions[day][2]
        sectors = panels.pop(day)
        pool = sectors.pop(None, _Summary())
        # Market objects use the common PIT research pool. Sector funds use only their linked members.
        for obj, panel in sorted({**sectors, "SPY": pool, "QQQ": pool}.items()):
            row = dict(asset=obj, sample_id=f"T1|{obj}|{clock}", target="T1", unit="return",
                       decision_at=clock, available_at=sessions[days[i+1]][0], end_at=sessions[days[i+5]][1],
                       clock="daily_close_plus_five_minutes", horizon="5_sessions", delivery_id=identity,
                       features=None, features_available_at=None, simple_baseline=None, missing_reason="",
                       own_return=None, cash_relative=None, label_available_at=None, label_missing_reason="",
                       feature_version=FEATURE_VERSION, cash_basis=CASH_BASIS, member_count=panel.members,
                       minute_member_count=panel.minute_count)
            try:
                own, _, released = data._features(prices, obj, obj, days, i, clock)
                row["simple_baseline"] = own[1]
                row.update(features=[*own[:4], *own[5:], *panel.features()],
                           features_available_at=max(released, panel.released))
            except LookupError as error:
                row["missing_reason"] = str(error)
            try:
                start = data._initial(prices, obj, days[i+1])
                end = data._initial(prices, obj, days[i+5])
                maturity = max(start["published_at"], end["published_at"])
                if maturity[:10] >= limit:
                    raise LookupError("label immature at development cutoff")
                row.update(labels.market_return(start["tri_open"], end["tri_close"], 0.0),
                           label_available_at=maturity)
            except LookupError as error:
                row["label_missing_reason"] = str(error)
            rows.append(row)
    return rows


def output_rows(rows, output):
    if output not in OUTPUTS:
        raise ValueError("Unknown T1 output")
    for row in rows:
        basis = "t1-historical-5d-" if row.get("clock") == "historical_bar_proxy_close_plus_5" else "t1-5d-"
        yield {**row, "benchmark": "self" if output == "own_return" else CASH_BASIS,
               "label_version": basis + output + "-v1", "y": row[output]}
