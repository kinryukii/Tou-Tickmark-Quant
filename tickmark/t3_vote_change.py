"""Point-in-time change in published quarterly 13F consensus for historical T3."""
from bisect import bisect_right
import csv
from datetime import date, timedelta

from tools import t3_sector_membership as sector

from . import data, storage
from .layout import safe_child


PROTOCOL = "t3-13f-quarterly-vote-change-v1"
FIRST_QUARTER = "2019Q1"  # Prior roster for the first historical price extension.
LAST_QUARTER = "2025Q3"
CHECKPOINTS = ("stocks", "votes_rank_100", "votes_rank_150", "votes_rank_200", "marginal_votes")
INDEX_FIELDS = ("public_date", "first_session", "manager_count", "filing_regime")
RELEASE_FIELDS = ("public_date", "conservative_available_from_et")
INDEX = "13F名单/季度索引.csv"
RELEASES = "13F名单/逐季公开时点与换仓边界.csv"


def _source(root, path):
    info = path.stat()
    return dict(path=path.relative_to(root).as_posix(),
                bytes=info.st_size, modified_ns=info.st_mtime_ns)


def inventory(root, cutoff=data.HARD_STOP):
    """Register release controls and source metadata before opening roster payloads."""
    cutoff = data._day(cutoff)
    if cutoff > data.HARD_STOP:
        raise ValueError("13F vote cutoff exceeds development boundary")
    root = safe_child(root)
    index, releases = (safe_child(root, item) for item in (INDEX, RELEASES))
    last_quarter = min(LAST_QUARTER, _previous(sector.quarter(cutoff)))
    last_allowed = (date.fromisoformat(cutoff) - timedelta(days=1)).isoformat()
    release_rows = dict(sector.prefix_rows(releases, RELEASE_FIELDS, end_quarter=last_quarter))
    partitions = []
    for quarter, meta in sector.prefix_rows(index, INDEX_FIELDS, end_quarter=last_quarter):
        if quarter < FIRST_QUARTER:
            continue
        public, start = (data._day(meta[key]) for key in ("public_date", "first_session"))
        if max(public, start) >= cutoff:
            break
        if not public <= start or meta["manager_count"] != "19" or meta["filing_regime"] != "structured_XML":
            raise ValueError("Unexpected 13F disclosure or vote definition: " + quarter)
        projected = quarter == LAST_QUARTER
        last = last_allowed if projected else data._day(meta["last_session"])
        if start > last:
            raise ValueError("Invalid 13F membership interval: " + quarter)
        part = dict(quarter=quarter, public_date=public, start=start, last=min(last, last_allowed),
                    mode="first_effective_session_projection" if projected else "native")
        partitions.append(part)
        if (projected and cutoff != data.HARD_STOP) or last >= cutoff:
            part["excluded"] = "physical source crosses requested cutoff"
            continue
        release = release_rows.get(quarter)
        if release is None:
            verification = safe_child(root, "13F名单", "历史申报依据", quarter, "名册核验回执.json")
            if not verification.is_file():
                part["excluded"] = "no verified release receipt"
                continue
            release = storage.read(verification)
            if (release["status"] != "verified" or str(release["manager_count"]) != "19"
                    or any(release[key] != meta[key]
                           for key in ("quarter", "public_date", "first_session", "last_session"))):
                raise ValueError("Conflicting 13F release verification: " + quarter)
            part["release_source"] = _source(root, verification)
            part["expected_sha256"] = release["files_sha256"]["roster.csv"]
        published = sector.utc(release["conservative_available_from_et"])
        if (release["public_date"] != public or published >= sector.local_time(start, 9, 30)
                or release.get("regular_daily_strategy_entry", start) != start):
            raise ValueError("Unverified 13F next regular session: " + quarter)
        part["published_at"] = published
        path = (safe_child(root, "美股日线", start[:4], quarter + ".parquet") if projected
                else safe_child(root, "13F名单", public[:4], quarter + ".csv"))
        if not path.is_file():
            part["excluded"] = "missing bounded roster source"
            continue
        part["source"] = _source(root, path)
    return dict(protocol=PROTOCOL, cutoff=cutoff, metadata=[_source(root, p) for p in (index, releases)],
                partitions=partitions)


def _native_rows(path, part):
    dates = (part["quarter"], part["public_date"], part["start"], part["last"])
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if tuple(row[key] for key in ("quarter", "public_date", "start", "end")) != dates:
                raise ValueError("13F vote roster dates differ from bounded partition")
            yield {key: row[key] for key in ("rank", "cusip", "votes")}


def _previous(quarter):
    year, number = int(quarter[:4]), int(quarter[-1])
    return f"{year}Q{number - 1}" if number > 1 else f"{year - 1}Q4"


class VoteChanges:
    """Keep one change map per effective quarter and leave missing votes undefined."""
    def __init__(self, partitions, changes):
        self.parts = tuple(partitions)
        self.starts = tuple(part["start"] for part in self.parts)
        self.changes = changes
        if any(first["last"] >= second["start"] for first, second in zip(self.parts, self.parts[1:])):
            raise ValueError("Overlapping 13F vote disclosure windows")

    def details(self, day, asset):
        offset = bisect_right(self.starts, day) - 1
        if offset < 0 or day > self.parts[offset]["last"]:
            return None, None, None
        part = self.parts[offset]
        return part["quarter"], part["start"], self.changes.get(part["quarter"], {}).get(asset)

    def get(self, key, default=None):
        _, _, score = self.details(*key)
        return default if score is None else score


def load(root, cutoff=data.HARD_STOP, *, expected_inventory):
    """Load the registered projection and link only the immediate preceding quarter."""
    root = safe_child(root)
    registered = inventory(root, cutoff)
    if registered != expected_inventory:
        raise ValueError("13F vote input changed after registration")
    parts = registered["partitions"]
    last_quarter = parts[-1]["quarter"] if parts else ""
    checkpoints = dict(sector.prefix_rows(safe_child(root, INDEX), CHECKPOINTS, end_quarter=last_quarter))
    deltas, votes, audit = {}, {}, {}
    for part in parts:
        quarter = part["quarter"]
        if part.get("excluded"):
            audit[quarter] = {"excluded": part["excluded"]}
            continue
        path = safe_child(root, part["source"]["path"])
        controls = dict(checkpoints[quarter], first_session=part["start"])
        if part["mode"] == "native":
            rows = _native_rows(path, part)
            source_hash = part.get("expected_sha256")
        else:
            rows, _, _ = sector.projected_roster_rows(root, controls, cutoff)
            source_hash = None
        ranks, ballots = sector.roster_votes(rows, controls)
        if source_hash is not None and storage.file_hash(path) != source_hash:
            raise ValueError("13F vote roster differs from verification receipt: " + quarter)
        current = {asset: ballots[rank] for asset, rank in ranks.items()}
        prior = votes.get(_previous(quarter), {})
        votes[quarter] = current
        deltas[quarter] = {asset: score - prior[asset] for asset, score in current.items() if asset in prior}
        audit[quarter] = dict(start=part["start"], source=part["source"]["path"],
                              eligible_votes=len(current), observed_changes=len(deltas[quarter]),
                              projected_sha256=storage.digest([(asset, ranks[asset], current[asset])
                                                              for asset in sorted(current)]))
    if inventory(root, cutoff) != registered:
        raise ValueError("13F vote input changed during load")
    receipt = dict(protocol=PROTOCOL, cutoff=cutoff, quarters=audit,
                   id=storage.digest(dict(protocol=PROTOCOL, cutoff=cutoff, quarters=audit)))
    return VoteChanges(parts, deltas), receipt
