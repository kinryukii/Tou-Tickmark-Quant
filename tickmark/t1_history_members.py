"""Use public 13F candidates and positive matches from dated sector-fund disclosures."""
from collections import Counter
from contextlib import closing
from datetime import date
import sqlite3

from tools import t3_sector_membership as sector
from . import data
from .layout import safe_child


def _limit(cutoff):
    cutoff = data._day(cutoff)
    if cutoff > data.HARD_STOP:
        raise ValueError("T1 membership cutoff exceeds the development boundary")
    return cutoff


def _sector_cutoff(root, cutoff):
    path = safe_child(root, "T3", sector.SOURCE)
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT value FROM metadata WHERE key='scope_end_exclusive'").fetchone()
    if row is None:
        raise ValueError("Missing sector archive development boundary")
    return min(cutoff, data._day(row[0]))


def inventory(root, cutoff):
    """List dependency locations using only path and release metadata, never portfolio or price rows."""
    cutoff = _limit(cutoff)
    base = safe_child(root, "13F名单")
    names = [safe_child(base, "季度索引.csv"), safe_child(base, "逐季公开时点与换仓边界.csv")]
    last_year = date.fromisoformat(cutoff).year
    for year in range(2013, min(2025, last_year) + 1):
        for n in range(1, 5):
            quarter = f"{year}Q{n}"
            if quarter < "2013Q2" or quarter > "2025Q2" or f"{year}-{3*n:02d}-01" >= cutoff:
                continue
            names.append(safe_child(base, "历史申报依据", quarter, "名册核验回执.json"))
            for publication_year in (year, year + 1):
                if publication_year <= last_year:
                    names.append(safe_child(base, str(publication_year), quarter + ".csv"))
    if cutoff == data.HARD_STOP:
        names.append(safe_child(root, "美股日线", "2025", "2025Q3.parquet"))
    limit = _sector_cutoff(root, cutoff)
    if limit is not None:
        path = safe_child(root, "T3", sector.SOURCE)
        names.append(path)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            sql = """SELECT DISTINCT r.relative_path FROM external_member_sources AS r
                     JOIN fund_filings AS f ON r.accession=f.accession
                     WHERE f.report_date<? AND f.filed_date<? AND substr(f.published_at,1,10)<?"""
            names.extend(safe_child(root, name) for name, in db.execute(sql, (limit,)*3))
    return sorted({path for path in names if path.is_file()})


def _assign(days, calendar, rosters, filings, complete, cutoff, sector_cutoff, audit):
    """Share an immutable-by-convention snapshot between days until a membership event occurs."""
    rosters = sorted(rosters, key=lambda item: item[1])
    if any(a[2] > b[1] for a, b in zip(rosters, rosters[1:])):
        raise ValueError("Overlapping 13F validity intervals")
    filings = sorted(filings, key=lambda item: (item["published_at"], item["accession"]))
    states, active, counts = {}, {}, Counter()
    previous = None
    roster_index, filings_used = -1, 0
    for day in sorted(set(days)):
        _limit(day)
        decision = sector.utc(calendar[day][2])
        if day >= cutoff or decision[:10] >= cutoff or decision[:10] != day:
            raise ValueError("Non-development decision or mismatched T1 decision date")
        while roster_index + 1 < len(rosters) and rosters[roster_index+1][1] <= decision:
            roster_index += 1
        roster = rosters[roster_index] if roster_index >= 0 else None
        if roster is not None and not (roster[3] <= decision < roster[2]):
            roster = None
        while filings_used < len(filings) and filings[filings_used]["published_at"] <= decision:
            sector.latest(active, filings[filings_used])
            filings_used += 1
        within_archive = sector_cutoff is not None and day < sector_cutoff
        event = (roster[0] if roster else None, filings_used, sector.quarter(day), within_archive)
        if event != previous:
            matches, quality = sector.coverage(active if within_archive else {}, complete, decision)
            _, missing, ambiguous, unresolved, gaps = quality
            excluded_funds = set(ambiguous) | set(gaps)
            assets = roster[4] if roster is not None else {}
            current = {}
            for cusip in assets:
                status, _, hits = sector.classify(cusip, matches)
                eligible = set(hits.split(",")) - excluded_funds if hits else set()
                current[cusip] = sector.SECTOR[min(eligible)] if status == "single_sector" and eligible else None
            classified = sum(name is not None for name in current.values())
            previous = event
        states[day] = current
        counts["days_without_roster"] += int(not current)
        counts["days_incomplete_disclosure_coverage"] += int(bool(missing or ambiguous or gaps or unresolved))
        counts["roster_member_days"] += len(current)
        counts["positively_classified_member_days"] += classified
    if audit is not None:
        audit.update(counts)
        audit["days"] = len(states)
        audit["sector_input_cutoff_exclusive"] = sector_cutoff
        audit["classification"] = "positive_last_public_sector_fund_holding_only"
    return states


def load_members(root, days, calendar, *, cutoff=data.HARD_STOP, audit=None):
    """Membership per decision. A None sector keeps the candidate in the shared 13F market pool."""
    cutoff = _limit(cutoff)
    root = safe_child(root)
    sector_cutoff = _sector_cutoff(root, cutoff)
    rosters, exclusions = sector.load_rosters(root, cutoff)
    filings, complete = sector.portfolio(root, sector_cutoff) if sector_cutoff else ([], set())
    if audit is not None:
        audit["excluded_roster_quarters"] = exclusions
        audit["recognized_public_rosters"] = len(rosters)
        audit["dated_sector_filings"] = len(filings)
    return _assign(days, calendar, rosters, filings, complete, cutoff, sector_cutoff, audit)
