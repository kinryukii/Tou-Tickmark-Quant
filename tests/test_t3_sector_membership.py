"""Point-in-time sector ETF identification using synthetic portfolios and 13F intervals."""
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from datetime import date
from unittest.mock import patch

from tools import t3_sector_membership as sector


def instant(day):
    return sector.utc(day+"T15:00:00Z")


def make_filing(fund, accession, report, when, members, unresolved=0):
    return dict(ticker=fund, accession=accession, series_id=fund, report_date=report, published_at=instant(when),
                members=set(members),source_quarter=sector.quarter(when),unresolved_equity_count=unresolved)


class SectorMembershipTests(unittest.TestCase):
    def test_full_snapshots_revisions_and_no_candidate_loss(self):
        a,b,c="037833100","594918104","023135106"
        roster=[("2023Q4",instant("2024-02-01"),instant("2024-05-01"),instant("2024-01-31"),
                 {a:1,b:2,c:3},"fixture")]
        filings=[
            make_filing("XLK","initial","2023-12-31","2024-02-02",[a,b]),
            make_filing("VGT","alt","2023-12-31","2024-02-02",[a]),
            make_filing("XLY","consumer","2023-12-31","2024-02-03",[b]),
            make_filing("XLK","stale","2023-09-30","2024-02-04",[c]),
            make_filing("XLK","amend","2023-12-31","2024-02-05",[c],1),
            make_filing("XLK","simul1","2024-01-31","2024-02-07",[c]),
            make_filing("XLK","simul2","2024-01-31","2024-02-07",[b]),
        ]
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory=sqlite3.Row
            summary=sector.write_mapping(db,roster,filings,{"2024Q1"})
            def lookup(day):
                return {r["cusip"]:dict(r) for r in sector.asof(db,instant(day))}
            self.assertEqual(summary["roster_security_quarters"],3)
            self.assertTrue(all(r["status"]=="unclassified" for r in lookup("2024-02-01").values()))
            before=lookup("2024-02-04")
            self.assertEqual(before[a]["benchmark"],"XLK")
            self.assertEqual(before[a]["matched_funds"],"VGT,XLK")
            self.assertEqual(before[b]["status"],"cross_sector_conflict")
            self.assertEqual(before[c]["status"],"unclassified")
            after=lookup("2024-02-05")
            self.assertEqual([after[x]["benchmark"] for x in (a,b,c)], ["VGT","XLY","XLK"])
            self.assertEqual(json.loads(after[a]["unresolved_funds"]),["XLK"])
            self.assertIn("XLE",json.loads(after[b]["missing_sectors"]))
            ambiguous=lookup("2024-02-07")
            self.assertEqual(json.loads(ambiguous[c]["ambiguous_funds"]),["XLK"])
            self.assertEqual(ambiguous[c]["status"],"unclassified")
            self.assertIn("XLY",json.loads(lookup("2024-04-02")[a]["unverified_archive_funds"]))
            self.assertEqual(lookup("2024-05-01"),{})
            with self.assertRaisesRegex(ValueError,"protected"):
                list(sector.asof(db,"2026-01-01T00:00Z"))

    def test_mixed_tail_is_never_decoded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"quarter.csv"
            path.write_bytes(b"quarter,start\n2025Q2,historical\n2025Q3,\xffforbidden\n")
            self.assertEqual(dict(sector.prefix_rows(path))["2025Q2"]["start"],"historical")

    def test_2025q3_projection_requires_complete_first_date_and_physically_safe_file(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        day, last = date(2025,11,17),date(2025,12,31)
        release = {"public_date":"2025-11-14","conservative_available_from_et":"2025-11-14T16:42:52-05:00"}
        meta = {"quarter":"2025Q3","stocks":"300","first_session":str(day),"public_date":"2025-11-14"}
        canonical=[]
        for rank in range(1,301):
            key = f"{rank:08d}"
            asset = next(key+str(n) for n in range(10) if sector.cusip_ok(key+str(n)))
            canonical.append(dict(date=day,quarter="2025Q3",rank=rank,cusip=asset,votes=19-rank//20))
        for rank, field in ((100,"votes_rank_100"),(150,"votes_rank_150"),(200,"votes_rank_200"),(300,"marginal_votes")):
            meta[field] = str(canonical[rank-1]["votes"])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"美股日线"/"2025"/"2025Q3.parquet"
            path.parent.mkdir(parents=True)
            terminal={**canonical[-1],"date":last}
            pq.write_table(pa.Table.from_pylist([*canonical,terminal]),path)
            projected=sector.projected_roster(root,meta,release,"2026-01-01")
            self.assertEqual(len(projected[4]),300)
            pq.write_table(pa.Table.from_pylist([*canonical[:-1],terminal]),path)
            with self.assertRaisesRegex(ValueError,"incomplete"):
                sector.projected_roster(root,meta,release,"2026-01-01")
            pq.write_table(pa.Table.from_pylist([*canonical,{**terminal,"date":date(2026,1,2)}]),path)
            with patch("pyarrow.dataset.dataset",side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError,"Mixed observation boundary"):
                    sector.projected_roster(root,meta,release,"2026-01-01")

