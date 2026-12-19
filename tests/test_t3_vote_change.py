"""Point-in-time T3 vote change coverage on synthetic quarterly rosters."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tickmark import t3_vote_change as votes
from tools import t3_sector_membership as sector


def cusip(index):
    prefix = f"{index:08}"
    return next(prefix + str(i) for i in range(10) if sector.cusip_ok(prefix + str(i)))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class VoteChangeTests(unittest.TestCase):
    def test_effective_session_exact_identity_and_missing_prior(self):
        calendar = [
            ("2019Q1", "2019-05-16", "2019-05-17", "2019-08-15"),
            ("2019Q2", "2019-08-15", "2019-08-16", "2019-11-15"),
            ("2019Q3", "2019-11-15", "2019-11-18", "2020-02-14"),
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            indexes, releases = [], []
            for offset, (quarter, public, start, last) in enumerate(calendar):
                indexes.append(dict(quarter=quarter, public_date=public, first_session=start,
                                    last_session=last, stocks=300, votes_rank_100=2, votes_rank_150=2,
                                    votes_rank_200=2, marginal_votes=2, manager_count=19,
                                    filing_regime="structured_XML"))
                releases.append(dict(quarter=quarter, public_date=public,
                                     conservative_available_from_et=public + "T17:03:01-04:00",
                                     regular_daily_strategy_entry=start))
                roster = []
                for rank in range(1, 301):
                    asset = cusip(301 if offset > 0 and rank == 300 else rank)
                    ballots = 2 + offset if rank == 1 else 2
                    roster.append(dict(quarter=quarter, public_date=public, start=start, end=last,
                                       rank=rank, cusip=asset, ticker=(f"R{offset}" if rank == 1 else f"S{rank}"),
                                       votes=ballots))
                write(root / "13F名单" / "2019" / (quarter + ".csv"), roster)
            write(root / votes.INDEX, indexes)
            write(root / votes.RELEASES, releases)
            registered = votes.inventory(root)
            changes, receipt = votes.load(root, expected_inventory=registered)
            self.assertEqual(changes.details("2019-08-15", cusip(1)), ("2019Q1", "2019-05-17", None))
            self.assertEqual(changes.details("2019-08-16", cusip(1)), ("2019Q2", "2019-08-16", 1))
            self.assertEqual(changes.get(("2019-08-16", cusip(2))), 0)
            self.assertIsNone(changes.get(("2019-08-16", cusip(301))))
            self.assertEqual(receipt["quarters"]["2019Q2"]["observed_changes"], 299)

            cutoff = "2020-01-01"
            limited = votes.inventory(root, cutoff)
            native = votes._native_rows
            with patch.object(votes, "_native_rows", wraps=native) as read:
                changes, _ = votes.load(root, cutoff, expected_inventory=limited)
                self.assertEqual(read.call_count, 2)
                self.assertEqual(changes.details("2019-12-31", cusip(1)), ("2019Q3", "2019-11-18", None))
                self.assertEqual(changes.details(cutoff, cusip(1)), (None, None, None))

            with self.assertRaisesRegex(ValueError, "after registration"):
                votes.load(root, expected_inventory=limited)
