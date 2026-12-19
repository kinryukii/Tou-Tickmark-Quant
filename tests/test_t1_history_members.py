"""Synthetic boundary tests for positive sector membership in historical T1 replays."""
import unittest

from tickmark import t1_history_members as members


class MembershipTest(unittest.TestCase):
    def test_positive_asof_membership_and_missing_archives(self):
        asset, unknown = "037833100", "46625H100"
        days = ["2023-03-20", "2023-03-21", "2023-03-22", "2023-04-03"]
        tz = "+00:00"
        def utc(day, hour="20:05"):
            return members.sector.utc(f"{day}T{hour}:00{tz}")
        calendar = {d: ("", "", utc(d)) for d in days}
        rosters = [("2022Q4", utc(days[0], "13:30"), utc("2023-05-01"), utc("2023-03-17"), {asset:1,unknown:2},"abc")]
        def filing(ticker, day, accession):
            return dict(ticker=ticker,report_date="2022-12-31",published_at=utc(day,"19:00"),
                        accession=accession,series_id=ticker,source_quarter="2023Q1",
                        members={asset},unresolved_equity_count=0)
        files = [filing("VGT",days[1],"B"),filing("XLF",days[2],"C")]
        audit = {}
        actual = members._assign(days,calendar,rosters,files,{"2023Q1"},
                                 "2024-01-01","2024-01-01",audit)
        self.assertEqual(actual[days[0]], {asset:None,unknown:None})
        self.assertEqual(actual[days[1]], {asset:"XLK",unknown:None})
        self.assertIsNone(actual[days[2]][asset])
        no_new_filing = members._assign(days,calendar,rosters,files[:1],{"2023Q1"},
                                       "2024-01-01","2024-01-01",{})
        self.assertIsNone(no_new_filing[days[3]][asset])
        self.assertEqual(audit["positively_classified_member_days"], 1)
        self.assertEqual(audit["roster_member_days"],8)

    def test_source_stop_and_global_stop(self):
        day="2025-01-02"
        clock="2025-01-02T21:05:00+00:00"
        roster=[("2024Q3","2024-12-01","2025-03-01","2024-11-15",{"037833100":1},"h")]
        state=members._assign([day],{day:("", "",clock)},roster,[],set(),"2025-02-01","2025-01-01",{})
        self.assertEqual(state,{day:{"037833100":None}})
        with self.assertRaisesRegex(ValueError,"Non-development"):
            members._assign([day],{day:("", "",clock)},roster,[],set(),day,day,{})
        with self.assertRaisesRegex(ValueError,"boundary"):
            members._limit("2026-02-01")
