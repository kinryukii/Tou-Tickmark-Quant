"""Point-in-time and corporate-action checks for historical T1 daily projection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tickmark import t1_history_daily as daily


class DailyHistoryTests(unittest.TestCase):
    def test_comparable_returns_and_actions(self):
        raw = ("ABC", "one", "as_traded")
        scaled = ("ABC", "other", "vendor_split_adjusted")
        p = {raw:(100.,0.,1.), scaled:(50.,0.,1.)}
        self.assertAlmostEqual(daily._member_return(p, {raw:(50.,1.,2.)}), .02)
        self.assertAlmostEqual(daily._member_return(p, {scaled:(51.,0.,2.)}), .02)
        self.assertIsNone(daily._member_return(p, {scaled:(51.,1.,2.)}))
        self.assertIsNone(daily._member_return(p, {("ABD","one","as_traded"):(62.,0.,1.)}))
        self.assertIsNone(daily._member_return({raw:None}, {raw:(100.,0.,1.)}))

    def test_yesterdays_breadth_uses_today_membership(self):
        key = ("A","f","as_traded")
        dates = ["2024-03-01","2024-03-04","2024-03-05"]
        key_b = ("B","f","as_traded")
        quotes = {("A",dates[0]):{key:(10.,0.,1.)}, ("A",dates[1]):{key:(11.,0.,1.)},
                  ("B",dates[0]):{key_b:(10.,0.,1.)}, ("B",dates[1]):{key_b:(9.,0.,1.)},
                  ("A",dates[2]):{key:(1000.,0.,1.)}}
        members = {dates[2]:{"A":"XLK","B":None,"C":"XLF"}}
        with patch.object(daily, "_etfs", return_value={}), patch.object(daily, "_native",return_value=[]), \
                patch.object(daily, "_native_year",return_value=quotes) as scan:
            _, result, audit = daily.load_daily(Path("."),dict.fromkeys(dates),members)
        scan.assert_called_once_with([], dates[0], dates[1], unittest.mock.ANY)
        self.assertAlmostEqual(result[dates[2],None][0], .5)
        self.assertAlmostEqual(result[dates[2],None][1], .1)
        self.assertEqual(result[dates[2],"XLK"], (1.,0.,1))
        self.assertNotIn((dates[2],"XLF"), result)
        self.assertEqual(audit["missing_member_decision_days"],1)

    def test_skip_mixed_partition_before_payload(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with TemporaryDirectory() as tmp:
            base=Path(tmp)/"美股日线"/"2025"
            base.mkdir(parents=True)
            pq.write_table(pa.table({"date":["2025-01-02","2025-03-01"]}),base/"2024Q4.parquet")
            with self.assertRaisesRegex(ValueError, "mixed-boundary"):
                daily._native(Path(tmp),"2025-02-01")
        self.assertFalse(daily._valid_price(10., 11., 8., 11.01, 5))
        self.assertTrue(daily._valid_price(10., 11., 8., 9., 0))
