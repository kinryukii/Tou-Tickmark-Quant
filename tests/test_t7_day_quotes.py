"""Bounded request and identity rules, without a network or provider credential."""
import unittest

from tickmark import t7_day_quotes as quotes


class DayBarTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(first="2024-01-02", last="2024-01-04", cutoff="2026-01-01", provider=quotes.URL)
        self.data = dict(code="EX", market=105, name="Example", klines=["2024-01-02,10,11", "2024-01-04,12,13"])

    def test_original_and_separate_clocks(self):
        params = quotes._request(self.plan, "105.EX")
        self.assertEqual((params["beg"],params["end"],params["fqt"]), ("20240102","20240104",0))
        self.assertEqual(params["fields2"],"f51,f52,f53")
        result = quotes.parse(self.plan,"105.EX",dict(data=self.data))
        self.assertEqual(result,[["2024-01-02",10,11],["2024-01-04",12,13]])

    def test_bad_units_dates_order_and_identity(self):
        for lines in (["2026-01-01,12,11"],["2024-01-02,nan,10"],self.data["klines"][::-1],
                      self.data["klines"]*2,["2024-01-02,10,0"]):
            with self.assertRaises(ValueError):
                quotes.parse(self.plan,"105.EX",dict(data=dict(self.data,klines=lines)))
        with self.assertRaises(ValueError):
            quotes.parse(self.plan,"106.EX",dict(data=self.data))
        with self.assertRaises(ValueError):
            quotes._request(dict(self.plan,last="2026-01-01"),"105.EX")
