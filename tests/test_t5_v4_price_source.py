import unittest
from tickmark.t5_v4_price_source import request, normalized, ranked, FIRST, LAST


class SourceWitnessTests(unittest.TestCase):
    def test_public_payload_is_bounded(self):
        spec = request("ACT")
        self.assertEqual(spec["params"]["startDate"],FIRST)
        self.assertEqual(spec["params"]["endDate"],LAST)
        self.assertEqual(set(spec),{"endpoint","params"})
        for bad in ["ACT?","../A","A B","", "A/B"]:
            with self.assertRaises(ValueError):
                request(bad)

    def test_ranking_enforces_unique_symbols_and_legacy(self):
        order = dict(A=4,B=3,C=2,D=2,E=9,F=5,G=12)
        names = dict(A={"XA"},B={"XB"},C={"XC"},D={"XD"},E={"XE","XX"},F={"XF"},G={"XG"})
        ids = {f"X{i}":{i} for i in order}
        ids["XF"]={"F","prior"}
        item = ranked(order,names,ids,{"G":"old"})
        self.assertEqual([x["cusip"] for x in item["selected"]],list("ABCD"))
        self.assertEqual(set(item["excluded"]),set("EFG"))

    def test_future_or_bad_row_refused(self):
        row = dict(date=LAST,open=23,close=24,volume=200,divCash=0,splitFactor=1)
        self.assertEqual(normalized("ACT",[row])[0]["session"],LAST)
        for bad in [dict(date="2026-01-01"),dict(volume=0),dict(splitFactor=0),dict(open=-1),dict(volume=0.5)]:
            with self.assertRaises(ValueError):
                normalized("ACT",[dict(row,**bad)])
        with self.assertRaises(ValueError):
            normalized("ACT",[row,row])
