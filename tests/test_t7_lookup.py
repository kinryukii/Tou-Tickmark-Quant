import hashlib
import io
import unittest
import zipfile

from tickmark import t7_lookup as lookup


DAY = "2021-01-05"
URL = f"https://www.dropbox.com/scl/fo/{lookup.FOLDER}/synthetic/2021/20210105.zip?rlkey=test&dl=1"


class Reply(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status, self.headers = status, headers


class Source:
    def __init__(self, status=206):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for symbol in ("AAA", "BBB"):
                z.writestr(f"20210105/{symbol[0]}/{symbol}.csv", symbol.encode() * 100)
        self.archive = out.getvalue()
        self.status = status
        self.ranges = []

    def open(self, req, timeout):
        spec = req.headers["Range"].split("=")[1]
        size = len(self.archive)
        first, end = spec.split("-")
        lo, hi = (int(first), int(end)) if first else (size-int(end), size-1)
        self.ranges.append((lo, hi))
        reply = Reply(self.archive[lo:hi+1], self.status, {"Content-Length": str(hi-lo+1),
                      "Content-Range": f"bytes {lo}-{hi}/{size}", "ETag": "synthetic"})
        self.last_reply = reply
        return reply


class TestLookup(unittest.TestCase):
    def test_selected_data_matches_raw_source(self):
        source = Source()
        sha = hashlib.sha256(b"AAA" * 100).hexdigest()
        budget = lookup.QueryBudget(4096, 8)
        mini, report = lookup.query_day(URL, DAY, ["AAA", "ABSENT"], budget=budget,
                                        expected_sha256={"AAA": sha}, _opener=source)
        with zipfile.ZipFile(io.BytesIO(mini)) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(z.namelist(), ["20210105/A/AAA.csv"])
            self.assertEqual(z.read(z.namelist()[0]), b"AAA"*100)
        self.assertEqual(report["missing"], ["ABSENT"])
        self.assertEqual(report["members"]["AAA"]["sha256"], sha)
        self.assertEqual(report["network_bytes"], budget.bytes_used)
        self.assertLess(budget.bytes_used, len(source.archive))
        with self.assertRaisesRegex(ValueError, "checksum"):
            lookup.query_day(URL, DAY, ["AAA"], budget=budget, expected_sha256={"AAA": "0"*64}, _opener=source)

    def test_full_body_closed_and_job_budget_persists(self):
        source = Source(status=200)
        budget = lookup.QueryBudget(10000, 1)
        with self.assertRaisesRegex(ValueError, "HTTP 206"):
            lookup.query_day(URL, DAY, ["AAA"], budget=budget, _opener=source)
        self.assertTrue(source.last_reply.closed)
        self.assertEqual(budget.bytes_used, 0)
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            lookup.query_day(URL, DAY, ["AAA"], budget=budget, _opener=source)
        with self.assertRaisesRegex(ValueError, "approved"):
            lookup.query_day(URL.replace("www.dropbox.com", "dropbox.com.example.org"), DAY,
                             ["AAA"], budget=budget, _opener=source)
        self.assertEqual(len(source.ranges), 1)