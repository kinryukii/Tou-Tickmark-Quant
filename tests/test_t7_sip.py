import csv
import io
import tempfile
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from tickmark import t7_sip

DAYS = ["2020-01-02","2020-01-03","2020-01-06"]
BASE = {**dict(asset="SYN000001", asset_type="stock", trade_eligible=True),
        "published_at":"2019-12-31T22:00:00+00:00"}


class Roster:
    def __init__(self):
        self.sessions = {}
        for day in DAYS:
            op = datetime.fromisoformat(day+"T14:30:00+00:00")
            self.sessions[day] = SimpleNamespace(open_at=op, close_at=op+timedelta(minutes=50))

    def members_at(self, day, clock):
        return {"ABC":BASE, "ZZZ":{**BASE,"asset":"SYN000002"}}


def ticker_day(day, *, shock=1, missing=None, omit_total=False, misdate=None, missing_volume=None):
    buf = io.StringIO(newline="")
    cols = ["Date","Ticker","SecId","TimeBarStart",*t7_sip.OHLC,"Volume","FinraVolume","CancelSize"]
    if not omit_total:
        cols.append("TotalVolume")
    writer = csv.DictWriter(buf, cols)
    writer.writeheader()
    for i in range(50):
        if i==missing:
            continue
        vol = 3 * (shock if i>=30 else 1)
        row = dict(Date=(misdate or day).replace("-",""), Ticker="ABC", SecId="100",
                   TimeBarStart=f"{9+(30+i)//60:02d}:{(30+i)%60:02d}", FirstTradePrice=100,
                   HighTradePrice=102,LowTradePrice=99,LastTradePrice=101,Volume=vol,
                   FinraVolume=vol,CancelSize=2)
        if not omit_total:
            row["TotalVolume"] = vol*2
        if i == missing_volume:
            row.update(Volume=None, FinraVolume=None)
            if not omit_total:
                row["TotalVolume"] = None
        writer.writerow(row)
    return buf.getvalue()


class QueryRoster:
    def __init__(self, days, outside=()):
        self.sessions = {}
        self.outside = set(outside)
        for day in days:
            op = datetime.fromisoformat(day + "T14:30:00+00:00")
            self.sessions[day] = SimpleNamespace(open_at=op, close_at=op + timedelta(minutes=50))

    def members_at(self, day, clock):
        return {"OTHER": BASE} if day in self.outside else {"AAPL": BASE, "OTHER": {**BASE, "asset": "SYN000002"}}


class SipTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.zip = Path(tmp.name)/"source.zip"
        self.roster = Roster()

    def write(self, *, second=None, extra_name=None):
        with zipfile.ZipFile(self.zip,"w") as outer:
            for day in DAYS:
                raw = io.BytesIO()
                with zipfile.ZipFile(raw,"w",zipfile.ZIP_DEFLATED) as inner:
                    text = ticker_day(day,**(second or {})) if day==DAYS[1] else ticker_day(day)
                    inner.writestr(day.replace("-","")+"/A/ABC.csv",text)
                    if extra_name and day==DAYS[0]:
                        inner.writestr(extra_name,"unadmitted payload")
                outer.writestr(day[:4]+"/"+day.replace("-","")+".zip",raw.getvalue())

    def sample(self, **options):
        return list(t7_sip.iter_samples(self.zip,self.roster,delivery_id="synthetic",cutoff="2022-01-01",**options))

    def test_same_pit_features_and_printed_market_shares(self):
        self.write()
        counts = {}
        rows = self.sample(coverage=counts)
        self.assertEqual((len(rows),counts["fit_eligible_windows"],counts["by_year"]["2020"]["decision_windows"]),(6,2,6))
        self.assertEqual(counts["absent_from_provider_symbol_sessions"],3)
        r = rows[2]
        self.assertEqual(r["features"][7],29)
        self.assertEqual((r["y"],r["simple_baseline"],r["cancel_shares"],r["cancel_reported_minutes"]),(60,60,20,10))
        self.assertGreater(r["label_available_at"],r["end_at"])
        self.assertEqual(rows[3]["volume_status"],"missing")
        self.write(second=dict(shock=5,omit_total=True))
        changed = self.sample()[2]
        self.assertEqual(changed["y"],300)
        self.assertEqual(changed["features"],r["features"])
        self.assertEqual(changed["simple_baseline"],r["simple_baseline"])

    def test_incomplete_day_and_archive_boundary(self):
        self.write(second=dict(missing=33))
        rows = self.sample()
        self.assertEqual(rows[2]["volume_status"],"missing")
        self.assertEqual(rows[4]["missing_reason"],"prior_session_daily_unavailable")
        self.write(second=dict(missing_volume=33))
        row = self.sample()[2]
        self.assertEqual((row["volume_status"], row["cancel_shares"], row["cancel_reported_minutes"]),
                         ("missing", 20, 10))
        self.write(extra_name="20260101/A/ABC.csv")
        with self.assertRaisesRegex(ValueError,"outside admitted"):
            next(t7_sip.iter_samples(self.zip,self.roster,delivery_id="x",cutoff="2022-01-01"))
        self.write(second=dict(misdate="2020-01-07"))
        with self.assertRaisesRegex(ValueError,"disagrees"):
            self.sample()

    def test_explicit_zero_and_prefix(self):
        self.write(second=dict(shock=0))
        rows=self.sample()
        self.assertEqual((rows[2]["volume_status"],rows[2]["y"]),("zero",0))
        self.assertEqual(len(self.sample(dates=DAYS[:2])),4)
        with self.assertRaisesRegex(ValueError,"chronological"):
            self.sample(dates=DAYS[1:])


    def test_query_uses_complete_calendar_and_reads_only_mapped_aapl(self):
        # Synthetic exchange calendar, with two skipped blocks on either side of the lookback.
        start = datetime(2020, 1, 2)
        days = [(start + timedelta(days=i)).date().isoformat() for i in range(50)
                if (start + timedelta(days=i)).weekday() < 5]
        roster = QueryRoster(days, outside=[days[3]])
        selected = [days[i] for i in (0, 1, 3, 5, 26, 27)]
        calls = []
        def read_day(day):
            calls.append(day)
            buf = io.BytesIO()
            stamp = day.replace("-", "")
            with zipfile.ZipFile(buf, "w") as inner:
                inner.writestr(stamp+"/A/AAPL.csv", ticker_day(day).replace("ABC", "AAPL"))
                # This valid member name contains deliberately invalid data. Query mode may never open it.
                inner.writestr(stamp+"/O/OTHER.csv", "not a quote file")
            return buf.getvalue()
        counts = {}
        out = list(t7_sip.iter_query_samples(read_day, roster, active_days=selected,
                   delivery_id="synthetic-query",cutoff="2022-01-01",coverage=counts))
        self.assertEqual(calls, [day for day in selected if day != days[3]])
        self.assertEqual([r["ticker"] for r in out], ["AAPL"] * len(calls))
        self.assertIsNotNone(out[1]["features"])
        self.assertEqual((out[2]["missing_reason"],out[2]["simple_baseline"]), ("prior_session_daily_unavailable",60))
        self.assertEqual((out[3]["missing_reason"],out[3]["simple_baseline"]), ("prior_session_daily_unavailable",None))
        self.assertEqual(out[-1]["features"][3],1)
        self.assertEqual(out[-1]["features"][7],29)
        self.assertEqual((counts["query_scheduled_sessions"],counts["query_roster_excluded_sessions"]),(6,1))
        for invalid in ([], [days[1],days[0]], [days[0],days[0]], ["2021-08-07"], ["2026-01-01"]):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "chronological"):
                list(t7_sip.iter_query_samples(lambda d: self.fail("premature read"), roster, active_days=invalid,
                                               delivery_id="x",cutoff="2022-01-01"))


    def test_multi_query_preserves_history_and_membership_then_audits_sources(self):
        import hashlib
        import zlib

        from tickmark import t7_fit, t7_samples
        from tools.t7_query_audit import audit

        days = ["2021-01-" + n for n in ("04", "05", "06", "07", "08", "11", "12", "13")]
        roster = QueryRoster(days, outside=[days[0]])
        schedule = {d: ("AAPL", "OTHER", "ABSENT") for d in days}
        coverage = {"queries": {}, "previously_exposed_oof_dates": [days[-1]]}
        payloads = {}

        def daily(day):
            out = io.BytesIO()
            members = {}
            cur = roster.members_at(day, "")
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
                for ticker in cur:
                    csv_data = ticker_day(day, shock=1 if ticker=="AAPL" else 2).replace(",ABC,", ","+ticker+",").encode()
                    archive.writestr(day.replace("-", "")+"/"+ticker[0]+"/"+ticker+".csv", csv_data)
                    members[ticker] = {"sha256":hashlib.sha256(csv_data).hexdigest(),
                                       "crc32":f"{zlib.crc32(csv_data):08x}"}
            payloads[day] = out.getvalue()
            coverage["queries"][day] = {"url":day,"members":members,"source_size":len(out.getvalue()),
                                        "asset_by_ticker":{t:m["asset"] for t,m in cur.items()}}
            return payloads[day]

        kw = dict(active_days=days,delivery_id="synthetic-multi",cutoff="2022-01-01",
                  coverage=coverage,symbols=schedule)
        rows = list(t7_sip.iter_query_samples(daily,roster,**kw))
        self.assertEqual([r["ticker"] for r in rows if r["session"]==days[0]], ["OTHER"])
        eligible = {r["ticker"]:r for r in rows if r["session"]==days[3]}
        self.assertEqual(eligible["AAPL"]["simple_baseline"],60)
        self.assertEqual(eligible["OTHER"]["simple_baseline"],120)
        self.assertEqual(eligible["AAPL"]["y"],60)
        self.assertEqual(eligible["OTHER"]["y"],120)
        self.assertTrue(all(r["features"] is not None for r in eligible.values()))
        with self.assertRaisesRegex(ValueError,"exact active"):
            list(t7_sip.iter_query_samples(daily,roster,**(kw | {"symbols":{}})))
        with self.assertRaisesRegex(ValueError,"duplicate"):
            list(t7_sip.iter_query_samples(daily,roster,**(kw | {"symbols":("AAPL","AAPL")})))

        recipe = dict(feature_names=list(t7_samples.FEATURES), feature_version=t7_sip.FEATURE_VERSION,
                      label_version=t7_sip.LABEL_VERSION, baseline_lookback=20,
                      sampling_implementation="synthetic-multi-query")
        fit = t7_fit.fit(lambda:iter(rows), self.zip.parent/"training", self.zip.parent/"results",
                         delivery_id="synthetic-multi",cutoff=kw["cutoff"],min_train_dates=4,fold_dates=2,
                         sample_recipe=recipe, participation_rate=.1, source_coverage=coverage)

        called = []
        def query(url, day, expected):
            called.append((day,tuple(sorted(expected))))
            source = coverage["queries"][day]
            self.assertEqual(expected,{k:v["sha256"] for k,v in source["members"].items()})
            return payloads[day],dict(source,network_bytes=len(payloads[day]))

        receipt = audit(fit["report"],query,members_at=roster.members_at)
        self.assertEqual(called,[(days[4],("AAPL","OTHER")), (days[6],("AAPL","OTHER"))])
        self.assertEqual(receipt["remaining_oof_dates"],3)
        self.assertEqual(receipt["remaining_oof_paired"]["model"]["rows"],6)
        self.assertEqual(receipt["counts"]["oof_rows"],8)
        self.assertEqual(len(receipt["official_source_checks"]),4)
        self.assertEqual(sum(r["source_windows_verified"] for r in receipt["official_source_checks"]),4)
        # A wrong PIT identity must be rejected even if the numerical forecast and label match.
        def swapped(day, instant):
            original = roster.members_at(day, instant)
            return dict(original, AAPL=original["OTHER"])
        with self.assertRaisesRegex(ValueError,"PIT source/security identity"):
            audit(fit["report"],query,members_at=swapped)

        # The original AAPL-only artifact recorded neither a symbol schedule nor exposure metadata.
        legacy_cov = {"queries":{}}
        def legacy_day(day):
            full = daily(day)
            out = io.BytesIO()
            member = day.replace("-","")+"/A/AAPL.csv"
            with zipfile.ZipFile(io.BytesIO(full)) as source, zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as dest:
                dest.writestr(member,source.read(member))
            meta = coverage["queries"][day]["members"]["AAPL"]
            legacy_cov["queries"][day] = dict(members={"AAPL":meta},url=day,source_size=len(out.getvalue()))
            return out.getvalue()

        legacy = t7_fit.fit(lambda:t7_sip.iter_query_samples(legacy_day,roster,active_days=days,
                                      delivery_id="synthetic-legacy",cutoff=kw["cutoff"]),
                            self.zip.parent/"legacy-training",self.zip.parent/"legacy-results",
                            delivery_id="synthetic-legacy",cutoff=kw["cutoff"],min_train_dates=4,fold_dates=2,
                            sample_recipe=recipe,participation_rate=.1,source_coverage=legacy_cov)
        def legacy_query(url,day,expected):
            data = legacy_day(day)
            rec = legacy_cov["queries"][day]
            self.assertEqual(expected,rec["members"]["AAPL"]["sha256"])
            return data,dict(rec,network_bytes=len(data))
        check = audit(legacy["report"],legacy_query,members_at=roster.members_at)
        self.assertEqual(len(check["official_source_checks"]),2)
        self.assertEqual(check["official_source_checks"][0]["ticker"],"AAPL")
