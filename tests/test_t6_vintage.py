"""As-published sample tests with delayed releases, unavailable bars and a split bridge."""
from datetime import date, datetime, time, timedelta, timezone
import unittest

from tickmark import t6_vintage as vintage


def market(start=date(2025, 1, 2)):
    days = []
    while len(days) < 67:
        if start.weekday() < 5:
            days.append(str(start))
        start += timedelta(days=1)
    def clock(day, hour, minute=0):
        return datetime.combine(date.fromisoformat(day), time(hour, minute), timezone.utc).isoformat()
    sessions = {d: (clock(d, 14, 30), clock(d, 21), clock(d, 21, 5)) for d in days}
    member = {"published_at": sessions[days[0]][0], "valid_from": days[0], "valid_to": days[-1],
              "sector": "technology", "benchmark": "PEER"}
    prices = {}
    for i, d in enumerate(days):
        # Split effective at session 34, while the decision at 35 only knows session 32.
        multiple = 2 if i >= 34 else 1
        for name in ("A", "PEER"):
            level = (100.0 + i / 10) / multiple
            if name == "PEER":
                level /= 2
            delay = 3 if name == "A" and 33 <= i <= 35 else 0
            pub = sessions[days[min(i+delay, len(days)-1)]][1]
            prices[name, d] = [dict(published_at=pub, open=level, high=level+2/multiple,
                                    low=level-1/multiple, close=level, volume=100+i,
                                    split_ratio=2. if i == 34 else 1.)]
    valid = {"asset": "A", "source_symbol": "AAA", "upstream_lfs_sha256": "a"*64, "tape_sha256": "b"*64,
             "minute_count": 100, "expected_minutes":390, "features": [.001,.004,.015,100/390]}
    minutes = {"A":[{**valid, "observation_session": days[26], "available_at_utc": sessions[days[35]][1]},
                    {**valid, "observation_session": days[30], "available_at_utc": sessions[days[37]][1]}]}
    return days, sessions, {"A":[member], "B":[member]}, prices, minutes


class VintageSamplesTest(unittest.TestCase):
    def setUp(self):
        self.days, self.sessions, self.members, self.prices, self.minutes = market()

    def rows(self, first, last, cutoff="2026-01-01", **kwargs):
        return vintage.prepare_vintage(self.sessions, self.members, self.prices, self.minutes,
            first_decision=self.days[first],last_decision=self.days[last],delivery_id="synthetic-vintage",
            cutoff=cutoff, **kwargs)

    def test_pit_inputs_lag_split_and_full_population(self):
        days = self.days
        rows = self.rows(34, 37)
        self.assertEqual(len(rows), 8)
        own = [r for r in rows if r["asset"] == "A"]
        self.assertIsNone(own[0]["features"])
        r = own[1]
        self.assertEqual(r["reference_session"],days[32])
        self.assertEqual(r["daily_session"],days[32])
        self.assertEqual(r["minute_session"],days[26])
        self.assertEqual(r["features"][-3:],[r["reference_age_days"],r["daily_age_days"],r["minute_age_days"]])
        delta = (date.fromisoformat(days[35])-date.fromisoformat(days[26])).days
        self.assertEqual(r["minute_age_days"],delta)
        self.assertEqual(r["minute_source"],"AAA")
        self.assertLessEqual(r["features_available_at"],r["decision_at"])
        # Earliest realized high/low are measured in stale pre-split reference units.
        ref = self.prices["A",days[32]][0]["close"]
        self.assertAlmostEqual(r["upside"],(100+4+2)/ref-1)
        self.assertAlmostEqual(r["downside"],(100+3.6-1)/ref-1)
        self.assertEqual(own[3]["minute_session"],days[30])
        self.assertTrue(all(row["features"] is None for row in rows if row["asset"]=="B"))

    def test_first_complete_tail_version_and_rolling_maturity(self):
        d = self.days
        # Separate publication clocks for the two sides of one future bar.
        initial = self.prices["A",d[40]][0]
        revised = {**initial,"published_at":self.sessions[d[43]][1],
                   "high":100.0,"low":.05}
        initial["high"] = None
        self.prices["A",d[40]].append(revised)
        own = next(r for r in self.rows(35,35) if r["asset"]=="A")
        lo = next(vintage.output_rows([own],"downside"))
        hi = next(vintage.output_rows([own],"upside"))
        self.assertEqual(lo["label_available_at"],self.sessions[d[40]][1])
        self.assertEqual(hi["label_available_at"],self.sessions[d[43]][1])
        self.assertGreater(lo["y"],-.1)
        self.assertNotEqual(lo["label_version"], hi["label_version"])
        initial["low"] = None
        self.prices["A",d[40]].pop()
        own = next(r for r in self.rows(35,35) if r["asset"]=="A")
        self.assertIsNone(own["downside"])
        self.assertTrue(own["label_missing_reason"])
        # Fewer than 20 actually published historic outcomes must leave the baseline empty.
        for i in range(5,36):
            self.prices["A",d[i]][0]["published_at"] = self.sessions[d[55]][1]
        own = next(r for r in self.rows(35,35) if r["asset"]=="A")
        self.assertEqual(own["baselines"],{"downside":None,"upside":None})

    def test_independent_daily_features_and_point_in_time_ewma(self):
        import numpy as np

        d = self.days
        self.minutes.clear()
        history = [r for r in self.rows(20, 53) if r["asset"] == "A"]
        old = next(r for r in self.rows(58, 58) if r["asset"] == "A")
        row = next(r for r in self.rows(58, 58, study_features=True) if r["asset"] == "A")
        self.assertEqual({k: row[k] for k in old}, old)
        self.assertNotIn("daily_features", old)
        self.assertIsNone(row["features"])
        self.assertEqual(len(row["daily_features"]), 6)
        self.assertEqual(row["daily_features"][-2:], [0, 0])
        self.assertLessEqual(row["daily_features_available_at"], row["decision_at"])
        self.assertIn("minute", row["missing_reason"])
        self.assertEqual(row["daily_missing_reason"], "")

        def volatility(origin):
            end = d.index(origin["reference_session"])
            if end < 20:
                return None
            bars = [self.prices["A", day][0] for day in d[end-20:end+1]]
            if any(bar["published_at"] > origin["decision_at"] for bar in bars):
                return None
            returns = [right["close"] * right["split_ratio"] / left["close"] - 1
                       for left, right in zip(bars, bars[1:])]
            return np.average(np.square(returns), weights=.94 ** np.arange(19, -1, -1)) ** .5

        for direction, field, q in (("downside", "ewma_baseline_down", .1), ("upside", "ewma_baseline_up", .9)):
            normalized = []
            for origin in history:
                scale = volatility(origin)
                mature = origin["label_available_by_output"].get(direction)
                if scale and mature and mature <= row["decision_at"]:
                    normalized.append(origin[direction] / scale)
            self.assertGreaterEqual(len(normalized), 20)
            expected = volatility(row) * np.quantile(normalized, q)
            self.assertAlmostEqual(row[field], expected)

        original = self.prices["A", d[40]][0]
        self.prices["A", d[40]].append({**original, "published_at": self.sessions[d[60]][1],
                                       "close": original["open"] * .5, "low": original["open"] * .4})
        self.prices["A", d[59]][0]["high"] *= 10
        changed = next(r for r in self.rows(58, 58, study_features=True) if r["asset"] == "A")
        self.assertGreater(changed["upside"], row["upside"])
        for field in ("daily_features", "baselines", "ewma_baseline_down", "ewma_baseline_up"):
            self.assertEqual(changed[field], row[field])

    def test_zero_volatility_leaves_native_ewma_missing(self):
        for i, day in enumerate(self.days):
            bar = self.prices["A", day][0]
            level = 100. if i < 34 else 50.
            bar.update(open=level, high=level + 2, low=level - 1, close=level)
        row = next(r for r in self.rows(58, 58, study_features=True) if r["asset"] == "A")
        self.assertIsNotNone(row["baselines"]["downside"])
        self.assertIsNotNone(row["baselines"]["upside"])
        self.assertIsNone(row["ewma_baseline_down"])
        self.assertIsNone(row["ewma_baseline_up"])

    def test_cutoff_and_minute_revisions(self):
        days = self.days
        earlier = self.minutes["A"][0]
        self.minutes["A"].append({**earlier, "available_at_utc":self.sessions[days[36]][1],
            "features":None,"missing_reason":"source_revision_invalidated","minute_count":12})
        own = [r for r in self.rows(35,37) if r["asset"]=="A"]
        self.assertTrue(own[0]["minute_ready"])
        self.assertFalse(own[1]["minute_ready"])
        self.assertTrue(own[2]["minute_ready"])
        self.prices["A",days[32]][0]["published_at"]="2026-01-01T00:00:00Z"
        with self.assertRaisesRegex(ValueError,"publication"):
            self.rows(35,37)

    def test_all_available_minute_days_in_last_sixty_sessions(self):
        d = self.days
        r1, r2 = self.minutes["A"]
        r2.update(minute_count=200,features=[.003, .008, .02, 200/390])
        self.minutes["A"].extend([
            {**r1,"observation_session":d[0],"available_at_utc":self.sessions[d[10]][1]},
            {**r1,"observation_session":d[60],"available_at_utc":self.sessions[d[60]][1]},
        ])
        r = next(x for x in self.rows(60,60) if x["asset"]=="A")
        self.assertEqual(r["minute_window_sessions"],60)
        self.assertEqual(r["minute_window_first"],d[1])
        self.assertEqual(r["minute_observed_sessions"],3)
        self.assertEqual(r["minute_window_bars"],400)
        self.assertEqual(r["minute_session_bars"],60*390)
        self.assertEqual([item[1] for item in r["minute_components"]],[d[26],d[30],d[60]])
        self.assertAlmostEqual(r["features"][4],.002)
        self.assertAlmostEqual(r["features"][5],((.004**2+.008**2)/2)**.5)
        self.assertAlmostEqual(r["features"][6],(.015+.02+.015)/3)
        self.assertAlmostEqual(r["features"][7],400/(60*390))
        self.assertEqual(r["minute_age_days"],0)


class VintageDeliveryTest(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import pyarrow as pa
        import pyarrow.parquet as pq
        from tickmark import layout, storage, t6_vintage_delivery as vd

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        project = layout.Layout.from_config(root/"Quant", {
            "data_root":"../Quant-DATA","training_root":"../Quant-TRAINING",
            "results_root":"../Quant-RESULTS","analysis_root":"../Quant-ANALYSIS",
            "formal_test_root":"../Quant-FORMAL-TEST"})
        self.root = project.data
        self.risk = self.root/"T6"
        self.daily, self.minute = self.risk/vd.DAILY, self.risk/vd.MINUTE
        self.daily.mkdir(parents=True)
        self.minute.mkdir()
        days, sessions, members, prices, minutes = market(date(2025,6,2))
        self.days = days
        first, last = days[0], days[-1]
        prices_rows = [dict(row,asset=a,session=d,source_revision="synth-v1",basis_evidence="synth")
                       for (a,d), versions in prices.items() for row in versions]
        peers = [dict(asset="A",valid_from=first,valid_to=last,published_at=sessions[days[36]][0],
                      sector="technology",benchmark="PEER",source_accession="synthetic-accession")]
        files = []
        for filename, rows in (("prices.parquet",prices_rows),("peer_membership.parquet",peers)):
            path = self.daily/filename
            pq.write_table(pa.Table.from_pylist(rows),path)
            files.append(dict(path=filename,sha256=storage.file_hash(path),rows=len(rows),
                              first=first,last=last,last_knowledge_date=last))
        self.daily_manifest=dict(schema=1,kind="real",exclusive_cutoff="2026-01-01",files=files)
        storage.write(self.daily/"manifest.json",self.daily_manifest)
        row = {**minutes["A"][0],"source":"synthetic"}
        month = row["observation_session"][:7]
        name = month+"-g001.jsonl"
        storage.write_lines(self.minute/name,[row])
        self.minute_manifest=dict(schema="t6-lagged-minute-features-v1",kind="real",cutoff_exclusive="2026-01-01",
            feature_names=vd.MINUTE_FEATURES,minimum_observed_minutes=30,source_evidence="../minute-source-index-v1.json",
            chunks=[dict(path=name,sha256=storage.file_hash(self.minute/name),rows=1,usable_rows=1,minute_count=100,
                         assets=1,available_at_utc=row["available_at_utc"])])
        storage.write(self.minute/"manifest.json",self.minute_manifest)
        proof=dict(month=month,remote_row_group=1,month_public_since_utc=row["available_at_utc"],
            upstream_lfs_sha256=row["upstream_lfs_sha256"],source_commit="c"*40,candidates=[
                dict(cusip="A",symbol="AAA",first_day=row["observation_session"],last_day=row["observation_session"],
                     normalized_upstream_sha256="a"*64)])
        storage.write(self.risk/"minute-source-index-v1.json",dict(row_level_verifications=[proof]))
        for target,name,value in (
            (vd.pipeline,"LAYOUT",project),(vd.t6_roster,"inventory",lambda *args:{"cutoff":"2026-01-01"}),
            (vd.t6_roster,"read_calendar",lambda *args:sessions),(vd.t6_roster,"read",lambda *args:(sessions,members))):
            ctx=patch.object(target,name,value)
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_real_interface_checks_registration_coverage_and_source_change(self):
        from unittest.mock import patch
        from tickmark import storage, t6_vintage_delivery as vd

        state = vd.preflight(self.root)
        self.assertTrue(state["ready"],state)
        self.assertEqual(state["first_decision"],self.days[35])
        rows = vd.prepare_t6(self.root,expected_delivery_id=state["delivery_id"])
        before, after = [r for r in rows if r["asset"]=="A"][:2]
        self.assertIsNone(before["features"])  # Sector not published yet.
        self.assertIsNotNone(after["features"])
        self.assertEqual(after["minute_window_bars"],100)
        self.assertEqual(after["delivery_id"],state["delivery_id"])
        reader = vd._minutes
        def change_after_read(*args):
            records = reader(*args)
            storage.write(self.minute/"manifest.json",{**self.minute_manifest, "revision":2})
            return records
        with patch.object(vd,"_minutes",side_effect=change_after_read),self.assertRaisesRegex(ValueError,"changed during"):
            vd.prepare_t6(self.root,expected_delivery_id=state["delivery_id"])
        with self.assertRaisesRegex(ValueError,"after registration"):
            vd.prepare_t6(self.root,expected_delivery_id=state["delivery_id"])

    def test_rejects_physical_boundary_and_tamper(self):
        from tickmark import storage, t6_vintage_delivery as vd

        item = self.daily_manifest["files"][0]
        original = item["last"]
        item["last"]=self.days[5]
        storage.write(self.daily/"manifest.json",self.daily_manifest)
        state=vd.preflight(self.root)
        self.assertFalse(state["ready"])
        self.assertIn("Physical observations",str(state["missing"]))
        item["last"]=original
        storage.write(self.daily/"manifest.json",self.daily_manifest)
        chunk=self.minute/self.minute_manifest["chunks"][0]["path"]
        with chunk.open("ab") as sink:
            sink.write(b" ")
        with self.assertRaisesRegex(ValueError,"immutable input changed"):
            vd.prepare_t6(self.root)
