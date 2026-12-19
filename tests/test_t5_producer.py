"""Exercise one holding from registered upstream fits through the public T5 reader."""
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tickmark import storage, t5_data, t5_oof, t5_producer, t5_reconstruct
from tickmark.layout import Layout
from test_t5_oof import write_upstream_runs
from test_t5_replay import START, example


class ProducerTest(unittest.TestCase):
    def setUp(self):
        self.opening, paired = example()
        self.review = datetime.fromisoformat(START)
        self.sessions, self.prices = {}, {}
        date = self.review - timedelta(days=40, hours=1)
        while date <= self.review + timedelta(days=1):
            if date.weekday() < 5:
                day = date.date().isoformat()
                close = date + timedelta(hours=6, minutes=30)
                self.sessions[day] = (date, close)
                self.prices["A", day] = [dict(session=day, asset="A", tri_close=100+len(self.sessions),
                                               published_at=close.isoformat(), price_basis="as_traded",
                                               currency="USD", action_source="actions")]
            date += timedelta(days=1)
        days = list(self.sessions)
        successor = dict(zip(days,days[1:]))
        self.clocks = t5_reconstruct.clock_pairs(self.sessions, successor)
        self.clock = next(c for c in self.clocks if c[1] == self.review)
        opened = self.sessions[self.clock[0]][0]
        bars = []
        for i in range(60):
            start = opened + timedelta(minutes=i)
            end = start + timedelta(minutes=1)
            bars.append(dict(asset="A", source=paired["sources"]["minute"], session=self.clock[0],
                             start_at=start.isoformat(), end_at=end.isoformat(), published_at=end.isoformat(),
                             status="observed", open=99, close=100, volume=2))
        del paired["decision_at"], paired["end_at"]
        self.args = dict(**paired, sessions=self.sessions, prices=self.prices, bars=bars, oof=None,
                         market="SPY", sector="XLK", session_days=days)

    def test_registered_predictions_through_reader(self):
        for historical in (False, True):
            with self.subTest(historical=historical):
                self._publish_and_read(historical)

    def _publish_and_read(self, historical):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            project = Layout(**{key: root / key for key in ("source", "data", "training", "results", "analysis", "formal")})
            first = datetime.fromisoformat("2023-12-27T21:05:00+00:00")
            ids, feeds, _ = write_upstream_runs(project, first, asset="A", historical_replay=historical)
            args = dict(self.args, historical_replay=historical)
            if historical:
                end_at = self.clock[2]
                def bar(at, quote):
                    end = at + timedelta(minutes=1)
                    return dict(asset="A", session=at.date().isoformat(), source=self.args["sources"]["minute"],
                                status="observed", start_at=at.isoformat(), end_at=end.isoformat(),
                                published_at=end.isoformat(), open=quote["price"], volume=quote["volume"],
                                settle_at=end.isoformat(), evidence=quote["evidence"])
                endpoint = (end_at + timedelta(minutes=1)).isoformat()
                args.update(now_quote=bar(self.review, args["now_quote"]), next_quote=bar(end_at, args["next_quote"]),
                            coverage=dict(args["coverage"], end_at=endpoint, available_at=endpoint))
            with t5_oof.OOFJoin(project, "engineering", run_ids=ids, delivery_ids=feeds, cutoff="2025-01-01",
                                historical_replay=historical) as oof:
                raw = t5_producer.reconstruct_review(self.clock, self.opening, **dict(args, oof=oof))
            self.assertEqual((raw["missing_reason"], raw["label_missing_reason"]), ("",""))
            self.assertEqual(set(raw["oof"]), set(t5_data.TARGETS))
            from tickmark import t5_publish
            shared = project.path("training", "engineering", "fixtures", "t5-source")
            output = shared / "T5"
            start, end = min(self.sessions), max(self.sessions)
            cal = shared / "training-input" / "calendar" / f"{start}_{end}_{end}.csv"
            cal.parent.mkdir(parents=True)
            with cal.open("w", encoding="utf8") as stream:
                stream.write("session,open_at,close_at\n")
                for day,(op,cl) in self.sessions.items():
                    stream.write(f"{day},{op.isoformat()},{cl.isoformat()}\n")
            entry = dict(path=cal.relative_to(shared).as_posix(), first=start, last=end,
                         last_knowledge_date=end, sha256=storage.file_hash(cal), sessions=len(self.sessions))
            evidence = shared / "T4" / "sources.json"
            evidence.parent.mkdir()
            storage.write(evidence, dict(shared_calendar={"parts":[entry]},development_end_exclusive="2025-01-01"))
            from types import SimpleNamespace
            t5_reconstruct.prepare_calendar(SimpleNamespace(data=shared), "2025-01-01")
            sources = dict(self.args["sources"], calendar=t5_publish.calendar_receipt(output)["source_identity"])
            def records(oof):
                yield t5_producer.reconstruct_review(self.clock, self.opening, **dict(args, oof=oof, sources=sources))
            spec = dict(version="test",sources=sources,upstream=ids,upstream_deliveries=feeds,
                        domain_bounds=(start,end,end,"2025-01-01"), population_id="engineering-census", scope="engineering",
                        historical_rules={"settlement": "synthetic minute end"} if historical else None)
            manifest_name = t5_data.HISTORICAL_MANIFEST if historical else t5_data.MANIFEST
            with self.assertRaisesRegex(ValueError,"census"):
                t5_publish.publish_reviews(project, records, expected_rows=2, **spec)
            self.assertFalse((output / manifest_name).exists())
            saved = t5_publish.publish_reviews(project, records, expected_rows=1, **spec)
            self.assertEqual(saved, t5_publish.publish_reviews(project, lambda _: self.fail("duplicate"),
                                                               expected_rows=1, **spec))
            self.assertEqual(saved["kind"],"synthetic")
            cooked, = t5_data.iter_t5(output, shared_root=shared, historical_replay=historical)
            self.assertEqual(len(cooked["features"]), len(t5_data.FEATURES))
            self.assertAlmostEqual(cooked["y"],79.92)
            self.assertEqual(cooked["features"][3],6000.0)

    def test_gaps_preserve_state_and_label_independently(self):
        args = {**self.args,"prices":None,"bars":None}
        row = t5_producer.reconstruct_review(self.clock,self.opening,**args)
        self.assertEqual(row["state"]["quantity"], "10")
        for key in ("daily","minute","T1","T2","T3"):
            self.assertIn(key, row["missing_reason"])
        self.assertIsNotNone(row["paths"])
        row = t5_producer.reconstruct_review(self.clock,self.opening,**{**self.args,"now_quote":None})
        self.assertIsNotNone(row["daily"])
        self.assertIsNotNone(row["minute"])
        self.assertIsNone(row["paths"])
        self.assertTrue(row["label_missing_reason"])

    def test_final_session_and_corrupt_evidence(self):
        last = next(c for c in self.clocks if c[2] is None)
        self.opening.advance([],as_of=last[1])
        row = t5_producer.reconstruct_review(last,self.opening,**{**self.args,"bars":None})
        self.assertIsNone(row["paths"])
        self.assertEqual(row["label_missing_reason"],"no_next_session_in_delivery")
        self.assertEqual(row["state"]["quantity"],"10")
        self.args["sources"] = {**self.args["sources"],"account":"wrong-history"}
        with self.assertRaisesRegex(ValueError,"account"):
            t5_producer.reconstruct_review(last,self.opening,**self.args)
