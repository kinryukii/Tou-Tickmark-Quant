"""Synthetic tests of aligned daily OOF origins, PIT minute features and bounded intake."""
from contextlib import closing
from datetime import timedelta
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from tickmark import data, labels, methods, storage, t1_samples, t3_intraday as t3
from tickmark.t3_intraday_fixture import write_fixture


class T3IntradayTests(unittest.TestCase):
    def test_clock_volume_anchor_and_late_revision(self):
        with tempfile.TemporaryDirectory() as scratch, closing(sqlite3.connect(":memory:")) as db:
            root = write_fixture(Path(scratch) / "fixture", decision_days=4)
            manifest, cutoff, _, parts = t1_samples._delivery(root, data.HARD_STOP, require_cash_basis=False)
            loaded = data._load(root, cutoff, account_fields=False)
            sessions = loaded[2]
            days = sorted(sessions)
            first = days.index(manifest["first_decision"])
            t3._projections(db, parts, sessions, days[first-1:first+4], cutoff, 11)
            i = first + 1
            indices, slot = (i,), 30
            base = next(t3._sample_panels(db, loaded, indices, slot, daily=True))
            row = next(t3._sample_panels(db, loaded, indices, slot, daily=False))
            self.assertEqual(base["decision_at"], sessions[days[i-1]][2])
            self.assertEqual(base["available_at"], row["available_at"])
            self.assertEqual(row["available_at"], row["decision_at"])
            self.assertEqual(row["end_at"], sessions[days[i+4]][1])
            self.assertEqual((base["y"],base["label_available_at"]), (row["y"],row["label_available_at"]))
            self.assertLessEqual(base["features_available_at"], base["decision_at"])
            self.assertLessEqual(row["features_available_at"], row["decision_at"])
            self.assertEqual(len(row["features"]), len(t3.FEATURES))
            self.assertTrue(row["features"][0] != 0)
            # The executable anchor and later outcome can change the label, never the feature at review.
            db.execute("UPDATE bars SET entry=entry*1.1 WHERE asset=? AND day=? AND slot=?",
                       (row["asset"], days[i], slot))
            changed = next(t3._sample_panels(db, loaded, indices, slot, daily=False))
            self.assertNotEqual(changed["y"], row["y"])
            self.assertEqual(changed["features"], row["features"])
            self.assertEqual(changed["features_available_at"], row["features_available_at"])
            prior = data._initial(loaded[4], row["asset"], days[i-1])
            loaded[4][row["asset"], days[i-1]].append(
                {**prior, "tri_close": prior["tri_close"] * 10, "published_at": row["decision_at"]})
            self.assertEqual(base["features"], next(t3._sample_panels(db, loaded, indices, slot, daily=True))["features"])
            read = t3.minutes._quotes
            def with_zero_open(path, **kwargs):
                for clock, quote in read(path, **kwargs):
                    if kwargs["asset"] == row["asset"] and clock == labels.timestamp(sessions[days[i]][0]):
                        quote = {**quote, "volume": 0}
                    yield clock, quote
            with closing(sqlite3.connect(":memory:")) as missing_db, patch.object(
                    t3.minutes, "_quotes", side_effect=with_zero_open):
                t3._projections(missing_db, parts, sessions, days[i-1:i+1], cutoff, 17)
                missing = next(t3._sample_panels(missing_db, loaded, indices, slot, daily=False))
                self.assertIsNone(missing["features"])
                self.assertIsNotNone(missing["y"])
            invalid = dict(base, fold=1, prediction=.02, missing_reason="",
                           available_at=sessions[days[i]][0])
            with self.assertRaisesRegex(ValueError, "same executable origin"):
                labels.intraday_residual(row, invalid)

    def test_boundaries_checked_before_payload(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = write_fixture(Path(scratch) / "fixture", decision_days=2)
            self.assertTrue(t3.preflight(root)["ready"])
            filename = root / t1_samples.T1_MINUTES
            sidecar = storage.read(filename)
            sidecar["partitions"][0]["last_knowledge_date"] = data.HARD_STOP
            storage.write(filename, sidecar)
            with patch.object(data, "_load", side_effect=AssertionError), patch.object(storage, "file_hash", side_effect=AssertionError):
                state = t3.preflight(root)
                self.assertFalse(state["ready"])
                self.assertIn("mixed-boundary", state["missing"][0])

    def test_published_oof_digest_required(self):
        with tempfile.TemporaryDirectory() as scratch, closing(sqlite3.connect(":memory:")) as db:
            tmp = Path(scratch)
            train, results = tmp / "train", tmp / "results"
            start = labels.timestamp("2024-01-01T14:30:00+00:00")
            rows = []
            for day in range(10):
                previous = start + timedelta(days=day)
                entry = previous + timedelta(hours=4)
                end = entry + timedelta(hours=1)
                rows.append(dict(sample_id=str(day),asset="S",benchmark="P",target="T3",unit="return",
                                 decision_at=previous.isoformat(),available_at=entry.isoformat(),end_at=end.isoformat(),
                                 features_available_at=previous.isoformat(),label_available_at=end.isoformat(),
                                 features=[day / 20],y=day / 100))
            fit = methods.run_methods(rows, train, data_version="synthetic", min_train_dates=2, fold_dates=2,
                                      result_store=results)
            run = Path(fit["run_dir"])
            directory = run / t3.BASE_METHODS[0] / "fold-00000"
            _, predictions = methods._read_fold(directory, run.name, t3.BASE_METHODS[0], 0, result_store=results)
            predictions.write_bytes(predictions.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Prediction checksum failed"):
                t3._save_base(db, run, results)

    def test_historical_sparse_path_same_source_share_basis_and_tri_segments(self):
        import numpy as np
        from tickmark import t3_history_minutes as mh
        from datetime import date,datetime,timezone
        first=date(2024,1,1)
        days=[(first+timedelta(days=i)).isoformat() for i in range(10)]
        sessions={d:(d+"T14:30:00+00:00",d+"T21:00:00+00:00",d+"T21:05:00+00:00") for d in days}
        i=2
        previous,day,end=days[i-1],days[i],days[i+4]
        member=dict(valid_from=days[0],valid_to=days[-1],published_at=sessions[days[0]][2],benchmark="XLK")
        prices={}
        for asset in ("ABC","XLK"):
            for d in (day,end):
                prices[asset,d]=[dict(open=5000.,tri_open=80.,tri_close=100. if d==end else 80.,
                    published_at=sessions[d][2],tri_segment="continuous")]
        loaded=({},data.HARD_STOP,sessions,{"ABC":[member]},prices)
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE hist(asset,day,slot,source,priority,fileid,path,volume,release,entry_ratio)")
            for asset,d,off,op,cl,v in (
                ("ABC",previous,[0,29,30],[10,11,12],[10,11,12],[1,8,5]),
                ("ABC",day,[0,29,30],[20,21,22],[20,21,22],[1,12,5]),
                ("XLK",day,[0,7,30],[40,41,43],[40,42,43],[3,5,9])):
                group=mh._Day(390)
                group.add(np.array(off),np.array(op),np.array(cl),np.array(v))
                records=list(group.emit("syncster",asset,d,labels.timestamp(sessions[d][0]),0))
                db.executemany("INSERT INTO hist VALUES(?,?,?,?,?,?,?,?,?,?)",records)
            features,own,peer=mh.observations(db,"ABC","XLK",day,previous,30)
            self.assertAlmostEqual(own,1.1)
            self.assertAlmostEqual(peer,43/40)
            self.assertAlmostEqual(features[1],.5)
            self.assertAlmostEqual(features[2],0.)
            get=lambda:next(t3._sample_panels(db,loaded,[i],30,daily=False,admitted={day:{"ABC"}}))
            row=get()
            self.assertAlmostEqual(row["y"],100/(80*1.1)-100/(80*43/40))
            prices["ABC",day][0]["open"]=1.99
            self.assertEqual(get()["y"],row["y"])
            prices["ABC",end][0]["tri_segment"]="changed"
            self.assertIn("segment boundary",get()["label_missing_reason"])
            db.execute("UPDATE hist SET source='yahoo' WHERE asset='ABC' AND day=?",(previous,))
            self.assertIsNone(mh.observations(db,"ABC","XLK",day,previous,30)[0])

    def test_historical_partition_projection_is_batch_invariant(self):
        from collections import Counter
        import pyarrow as pa
        import pyarrow.parquet as pq
        from tickmark import t3_history_minutes as mh

        day = "2020-06-01"
        opened = labels.timestamp(day + "T13:30:00+00:00")
        rows = [dict(holding_cusip="ABC", traded_cusip=identity, session=day,
                     source="syncster_archive", ts=opened + timedelta(minutes=offset),
                     open=price, close=price, volume=1)
                for identity, offset, price in (("ABC", 0, 10.), ("ABC", 26, 11.),
                     ("ABC", 28, 12.), ("ABC", 29, 13.), ("ABC", 28, 30.),
                     ("ABC", 29, 31.), ("ABC", 30, 14.), ("WRONG", 27, 99.))]
        out_of_window = dict(rows[0], session="2020-06-02", ts=opened + timedelta(days=1))
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "bounded.parquet"
            pq.write_table(pa.Table.from_pylist(rows + [out_of_window]), path, row_group_size=2)
            outcomes = []
            for block in (1, 3, 2048):
                with closing(sqlite3.connect(":memory:")) as db:
                    db.execute("CREATE TABLE hist(asset,day,slot,source,priority,fileid,path,volume,release,entry_ratio)")
                    counters = Counter()
                    with mh.history._verified_version(path, "2026-01-01") as (stream, bounds, _, _):
                        mh._scan_file(stream, bounds[2], None, {day: (opened, 390)}, {day: {"ABC"}},
                                      bounds[3], block, db, 0, counters, match_traded_identity=True)
                    stored = db.execute("SELECT slot,path,volume,release,entry_ratio FROM hist ORDER BY slot").fetchall()
                    outcomes.append((stored, counters))
            self.assertEqual(outcomes[0], outcomes[1])
            self.assertEqual(outcomes[0], outcomes[2])
            self.assertEqual(outcomes[0][1]["ambiguous_rth_minute_timestamps"], 2)
            first = outcomes[0][0][0]
            self.assertEqual(first[0], 30)
            self.assertAlmostEqual(first[1], .1)
            self.assertIsNone(first[2])
            self.assertEqual(first[3], (opened + timedelta(minutes=27)).isoformat())
            self.assertAlmostEqual(first[4], 1.4)

