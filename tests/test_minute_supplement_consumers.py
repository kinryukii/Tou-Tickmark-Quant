"""Synthetic, receipt-bound minute projections through the T1 and T3 historical readers."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import data, storage, t1_history_minutes as t1, t3_history_minutes as t3, t3_review_bars as review


ASSET = "123456789"
PREVIOUS, DAY = "2025-11-26", "2025-11-28"
TAG = "Tiingo 24x5 consolidated intraday"
CLOCKS = {day: (day+"T14:30:00+00:00", day+"T18:00:00+00:00", day+"T18:05:00+00:00")
          for day in (PREVIOUS, DAY)}


def bars(day, offsets, asset=ASSET, source=TAG):
    opened = datetime.fromisoformat(CLOCKS[day][0])
    return [dict(holding_cusip=asset, traded_cusip=asset, session=day, quarter="2025Q3",
                 ts=opened+timedelta(minutes=i), source=source, open=100., close=100.+i,
                 high=100.+i, low=100., volume=1 if day == PREVIOUS else 2) for i in offsets]


def publish(root, rows, version=1):
    folder = root / "美股分钟线" / f"开发期分钟补数-2025-Tiingo全年核对-v{version}"
    path = folder / "year=2025" / "日内一分钟行情.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=8)
    inputs = {}
    if version > 1:
        prior = folder.with_name(folder.name.rsplit("v", 1)[0] + f"v{version-1}") / "补数验收.json"
        inputs["previous_yearly_receipt"] = dict(path=prior.relative_to(folder.parent).as_posix(),
                                                 sha256=storage.file_hash(prior))
    storage.write(folder / "补数验收.json", dict(
        schema="raw-minute-opening-and-full-session-supplement-v1", delivery_id=f"engineering-{version}",
        source=TAG, first_session=PREVIOUS, last_session=DAY, exclusive_market_session_cutoff=data.HARD_STOP,
        price_basis_certified=False, historical_availability_certified=False, inputs=inputs,
        outputs=[dict(path=path.relative_to(folder).as_posix(), rows=len(rows), sha256=storage.file_hash(path))]))
    return path


class SupplementReaders(unittest.TestCase):
    def test_no_stitching_no_wrong_identity_and_one_window_per_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def score():
                sources, _ = t1.supplements(root, data.HARD_STOP)
                return t1.aggregate(root, [DAY], CLOCKS, {DAY: {ASSET: "XLK"}}, paths=list(sources),
                                    supplement_sha256=sources)
            first = publish(root, bars(DAY, range(180,195)))
            with self.assertRaisesRegex(ValueError, "supplier receipt"):
                t1.aggregate(root, [DAY], CLOCKS, {DAY:{ASSET:"XLK"}}, paths=[first])
            publish(root, bars(DAY, range(195,210)), 2)
            self.assertEqual(score()[0], {})
            wrong = bars(DAY, range(180,210))
            wrong[-1]["traded_cusip"] = "987654321"
            publish(root, wrong, 3)
            self.assertEqual(score()[0], {})
            publish(root, bars(DAY, range(180,210)), 4)
            publish(root, bars(DAY, range(180,210)), 5)
            rows, audit = score()
            self.assertEqual(rows[DAY,None][2], 1)
            self.assertEqual(audit["source_member_days"], {"supplement:tiingo_24x5": 1})
            self.assertEqual(audit["overlapping_complete_windows"], 1)

    def test_t3_pinned_projection_and_review_alias_without_native_promotion(self):
        with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(":memory:")) as db:
            root = Path(tmp)
            sector = root / "T3/sector-etf-minutes/美股分钟线/syncster/year=2025/2025Q3/XLK.parquet"
            sector.parent.mkdir(parents=True)
            peer = [bar for day in CLOCKS for bar in bars(day, [0,29,30], "XLK", "syncster")]
            pq.write_table(pa.Table.from_pylist(peer), sector)
            storage.write(sector.with_suffix(".source.json"), dict(asset="XLK", source="syncster",
                          quarter="2025Q3", sha256=storage.file_hash(sector)))
            rows = [bar for day in CLOCKS for bar in bars(day, [0,29,30])]
            rows.append(dict(rows[-1], traded_cusip="987654321"))
            path = publish(root, rows)
            paths = t3.inventory(root, data.HARD_STOP)
            self.assertEqual([entry[0] for entry in paths], [sector, path])
            self.assertEqual(paths[1][5], storage.file_hash(path))
            self.assertEqual(t3.SOURCES[:5], ("finnhub_archive","syncster","tiingo_consolidated","tiingo_iex","yahoo"))
            members = {ASSET: [dict(benchmark="XLK", valid_from=DAY, valid_to=DAY)]}
            loaded = ({},data.HARD_STOP,CLOCKS,members,{})
            t3.project(root, db, paths, loaded, range(1,2), 2)
            feature, own, other = t3.observations(db, ASSET,"XLK",DAY,PREVIOUS,30)
            self.assertAlmostEqual(feature[1], 1.)
            self.assertEqual((own, other), (1., 1.))
            opened = datetime.fromisoformat(CLOCKS[DAY][0])
            def read(supplement):
                with path.open("rb") as stream:
                    return review.groups(stream,[DAY],{DAY:{ASSET}},{DAY:(opened,210)},
                                         "holding_cusip",None,None,Counter(),supplement=supplement)
            self.assertFalse(read(False))
            self.assertEqual(set(read(True)), {(ASSET,DAY,"tiingo_24x5")})
            version = t3.version(root, paths)
            receipt = path.parent.parent / "补数验收.json"
            storage.write(receipt, dict(storage.read(receipt), delivery_id="engineering-revision"))
            self.assertNotEqual(t3.version(root, paths), version)
