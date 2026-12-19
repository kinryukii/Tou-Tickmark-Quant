"""Synthetic source admission and projections for the T1 market archive."""
from contextlib import closing
from datetime import date
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import storage, t1_market_data
from tickmark.layout import Layout


class MarketInputTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.project = Layout(*(root / name for name in ("source", "data", "training", "results", "analysis", "formal")))
        self.cutoff = "2020-01-09"
        self.snapshot = "a" * 64
        self.daily = t1_market_data.etf.DAILY
        self.base = self.daily._base(self.project.data)
        self.days = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"]
        self._daily_prices()
        self._shared_sources()
        calendar = self.project.data / "training-input" / "calendar" / "2020-01-06_2020-01-08_2020-01-08.csv"
        calendar.parent.mkdir(parents=True, exist_ok=True)
        calendar.write_text(
            "session,open_at,close_at,decision_at\n" + "".join(
                f"{day},{day}T14:30:00+00:00,{day}T21:00:00+00:00,{day}T21:05:00+00:00\n"
                for day in self.days[2:]), encoding="utf-8")
        mock = patch.object(t1_market_data.t1_history_panel, "rules_for", return_value={"fixture": True})
        mock.start()
        self.addCleanup(mock.stop)

    def _daily_prices(self):
        for source in (self.daily.OLD, self.daily.GAP, self.daily.RECENT, self.daily.ADJUSTED):
            (self.base / source).mkdir(parents=True, exist_ok=True)
        adjusted, early = [], []
        for symbol, dates in (("SPY", self.days), ("QQQ", self.days[1:])):
            sessions = [date.fromisoformat(day) for day in dates]
            levels = [100.0 + i for i in range(len(dates))]
            path = self.base / self.daily.ADJUSTED / (symbol + ".parquet")
            pq.write_table(pa.table({"session": sessions, "adj_open": levels, "adj_close": levels}), path)
            adjusted.append({"symbol": symbol, "start": dates[0], "end": dates[-1], "rows": len(dates)})
            prefix = [session for session in sessions if session.isoformat() < "2020-01-06"]
            path = self.base / self.daily.OLD / (symbol + ".parquet")
            pq.write_table(pa.table({"Date": prefix, "Close": [100.0] * len(prefix),
                                     "Volume": [20] * len(prefix)}), path)
            early.append({"symbol": symbol, "start": prefix[0].isoformat(), "end": prefix[-1].isoformat(),
                          "rows": len(prefix), "parquet_sha256": storage.file_hash(path)})
        storage.write(self.base / self.daily.ADJUSTED / "source.json", {"files": adjusted})
        storage.write(self.base / self.daily.OLD / "source.json", {"files": early})

    def _shared_sources(self):
        bridge = self.base / self.daily.GAP / "bridge.parquet"
        pq.write_table(pa.table({"date": [date(2020, 1, 6)] * 3, "symbol": ["SPY", "QQQ", "XLK"],
                                 "close": [101.0, 103.0, 105.0], "volume": [20, 0, 50]}), bridge)
        storage.write(self.base / self.daily.GAP / "source.json", {
            "selected_start_inclusive": "2020-01-06", "selected_end_exclusive": "2020-01-07",
            "file": bridge.name, "sha256": storage.file_hash(bridge), "rows": 3,
            "coverage": {"SPY": 1, "QQQ": 1, "XLK": 1}})
        recent = self.base / self.daily.RECENT / "recent.sqlite3"
        with closing(sqlite3.connect(recent)) as connection, connection:
            connection.execute("CREATE TABLE prices(session TEXT, symbol TEXT, close REAL, volume REAL)")
            quotes = [(day, symbol, 100.0, 22) for day in self.days[-2:] for symbol in ("SPY", "QQQ", "XLK")]
            connection.executemany("INSERT INTO prices VALUES (?, ?, ?, ?)", quotes)
        storage.write(self.base / self.daily.RECENT / "source.json", {
            "coverage": [{"symbol": symbol, "first": self.days[-2], "rows": 2} for symbol in ("SPY", "QQQ", "XLK")],
            "last_exclusive": self.cutoff, "file": recent.name, "sha256": storage.file_hash(recent), "rows": 6})

    def admit(self, cutoff=None):
        return t1_market_data.preflight(self.project, {"development_end_exclusive": cutoff or self.cutoff}, self.snapshot)

    def test_archive_preserves_date_proxy_inception_sources_and_shared_breadth(self):
        state = self.admit()
        self.assertTrue(state["ready"], state)
        self.assertEqual(set(state["binding"]["sources"]["adjusted"]), {"SPY", "QQQ"})
        nan = float("nan")
        sample = np.array([[nan, nan], [nan, nan], [0.5, nan], [0.6, 0.6], [nan, 0.7]])
        members = {"breadth": sample, "dispersion": sample, "coverage": sample, "member_count": sample}
        with patch.object(t1_market_data.etf, "_members", return_value=(members, {})):
            loaded = t1_market_data.load(self.project, state)
        self.assertEqual(loaded["days"], tuple(self.days))
        self.assertEqual(loaded["decision_at"][0], "2020-01-02T23:59:59+00:00")
        np.testing.assert_array_equal(loaded["known_calendar"], [False, False, True, True, True])
        self.assertTrue(np.isnan(loaded["close"][0, 1]))
        self.assertEqual(loaded["volume"][2, 1], 0)
        np.testing.assert_array_equal(loaded["volume_source"][:, 0], [1, 1, 2, 3, 3])
        np.testing.assert_allclose(loaded["breadth"][2:, 1], [0.5, 0.6, 0.7])
        self.assertEqual(loaded["audit"]["coverage"]["adjusted_close"]["QQQ"]["sessions"], 4)

    def test_refuse_mixed_boundary_and_changes_since_registration(self):
        admitted = self.admit()
        self.assertTrue(admitted["ready"], admitted)
        blocked = self.admit("2020-01-08")
        self.assertFalse(blocked["ready"])
        self.assertRegex(blocked["missing"][0], "physically separated")
        bridge = self.base / self.daily.GAP / "source.json"
        with bridge.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "changed after registration"):
            t1_market_data.load(self.project, admitted)
