"""Synthetic sector coverage, clock and immutability checks."""
from datetime import datetime
import unittest

from tickmark import t5_simple_sector as bridge


SECTORS = ("SECTOR_A", "SECTOR_B")


class TestFinalSector(unittest.TestCase):
    def setUp(self):
        days = ["2025-12-" + s for s in ("23","24","26","29","30","31")]
        self.calendar = {d: tuple(d + "T" + t + ":00+00:00" for t in ("14:30","21:00","21:05"))
                         for d in days}
        self.origin = self.calendar[days[0]][2]
        self.start = self.calendar[days[1]][0]
        self.end = self.calendar[days[-1]][1]
        self.labels = [
            dict(asset="SPY",decision_at="2025-12-01T21:05:00+00:00",y=.01,
                 label_available_at="2025-12-09T21:05:00+00:00"),
            dict(asset="SPY",decision_at="2025-12-12T21:05:00+00:00",y=.03,
                 label_available_at="2025-12-19T21:05:00+00:00"),
            dict(asset="SPY",decision_at="2025-12-15T21:05:00+00:00",y=-.9,
                 label_available_at=self.origin)]
        self.previous = {x["decision_at"]: None if i==0 else .01 for i,x in enumerate(self.labels)}

    def test_strict_prior_and_horizon(self):
        for availability in (self.origin,self.end):
            self.labels[-1].update(label_available_at=availability,y=99)
            out,audit = bridge._extend(self.calendar,self.labels,self.previous)
            self.assertEqual(out["prediction"],.02)
            self.assertEqual((out["available_at"],out["end_at"]),(self.start,self.end))
            self.assertEqual((audit["overlap"],audit["mature_labels"]),(3,2))

    def test_reject_drift_and_short_calendar(self):
        previous=dict(self.previous)
        previous[self.labels[1]["decision_at"]]=.05
        with self.assertRaises(ValueError):
            bridge._extend(self.calendar,self.labels,previous)
        self.calendar.pop(bridge.DAY)
        with self.assertRaises(ValueError):
            bridge._extend(self.calendar,self.labels,self.previous)

    def test_only_missing_sectors_on_last_day(self):
        row,audit=bridge._extend(self.calendar,self.labels,self.previous)
        ind = dict(session=bridge.ORIGIN, decision_at=self.origin,
                   lead_forecast={s:dict(own_spy=.03) for s in SECTORS})
        child=bridge.sector.Panel(dict(sectors=list(SECTORS)),
                 bridge.sector._pair(self.calendar,[row],[ind],SECTORS))
        primary=bridge.sector.Panel(dict(sectors=["SECTOR_A","SECTOR_B","SECTOR_C"]),[])
        panel=bridge.Panel(primary,child,audit)
        self.assertIsNone(panel.lookup(datetime.fromisoformat(self.start),"SECTOR_A"))
        at=datetime.fromisoformat("2025-12-31T15:00:00+00:00")
        self.assertEqual(panel.lookup(at,"SECTOR_A")["run_id"],child.run_id)
        self.assertIsNone(panel.lookup(at,"SECTOR_C"))
        self.assertIsNone(panel.lookup(datetime.fromisoformat(self.end),"SECTOR_A"))
        with self.assertRaises(ValueError):
            panel.lookup(datetime.fromisoformat("2026-01-01T15:00:00+00:00"),"SECTOR_A")
        existing=bridge.sector.Panel(primary.sources,child.rows["SECTOR_A"])
        self.assertEqual(bridge.Panel(existing,child,audit).lookup(at,"SECTOR_A")["run_id"],existing.run_id)
