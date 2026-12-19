import csv
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import storage, t5_features, t5_history_daily as history


class HistoricalDailyTest(unittest.TestCase):
    def test_action_eligibility_and_proxy_limits(self):
        r=dict(traded_cusip="A",source="named",price_basis="vendor_split_adjusted",close=101,
               divCash=0,splitFactor=1,dividend_event_ids="",split_event_id="",
               split_day_status="no_split_observed_in_checked_sources")
        self.assertEqual(history._observation(r, False)[1],"")
        for patch in (dict(divCash=None),dict(divCash=1),dict(splitFactor=2),dict(split_day_status="unchecked"),
                      dict(dividend_event_ids="issuer-claimed-event"),dict(split_event_id="unresolved")):
            self.assertIsNone(history._observation({**r,**patch},False)[0])
        split={**r,"price_basis":"as_traded","splitFactor":2,"official_new_per_old":2,
               "split_event_id":"issuer-event","split_day_status":"verified_split"}
        self.assertEqual(history._observation(split,False)[0][-1],2)
        del r["dividend_event_ids"], r["split_event_id"],r["split_day_status"]
        self.assertIsNone(history._observation(r,False)[0])
        self.assertEqual(history._observation(r,True)[1],"")

    def test_one_prior_close_projection_per_holding_and_session(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            days=[]
            d=date(2024,1,2)
            while len(days)<29:
                if d.weekday()<5: days.append(d.isoformat())
                d+=timedelta(days=1)
            calendar=root/"sessions.csv"
            with calendar.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=["session"]);w.writeheader();w.writerows({"session":day} for day in days)
            src=[]; sessions={}; prices={}
            for i,day in enumerate(days):
                market_open=datetime.fromisoformat(day+"T14:30:00+00:00")
                close=market_open+timedelta(hours=6,minutes=30)
                sessions[day]=(market_open.isoformat(),close.isoformat())
                price=100+i**2
                prices["A",day]=[dict(asset="A",session=day,tri_close=price,currency="USD",price_basis="as_traded",
                                      action_source="checked",published_at=close.isoformat())]
                if i in (24,28): continue
                row=dict(cusip="A",traded_cusip="A",date=day,source="v",price_basis="vendor_split_adjusted",
                         close=price,divCash=0.,splitFactor=1.,full_session_within_disclosure_window=True,
                         dividend_event_ids="",split_event_id="",split_day_status="no_split_observed_in_checked_sources")
                src.append(row)
                if i==22: src.append(dict(row,close=600))
            path=root/"sample.parquet"
            pq.write_table(pa.Table.from_pylist(src),path)
            parts=[dict(path=path.name,first=days[0],last=days[27],sha256=storage.file_hash(path),
                        kind="native",full_session_flag_applied=True)]
            settings=dict(calendar=[dict(path=calendar.name,sha256=storage.file_hash(calendar),first=days[0],last=days[-1])],
                          extension_coverage={})
            dest=root/"output";dest.mkdir()
            result=history._calculate(root,dest,settings,parts)
            rows=pq.read_table(dest/"2024.parquet").to_pylist()
            self.assertEqual(len(rows),len(set((r["asset"],r["session"]) for r in rows)))
            byday={r["session"]:r for r in rows}
            for i in (21,22):
                expected=t5_features.daily_projection(asset="A",sessions=sessions,prices=prices,source="synthetic",
                                                      decision_at=days[i]+"T15:00:00+00:00")
                for key in ("daily_return_1d","daily_volatility_20d"):
                    self.assertAlmostEqual(byday[days[i]][key],expected[key],places=13)
            self.assertEqual(result["audit"]["duplicate_conflicts"],1)
            self.assertEqual(byday[days[23]]["missing_reason"],"conflicting_same_security_day")
            self.assertEqual(byday[days[25]]["missing_reason"],"missing_previous_session_close")
