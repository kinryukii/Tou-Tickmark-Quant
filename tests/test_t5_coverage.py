import csv
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark import storage, t5_coverage, t5_reconstruct
from tickmark.layout import Layout


class T5CoverageTest(unittest.TestCase):
    def test_counts_only_distinct_joint_keys_on_calendar(self):
        with TemporaryDirectory() as temp:
            project = Layout(**{s:Path(temp)/s for s in ("source","data","training","results","analysis","formal")})
            first,last="2024-01-02","2024-01-03"
            cal=project.data/"training-input"/"calendar"/f"{first}_{last}_{last}.csv"
            cal.parent.mkdir(parents=True)
            with cal.open("w",encoding="utf8",newline="") as out:
                writer=csv.writer(out)
                writer.writerow(["session","open_at","close_at"])
                for day in (first,last):
                    writer.writerow([day,day+"T14:30:00+00:00",day+"T21:00:00+00:00"])
            part=dict(path=cal.relative_to(project.data).as_posix(),sessions=2,first=first,last=last,
                      last_knowledge_date=last,sha256=storage.file_hash(cal))
            evidence=project.data/"T4"/"sources.json"
            evidence.parent.mkdir()
            storage.write(evidence,dict(development_end_exclusive="2025-01-01",shared_calendar={"parts":[part]}))
            t5_reconstruct.prepare_calendar(project,"2025-01-01")
            root=project.data/"T5"
            day_id,m1,m2="a"*64,"b"*64,"c"*64
            dd=root/"historical-daily"/day_id/"features"
            dd.mkdir(parents=True)
            day=dd/"2024.parquet"
            pq.write_table(pa.table(dict(asset=["A","B"],session=[first,first],missing_reason=["","gap"])),day)
            storage.write(dd/"receipt.json",{"files":{day.name:storage.file_hash(day)}})
            for mid in (m1,m2):
                mp=root/"historical-minutes"/mid/"year=2024"/"projection.parquet"
                mp.parent.mkdir(parents=True)
                moment=datetime(2024,1,2,15,0,tzinfo=timezone.utc)
                tbl=pa.table(dict(asset=["A","B"],session=[first,first],missing_reason=["",""],
                                  decision_at=pa.array([moment,moment],type=pa.timestamp("us",tz="UTC"))))
                pq.write_table(tbl,mp)
                storage.write(mp.parent.parent/"result.json",dict(plan=mid,partitions=[
                    dict(year=2024,path="year=2024/projection.parquet",sha256=storage.file_hash(mp))]))
            result=t5_coverage.measure(project,day_id,[m1])
            self.assertEqual(result["totals"]["dual_frequency_with_next_clock"],1)
            self.assertEqual(result["totals"]["minute_security_reviews"],2)
            with self.assertRaisesRegex(ValueError,"Duplicate eligible minute"):
                t5_coverage.measure(project,day_id,[m1,m2])
