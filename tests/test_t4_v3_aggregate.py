import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock
import numpy as np
import pyarrow.parquet as pq
from tickmark import t4_v3_aggregate as joint
from tests.test_t4_v3_family import cases

class Evidence(unittest.TestCase):
    def store(self,cols):
        # Parquet round trip in memory. No result folder or registry writes.
        dst=BytesIO()
        original=pq.ParquetFile
        def open_source(path):
            return original(BytesIO(dst.getvalue()))
        with mock.patch.object(joint.pq,'ParquetFile',side_effect=open_source),joint.Table(Path('.'),'synthetic') as writer:
            writer.path=dst
            writer.extend(cols)
            writer.flush()
            writer.extend(cols)
        with original(BytesIO(dst.getvalue())) as source:
            return source.read(use_threads=False)

    def test_timing(self):
        a=cases()
        b=BytesIO()
        np.savez_compressed(b,**a)
        b.seek(0)
        with np.load(b,allow_pickle=False) as z:
            u=joint.family.Maximum()
            u.consume(z)
            link=(('classic','mock','legacy'),7,'digest','parent')
            h=dict(names={'10':[str(i) for i in range(8)]},forward=999,eligible=600,date_count=250)
            cols=joint.timing(link,h,10,'sell',z,u.finish(1),dict(years=[2019,2020],days=list(range(515))))
        data=self.store(cols)
        self.assertEqual(data.num_rows,16)
        self.assertEqual(data['grade'].to_pylist(),list('SABCDNNA')*2)
        self.assertEqual(data['side'].to_pylist(),['sell']*16)
        self.assertEqual(data['paired.wait_10m.fill_stress'].null_count,2)
        self.assertEqual(data['block10.pass'][0].as_py(),True)
        self.assertAlmostEqual(data['block10.lower.immediate.cost_base'][0].as_py(),1.998)

    def test_forecasts(self):
        class Sink:
            def __init__(self):
                self.items=[]
            def extend(self,data):
                self.items.append(data)
        report=joint.diag.Report([2019,2020])
        z=report.close()
        q=z['primary']
        z['years']=np.array([2019])
        z['yearly_rows']=np.array([1])
        shape=(1,len(q),*joint.diag.TERMS[1:],len(joint.diag.NAMES))
        z['yearly_10']=np.full(shape,np.nan)
        z['yearly_days_10']=np.zeros(shape,'i4')
        z['raw'][0,0,0,0,[0,10,20,30,40,50]]=[1,1,1,5,3,2]
        z['order_means']=joint.diag.summarize(z['raw'])
        link=(('batch','fixture',''),17,'hash','teacher')
        h=dict(forward=1,eligible=1,date_count=1)
        annual,main=Sink(),Sink()
        joint.diagnostic(link,h,z,annual,main,dict(years=[2019,2020]))
        full=self.store(main.items[0])
        years=self.store(annual.items[0])
        self.assertEqual(full.num_rows,2*int(np.prod(joint.diag.TERMS)))
        self.assertEqual(full['order.mae.cost_bp'][0].as_py(),2.)
        self.assertEqual(full['support.matched.cost_bp'][0].as_py(),1.)
        self.assertEqual(full['date.mae.cost_bp'][0].as_py(),None)
        self.assertEqual(set(years['shares'].to_pylist()),{10})
        self.assertEqual(set(years['year'].to_pylist()),{2019})
        self.assertEqual(full['aliases'][0].as_py(),'|'.join(joint.review.paths.batch.NAMES))
        z['order_means'][0,0,0,0,0]=7.
        with self.assertRaises(ValueError):
            joint.diagnostic(link,h,z,annual,main,dict(years=[2019,2020]))

    def test_same_scope(self):
        self.assertEqual(len(joint.plan_names()),joint.diag.TERMS[0])
        self.assertEqual(len(joint.review.cost.POLICIES),joint.diag.TERMS[1])
        self.assertEqual(len(joint.SCENARIOS),joint.diag.TERMS[2])
        self.assertEqual(len(joint.w.SIDES),joint.diag.TERMS[3])
