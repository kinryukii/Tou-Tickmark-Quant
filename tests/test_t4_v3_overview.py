import unittest
from io import StringIO,BytesIO
from pathlib import Path
from unittest.mock import patch
import pyarrow as pa
import pyarrow.parquet as pq
from tools import t4_v3_overview as report
from tests import test_t4_v3_aggregate as fixture

class TextSink(StringIO):
    def open(self,*args,**kwargs):
        return self
    def __exit__(self,*args):
        pass

def data(case):
    obj=fixture.Evidence('test_'+case)
    actual=obj.store
    tables=[]
    def store(cols):
        table=actual(cols)
        tables.append(table)
        return table
    obj.store=store
    getattr(obj,'test_'+case)()
    return tables[0]

def stream(table):
    x=BytesIO()
    pq.write_table(table,x)
    x.seek(0)
    return x

class Summary(unittest.TestCase):
    def test_ten(self):
        a=data('timing')
        dst=TextSink()
        with self.assertRaises(ValueError):
            report.timing_export(stream(a),dst,len(a))
        col=a.schema.get_field_index('side')
        a=a.set_column(col,'side',pa.array(['buy']*8+['sell']*8))
        dst=TextSink()
        stats=report.timing_export(stream(a),dst,len(a))
        self.assertEqual(stats[1]['S'],2)
        self.assertEqual(stats[1]['N'],4)
        self.assertEqual(sum(stats[-1]['sell'].values()),3)
        self.assertEqual(len(dst.getvalue().splitlines()),17)
        self.assertNotIn('nan',dst.getvalue())
        body=report.summary(99,dict(grades=stats[0]),Path.cwd(),stats,40)
        self.assertIn('买入',body)
        self.assertIn('卖出',body)
        self.assertIn('10 股',body)
        with self.assertRaises(ValueError):
            report.summary(99,dict(grades={}),Path.cwd(),stats,40)
    def test_forecast(self):
        a=data('forecasts')
        dst=TextSink()
        n=report.forecast_export(stream(a),dst,len(a))
        self.assertGreater(n,0)
        self.assertLess(n,len(a))
        self.assertEqual(len(dst.getvalue().splitlines()),n+1)
        self.assertNotIn('nan',dst.getvalue())
    def test_bound(self):
        with self.assertRaises(ValueError):report.source(0)
