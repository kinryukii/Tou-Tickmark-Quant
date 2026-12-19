from datetime import datetime,timedelta,timezone
from decimal import Decimal as D
import unittest
import numpy as np
from tickmark import t5_simple_ledger as m,account

class SimpleLedgerTests(unittest.TestCase):
    def setUp(self):
        self.at=datetime(2025,5,12,15,tzinfo=timezone.utc)
        self.end=self.at+timedelta(days=1)
        self.book=m.enter('A',self.at,'100000','100','100')
        self.first=dict(price='105')
        self.last=dict(price='107')
        self.settle={'2025-05-12':self.end+timedelta(hours=4)}

    def compare(self,event=None):
        later=m.replay._fork(self.book)
        m.apply_day(later,'A','2025-05-13',event)
        now=m.liquidation(self.book,'A',self.at,self.first,self.settle)
        end=m.liquidation(later,'A',self.end,self.last,self.settle)
        z=m.evaluate(self.book,'A',self.at,self.end,now,end,self.first,self.last,
                     self.first,self.settle,event,self.end+timedelta(hours=5))
        self.assertEqual(len(z['actions']),5)
        self.assertEqual(z['actions'][0]['x_bp'],0)
        self.assertEqual(z['actions'][-1]['g_bp'],0)
        return z

    def test_volume_free_single_lot(self):
        z=self.compare()
        for x in z['actions']:
            self.assertEqual(sum(D(u['quantity']) for u in (x['first'],x['later']) if u),self.book.positions['A'])
            for f in (x['first'],x['later']):
                if f:
                    self.assertEqual(f['execution_model'],account.PRICE_ONLY)
            self.assertGreater(x['receivables'],0)
        self.assertEqual(z['actions'][-1]['tax'],(z['actions'][-1]['receivables']-self.book.basis['A'])*D('.20'))
        self.last=dict(price='90')
        self.assertEqual(self.compare()['actions'][-1]['tax'],0)

    def test_right_based_on_retained_shares(self):
        z=self.compare(dict(status='cash',amount='0.50',category='regular_cash'))
        for x in z['actions']:
            self.assertEqual(x['dividend_net'],D('.45')*x['target'])
        with self.assertRaises(ValueError):
            self.compare(dict(status='cash',amount='2',category='special_cash'))

    def test_split_preserves_basis(self):
        z=self.compare(dict(status='split',ratio='2'))
        for x in z['actions'][1:]:
            self.assertEqual(D(x['later']['quantity']),x['target']*2)
        with self.assertRaises(ValueError):
            self.compare(dict(status='unresolved'))

    def test_mark_no_future_or_volume_and_fallback_limit(self):
        bars=np.ones((390,5))*11
        bars[:,4]=0
        bad=np.zeros(390)
        tape={'2025-05-12':(bars,bad,'one',{})}
        c={'2025-05-12':(self.at-timedelta(minutes=60),self.at+timedelta(hours=5))}
        def read():
            return m.point(tape,c,'A',self.at)
        x=read()
        self.assertEqual(x[2]['source'],'minute_open')
        bars[59:]=500
        self.assertEqual(x[:2],read()[:2])
        bad[60]=1
        self.assertEqual(read()[2]['source'],'prior_mark_proxy')
        bad[29:60]=1
        self.assertIsNone(read()[2])
