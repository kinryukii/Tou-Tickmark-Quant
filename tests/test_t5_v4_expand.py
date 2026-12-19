import unittest
from tickmark import t5_v4_anchors as anchors, t5_v4_expand as expand


class TestExpansion(unittest.TestCase):
    def record(self, day, tag='unanchored', close=100, gap=''):
        status = ((('A','vendor','vendor_split_adjusted'), close, 1.) if close else None)
        native = (('Q',None,status,gap,True),'vendor_split_adjusted',100,'daily')
        if tag=='unanchored':
            return native, native[0], (tag, 'daily')
        return native, ('Q',100,(('A','Tiingo','raw'),100.,1.),gap,True), (tag, 'reference')

    def proxy(self, closes, bad=-1, witnesses=(0,1)):
        days=list(range(len(closes)))
        panel={d:self.record(d,'t3_raw' if d in witnesses else 'unanchored',
                             cl,'action' if d==bad else '') for d,cl in enumerate(closes)}
        data,px,route=({d:r[k] for d,r in panel.items()} for k in (0,1,2))
        anchors.extend_unit('A',days,data,px,route)
        return px,route

    def test_no_backfill_and_no_current_close_gate(self):
        self.assertIsNone(self.proxy([100]*5,witnesses=(2,3))[0][1][1])
        self.assertIsNone(self.proxy([100]*5,witnesses=(1,))[0][4][1])
        for close in (None,100,400):
            px,route=self.proxy([100,100,close])
            self.assertEqual(route[2][0],'prior_unit_proxy')
            self.assertEqual(px[2][1],100)

    def test_breaks_and_old_witnesses(self):
        self.assertIsNone(self.proxy([100,100,100,100],bad=2)[0][3][1])
        self.assertIsNone(self.proxy([100]*65)[0][64][1])
        self.assertIsNone(self.proxy([110,100,100])[0][2][1])

    def test_no_imputed_raw_or_volume(self):
        x=self.record(0)[0]
        self.assertIsNone(anchors.resolve('A',x,None)[0][1])
        y=anchors.resolve('A',x,(500,510,0,1,'t3_raw','hash'))
        self.assertEqual(y[0][1],500)
        self.assertEqual(y[0][2][1],510)
        self.assertEqual(anchors.resolve('A',x,(500,510,1,1,'t3_raw','hash'))[0][3],'raw_action_conflict')

    def test_expiry_and_negative_signal(self):
        def row(age=6):
            return dict(age=age,asset='A',sector='X',at='2024-01-10T17:00:00+00:00',
                        t3_origin='2024-01-02',t3_at_entry=1.,feature_gaps=['T3_seed_expired','no_daily_history'])
        score=dict(asset='A',sector='X',decision_at='2024-01-09',available_at='2024-01-10',
                   end_at='2024-01-11',prediction=-.1)
        x=row()
        expand.renew(x,score)
        self.assertEqual(x['stock_oof'],-.1)
        self.assertEqual(x['feature_gaps'],['no_daily_history'])
        y=row()
        expand.renew(y,None)
        self.assertIsNone(y['stock_oof'])
        self.assertIn('T3_seed_expired',y['feature_gaps'])
        z=row(5)
        expand.renew(z,score)
        self.assertEqual(z['stock_oof'],1.)
        for bad in (dict(asset='B'),dict(available_at='2024-01-11'),dict(end_at=x['at']),
                    dict(sector='Y'),dict(end_at='2026-01-02')):
            with self.assertRaises(ValueError):
                expand.renew(row(),dict(score,**bad))
