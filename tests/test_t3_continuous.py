"""Only artificial clocks and bars, including a rejected boundary and a split."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from tools import t3_sector_history as daily
from tickmark import t3_continuous_market as market


class RawSectorHistory(unittest.TestCase):
    def setUp(self):
        self.dates=['2025-12-29','2025-12-30','2025-12-31']
        self.sessions={d:(d+'T14:30',d+'T21:00',d+'T21:05') for d in self.dates}
        self.prices={d:(op,op,100,0.,ratio) for d,op,ratio in zip(self.dates,[100.,50.,55.],[1.,2.,1.])}
        self.quote={d:(v[0]*.8,v[1]*.8) for d,v in self.prices.items()}
        self.actions={self.dates[1]:(0.,2.)}
        self.spec=dict(params=dict(startDate=self.dates[0],endDate=self.dates[-1]))
        self.bars=[dict(zip(daily.RAW,[d,*v])) for d,v in self.prices.items()]

    def test_supplement_dates(self):
        self.assertEqual(len(daily.normalize(self.spec,self.bars)),3)
        for change in (dict(date=market.li.END),dict(open=False),dict(volume=0),dict(close=float('nan'))):
            with self.assertRaises(ValueError):
                daily.normalize(self.spec,self.bars[:-1]+[dict(self.bars[-1],**change)])
        with self.assertRaises(ValueError):
            daily.normalize(self.spec,self.bars[::-1])
        with self.assertRaises(ValueError):
            daily.request(None,'XLU')

    def test_frozen_evidence(self):
        r=daily.reconcile(self.prices,self.quote,self.actions)
        self.assertEqual((r['sessions'],r['actions']),(3,1))
        for update,acts in [({},{}),({self.dates[1]:(50.,80.)},self.actions)]:
            with self.assertRaises(ValueError):
                daily.reconcile(self.prices,{**self.quote,**update},acts)
        with self.assertRaises(ValueError):
            daily.reconcile(dict(list(self.prices.items())[1:]),self.quote,self.actions)

    def test_raw_continuity_and_unchanged_stock(self):
        parent=market.history.PricePanel(self.sessions)
        parent.put('asset',self.dates[0],1.,1.,1,0,1,2)
        parent.finish()
        series={s:self.prices.copy() for s in market.plan.ACTIVE}
        panel=market.SectorHistory(parent,series)
        self.assertEqual(panel.get(('asset',self.dates[0])),parent.get(('asset',self.dates[0])))
        row=panel.get(('XLV',self.dates[2]))[0]
        self.assertAlmostEqual(row['tri_close'],110.)
        self.assertEqual(row['tri_segment_start'],self.dates[0])
        self.assertEqual(row['published_at'],self.sessions[self.dates[2]][2])
        del series['XLV'][self.dates[1]]
        with self.assertRaises(ValueError):
            market.SectorHistory(parent,series)

    def test_cash_not_earned_by_new_ex_day_entry(self):
        parent=market.history.PricePanel(self.sessions)
        self.prices[self.dates[1]]=(98.,98.,300,2.,1.)
        panel=market.SectorHistory(parent,{s:self.prices for s in market.plan.ACTIVE})
        row=panel.get(('XLP',self.dates[1]))[0]
        self.assertAlmostEqual(row['tri_open'],100.)
        self.assertAlmostEqual(row['tri_close']/row['tri_open'],1.)

    def test_changed_roster_or_mature_label_rejected(self):
        with TemporaryDirectory() as home:
            a,b=(Path(home)/k for k in ('before','after'))
            a.mkdir()
            b.mkdir()
            rec=dict(sample_id='a',asset='b',benchmark='XLV',decision_at='2025-12-19',available_at='2025-12-22',
                end_at=self.dates[0],rank=1,trade_eligible=True,own_return=.01,own_label_available_at=self.dates[0],
                y=.02,rs20=.04,enhanced=[1.],extra=[],adapted=None)
            def write(folder,change):
                t=pa.Table.from_pylist([dict(rec,**change)],schema=market.inputs.SCHEMA)
                pq.write_table(t,folder/'panel.parquet')
            write(a,{})
            write(b,{})
            self.assertEqual(market.audit(a,b)['protected_rows'],1)
            for change in (dict(rank=2),dict(own_return=.06),dict(y=.03),dict(end_at=market.li.END),
                           dict(enhanced=None),dict(rs20=None),dict(y=None)):
                write(b,change)
                with self.assertRaises(ValueError):
                    market.audit(a,b)


class ContinuousRegistration(unittest.TestCase):
    def test_variant_is_explicit_and_cannot_reopen_other_groups(self):
        import argparse
        from tickmark import t3_long as cli,t3_continuous as alt,t3_continuous_compare as compare
        p=argparse.ArgumentParser()
        cli.register(p.add_subparsers())
        h='a'*64
        args=['t3-long','verify','--cash-supplement',h,'--industry',h,'--early',h]
        self.assertFalse(p.parse_args(args).continuous)
        self.assertTrue(p.parse_args(args+['--continuous']).continuous)
        self.assertEqual(alt.select('run','all'),alt.select('verify','all'))
        self.assertEqual(set(alt.METRICS.values()),set(compare.TASKS))
        self.assertEqual(len(set(alt.PARTS)),len(alt.PARTS))
        self.assertTrue(set(alt.PARTS)<set(cli.PARTS))
        for op,part in [('status','controls'),('train','report'),('run','review-themes'),('verify','same-themes')]:
            with self.assertRaises(ValueError):
                alt.select(op,part)

    def test_new_slate_does_not_require_outcome(self):
        from types import SimpleNamespace
        import numpy as np
        from tickmark import t3_continuous_compare as judge
        d=SimpleNamespace(days=['2018-05-%02d'%i for i in range(1,14)],starts=[0])
        n=3*len(d.days)
        valid=np.ones(n,bool)
        y=np.tile([.08,.01,-.02],13)
        own=np.tile([.09,.02,-.01],13)
        y[:3]=own[:3]=np.nan
        order=np.tile([3.,2.,1.],13)
        g=SimpleNamespace(name='XLK',kind='sector',target='XLK',x={},own=own,rs=-order,
              trade=valid,fit=valid.copy(),shadow=~valid,y=y,asset=np.tile(['Z','A','K'],13),
              day=np.arange(n)//3,rank=np.arange(n)+1,ids=np.arange(n).astype(str))
        ref=order.copy()
        ref[:9]=np.nan
        stats=judge.restored(d,g,dict(AB34=order),dict(AB34=ref))
        self.assertEqual((stats['prior_days'],stats['current_days'],stats['new_days'],stats['new_paired']),
                         (10,13,3,2))
        self.assertEqual((stats['newly_scored'],stats['no_longer_scored']),(9,0))
        self.assertEqual(stats['first_new'],d.days[0])
        self.assertGreater(stats['new_vs_rs20'],0)

    def test_terminal_support_uses_strict_label_maturity(self):
        import numpy as np
        from types import SimpleNamespace
        from tickmark import t3_continuous_compare as judge
        d=SimpleNamespace(days=['2025-12-12','2025-12-15','2025-12-16'],origin=lambda k:market.li.END)
        mask=np.ones(3,bool)
        g=SimpleNamespace(x={'enhanced':None},fit=mask,ok={'enhanced':mask},
                          day=np.arange(3),y=np.array([0.,.01,.02]),
                          mature=np.array(['2025-12-19','2025-12-22',market.li.END],object))
        r=judge.counts(d,g)['enhanced']
        self.assertEqual((r['rows'],r['last'],r['last_mature']),(2,d.days[1],'2025-12-22'))

    def test_registered_methods_only(self):
        from tickmark import t3_continuous_models as m
        self.assertEqual(len(m.METHODS),len(set(m.METHODS)))
        for name,module in m.core.CORE.items():
            self.assertEqual(name,module.NAME if module else 'controls')
        self.assertFalse(set(m.METHODS)&set(m.core.CORE))
        for s in ('XLE','XLU','XLB','XLRE'):
            self.assertNotIn(s,m.core.market.plan.ACTIVE)
