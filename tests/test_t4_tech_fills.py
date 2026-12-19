"""Synthetic technical checks only. No development or account inputs."""
from collections import defaultdict
from types import SimpleNamespace
import unittest
import numpy as np
from tickmark import (registry,t4_tech_clock as clock,t4_tech_compare as pair,
                      t4_tech_fills as timing,t4_tech_report as summary,
                      t4_wide_book as book,t4_wide_stats as stats)


class ClockValidation(unittest.TestCase):
    def test_current_registry_is_execution_queue(self):
        branch=registry.component('T4')
        recent=branch['technology_retrain']
        self.assertEqual(recent['families'],list(book.GROUPS))
        self.assertEqual(set(recent['themes']),set(summary.THEMES))
        self.assertEqual(recent['protocol']['orders']['first_minute'],29)
        self.assertEqual(recent['protocol']['orders']['earliest_simulated_fill'],30)
        self.assertEqual(recent['protocol']['opening']['earliest_stress'],31)
        self.assertEqual(branch['industry_retrain']['protocol']['orders']['first_minute'],60)
        recent['protocol']['orders']['first_minute']=-1
        self.assertEqual(registry.component('T4')['technology_retrain']['protocol']['orders']['first_minute'],29)

    def test_report_rejects_clock_shift(self):
        op='2024-02-02T14:30:00+00:00'
        cl='2024-02-02T21:00:00+00:00'
        d=op[:10]
        ref=SimpleNamespace(days=[d],first_minute=29,calendar={d:(op,cl,390)})
        row=dict(**clock.clocks(op,cl),sector='XLK',rank=9,prior34=True,published=op,
                 prior_at='2024-02-01T21:05:00+00:00',day_index=0,width=355)
        table={k:np.array([v]) for k,v in row.items()}
        pair.clocks(table,ref)
        ref.first_minute=60
        with self.assertRaises(ValueError):
            pair.clocks(table,ref)
        self.assertEqual([timing.market(i) for i in [29,30,60,61,383]],['09:59','10:00','10:30','10:31','15:53'])

    def test_verified_first_fill(self):
        v=np.zeros((3,390),np.int8)
        v[0,[29,30,32]]=1
        v[1,[34,37]]=1
        v[2,33]=-1
        v[2,34]=1
        rows=np.array([0,1,2,0])
        fills=np.array([.01,1.,np.nan,0.])
        start=np.zeros(4,np.int16)
        self.assertEqual(timing.first_positive(v,rows,start,fills,1).tolist(),[30,34,-1,-1])
        self.assertEqual(timing.first_positive(v,rows,start,fills,2).tolist(),[32,34,-1,-1])
        with self.assertRaises(ValueError):
            timing.first_positive(v,rows,start,np.ones(4),1)
        with self.assertRaises(ValueError):
            timing.first_positive(v,rows,start-1,fills,1)

    def test_counts_keep_zero_missing_and_partial_apart(self):
        arms=SimpleNamespace(start=np.array([0,1,0,0],dtype=np.int16),
            fill=np.array([[1.,.5],[.5,1.],[0.,0.],[np.nan,np.nan]]),admit=np.ones(4,bool))
        ledger=SimpleNamespace(views={('both','all'):np.ones(4,bool)},get=lambda _:arms)
        ticks=np.ones((1,390),np.int8)
        out=defaultdict(list)
        timing.first_fill(ledger,'XLK',np.array([0]),ticks,out)
        for row in out['first_fill']:
            self.assertEqual((row['plans'],row['positive'],row['zero'],row['unproved'],row['partial']),(4,2,1,1,1))
            self.assertEqual((row['started_first'],row['filled_first']),(3,1))
        self.assertEqual([r['et'] for r in out['minute_counts']],['10:00','10:01','10:01','10:02'])

        timing.verify(out['first_fill'])
        out['first_fill'][0]['zero']+=1
        with self.assertRaises(ValueError):
            timing.verify(out['first_fill'])

    def test_equal_days_not_pooled_order_average(self):
        ledger=SimpleNamespace(day=np.array([0,0,0,1]),nd=2,years=np.array([2022,2022]),
                               views={('both','all'):np.ones(4,bool)})
        out=defaultdict(list)
        change=np.column_stack([np.array([0.,0.,0.,6.]),np.ones(4),np.zeros((4,2))])
        pair.measures(ledger,'XLK',stats.ADAPT,np.arange(4),change,np.ones(4,bool),None,np.ones(4,bool),out)
        row=out['vs_xlk'][0]
        self.assertEqual(row['base_saved_bp'],3.)
        self.assertEqual(row['changed_share'],1.)
        self.assertIsNone(row['cost_base_lo95'])


if __name__=='__main__':
    unittest.main()
