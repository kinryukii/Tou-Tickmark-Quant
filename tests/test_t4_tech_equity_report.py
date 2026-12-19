"""Synthetic coverage and attribution checks for the earlier opening clock."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from tickmark import t4_tech_equity_report as equity


class Coverage(unittest.TestCase):
    def setUp(self):
        self.ref=SimpleNamespace(days=['2025-01-02','2025-12-31'],months=['2025-01'],symbols=['A','B'],index='x')
        self.order=np.zeros(5,equity.view.SCHEMA)
        self.order['rank'][:]=[1,150,151,1,200]
        self.order['day'][:]=[29,30,30,31,31]
        self.order['funds'][:]=[3,1,3,3,2]
        self.order['has_daily'][:]=[True,True,True,False,True]
        self.claim=dict(days=4,score=2,plans=8,prior34=1)

    def counted(self,name,claimed):
        with patch.object(equity.np,'load',return_value=self.order),patch.object(equity.view,'index_location',return_value=equity.Path('no-files')):
            return equity.counts(self.ref,name,claimed)

    def test_overlap_and_teacher(self):
        self.assertEqual(self.counted('hold_A',self.claim),3)
        self.assertEqual(self.counted('hold_B',dict(days=4,score=1,plans=4,prior34=0)),3)
        self.assertEqual(self.counted(equity.view.ALL,dict(self.claim,days=5)),4)
        for k in self.claim:
            with self.assertRaises(ValueError):
                self.counted('hold_A',dict(self.claim,**{k:self.claim[k]+1}))

    def test_cutoff_and_rank(self):
        self.ref.days[-1]=equity.w.END
        with self.assertRaises(ValueError):
            self.counted('hold_A',self.claim)
        self.ref.days[-1]='2025-12-31'
        self.order['rank'][2]=201
        with self.assertRaises(ValueError):
            self.counted('hold_A',self.claim)

    def test_preserve_both_denominators(self):
        source=dict(coverage=dict(days=2,plans=8,prior34=1))
        links=dict(days=2,orders=8,prior34=1,forward=3)
        def consume(name,cat,ledger,links):
            yield dict(forward_days=ledger['coverage']['days'])
        with patch.object(equity,'grid_history',consume):
            result=list(equity.histories('hold_A',None,source,links))
            self.assertEqual(result,[dict(forward_days=3,evaluation_days=2,teacher_only=1)])
            self.assertEqual(source['coverage']['days'],2)
            with self.assertRaises(ValueError):
                list(equity.histories('hold_A',None,source,dict(links,days=3)))

    def test_separate_sides(self):
        with self.assertRaises(ValueError):
            equity.compare([],'hold_A')
        self.assertEqual(equity.label('hold_A'),'A 成分股')
