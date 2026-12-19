"""Synthetic checks only for T4 technology routing. No historical inputs."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from tickmark import t4_tech_inputs as groups,t4_tech_scope as tech, t4_wide_bank as bank
from tickmark.t3_peer_groups import Book
from tickmark.t4_tech import PHASES


class TechnologyTests(unittest.TestCase):
    def test_overlapping_asof_replacement(self):
        one,two=groups.THEMES[:2]
        funds={t:() for t in groups.THEMES}
        funds.update({one:('A','B'),two:('C',)})
        def receipt(f,at,day,asset):
            return dict(ticker=f,accession=f+day,reported=1,filed=day,form='NPORT-P',unknown=0,
                        holdings=[asset],published_at=at,report_date=day)
        events=[receipt(f,'2023-01-20T17:00:00+00:00','2022-12-31','X') for f in 'ABC']
        events.extend(receipt(f,'2023-04-20T13:00:00+00:00','2023-03-31','Y') for f in 'ABC')
        book=Book(events,funds,{f:['2022-01-01'] for f in 'ABC'})
        bits={'A':1,'B':2,'C':4}
        def at(d):
            return book.at(d,d+'T15:30:00+00:00')
        self.assertEqual(groups.identify(at('2023-01-20'),'X',bits),(0,0))
        self.assertEqual(groups.identify(at('2023-01-23'),'X',bits),(3,7))
        snap=at('2023-04-20')
        self.assertEqual(groups.identify(snap,'X',bits),(0,0))
        self.assertEqual(groups.identify(snap,'Y',bits),(3,7))
        self.assertEqual(groups.identify(at('2024-05-21'),'Y',bits),(0,0))
        with self.assertRaises(ValueError):
            at('2026-01-01')

    def test_view_only(self):
        p=SimpleNamespace(sector='XLK',ref=SimpleNamespace(id='p'),day0=0,stop=6,commits=['a'],
                          clocks=np.arange(6)*10+5,origins=np.arange(6)*10,
                          meta={'day':np.array([0,1,1,2,3]),'row':np.array([2,10,20,25,29]),
                                'idx':np.arange(5)})
        p.subset=lambda i:{k:v[i] for k,v in p.meta.items()}
        p.raw=lambda i:i
        r=SimpleNamespace(id=dict(parent='p'),days=tuple(range(6)))
        q=tech.ThemeBank(p,r,np.array([False,True,False,True,True]))
        self.assertEqual(q.history(2).tolist(),[0])
        self.assertEqual(q.meta['row'].tolist(),[10,25,29])
        self.assertEqual(q.raw([0,2]).tolist(),[1,4])
        self.assertEqual(q.meta['idx'].tolist(),[0,1,2])
        for bad in ([-1], [3], [1,0], [0.5]):
            with self.assertRaises(ValueError):
                q.raw(bad)
        with self.assertRaises(ValueError):
            tech.ThemeBank(p,r,np.zeros(5,dtype=bool))
        p.sector='XLY'
        with self.assertRaises(ValueError):
            tech.ThemeBank(p,r,np.ones(5,dtype=bool))

    def test_only_selected_reference_and_no_global_change(self):
        prev=bank.Bank,bank.frames_for
        ref=SimpleNamespace()
        with patch.object(tech,'selection',return_value=(object(),ref,dict(tape='t'),dict(input={}))):
            with tech.scoped('key','software'):
                self.assertIs(bank.frames_for('t'),ref)
                with self.assertRaises(ValueError):
                    bank.frames_for('t',('2019-01','2019-02'))
                with self.assertRaises(ValueError):
                    bank.Bank(ref,'XLP')
                with self.assertRaises(ValueError):
                    bank.Bank(object(),'XLK')
        self.assertEqual(prev,(bank.Bank,bank.frames_for))
        self.assertEqual(len(groups.THEMES),9)
        self.assertEqual(len(PHASES),15)

    def test_clock_and_stop(self):
        vals=np.array([[-1.,0.,2.,1.],[-1.,-.1,-.01,-.1],[-1.,np.nan,-1.,0.]])
        schedule=np.tile([2,2,2,3],(3,1))
        start,why,*_=bank.choose(vals,schedule,np.array([3,3,3]))
        self.assertEqual(start.tolist(),[1,3,2])
        self.assertEqual(why.tolist(),[0,1,2])
        changed=vals.copy()
        changed[0,2:]=-4
        self.assertEqual(bank.choose(changed,schedule,np.array([3,3,3]))[0][0],1)


if __name__=='__main__':
    unittest.main()
