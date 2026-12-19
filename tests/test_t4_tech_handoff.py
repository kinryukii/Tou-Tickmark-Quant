import unittest
from unittest.mock import patch
import sqlite3,json
from contextlib import nullcontext
from tickmark import t4_tech_handoff as h


class PendingWriters(unittest.TestCase):
    def setUp(self):
        self.db=sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.executescript('CREATE TABLE attempts(id integer,status text,design_id text); CREATE TABLE designs(id text,stage text,spec text);')
        for i,target,cutoff,first,key,status in ((1,'T4',h.w.END,29,'a','started'),(2,'T4',h.w.END,59,'a','started'),
             (3,'T4','2025-01-01',29,'a','started'),(4,'T3',h.w.END,29,'a','started'),
             (5,'T4',h.w.END,29,'b','started'),(6,'T4',h.w.END,29,'a','completed')):
            spec=dict(protocol=dict(target=target,cutoff_exclusive=cutoff,opening=dict(first_decision=first),
                stage=h.dispatch.FIT_STAGE,family='denseforest'),input=dict(projection=dict(index=key,name='XLE'),scope='full'))
            self.db.execute('INSERT INTO designs VALUES(?,?,?)',(str(i),'fit',json.dumps(spec)))
            self.db.execute('INSERT INTO attempts VALUES(?,?,?)',(i,status,str(i)))

    def test_observe_only_and_restore(self):
        key=('XLE','denseforest')
        picked=h.running(self.db,'a')
        self.assertEqual(picked,{key:1})
        with patch.object(h.queue,'observed_workers',return_value=(('other','s/p',11),)):
            guard=h.WaitFor('a',picked)
        self.assertEqual(guard.dependencies(key),[key])
        self.assertEqual(len(guard.slots(None)),2)
        self.assertEqual(guard.dependencies(('XLV','denseforest')),[])
        self.assertEqual(guard.dependencies(('XLE','candidates')),[('XLE','intraday')])
        self.db.execute("UPDATE attempts SET status='failed' WHERE id=1")
        guard.last=float('-inf')
        with patch.object(h.dispatch,'_read',return_value=nullcontext(self.db)),patch.object(h.w,'emit'):
            self.assertEqual(guard.dependencies(key),[])
        self.assertEqual(len(guard.slots(None)),1)
        self.assertNotIn(key,guard.active)

    def test_duplicate(self):
        self.db.execute("UPDATE attempts SET status='started' WHERE id=6")
        with self.assertRaises(ValueError):
            h.running(self.db,'a')
