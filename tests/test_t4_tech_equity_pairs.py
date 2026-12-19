"""Use only synthetic names and trial records to test resumption and projection guards."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
import json,sqlite3,unittest
from tickmark import t4_tech_equity_pairs as pairs


class PairCoverage(unittest.TestCase):
    def test_partition(self):
        archive={pairs.view.P,*pairs.rel.themes.THEMES,'A'}
        self.assertEqual(pairs.outstanding(['A','B','C'],archive,{'B'}),['C'])
        for prior,live in ((archive,{'A'}),(archive,{'D'}),(archive-{pairs.view.P},set())):
            with self.assertRaises(ValueError):
                pairs.outstanding(['A','B','C'],prior,live)

    def test_registered_fit(self):
        db=sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript('create table attempts(status text,design_id text); create table designs(id text,spec text,stage text)')
        for n,when,start,phase in [('a',pairs.w.END,29,'completed'),('b',pairs.w.END,60,'completed'),
            ('c','2025-01-01',29,'completed'),('d',pairs.w.END,29,'started')]:
            doc=dict(protocol=dict(target='T4',family='context',cutoff_exclusive=when,opening=dict(first_decision=start)),
                     input=dict(scope='full'))
            db.execute('insert into designs values (?,?,?)',(n,json.dumps(doc),'fit'))
            db.execute('insert into attempts values (?,?)',(phase,n))
        self.assertEqual([pairs.complete_fit(db,x,'context') for x in 'abcd'],[True,False,False,False])
        self.assertFalse(pairs.complete_fit(db,'a','individual'))

    def test_projection(self):
        cfg=SimpleNamespace(key='x',profile='p',serial='s')
        history=[]
        @contextmanager
        def base(cfg,name):
            history.append('lookup '+name)
            yield name
        @contextmanager
        def resource(*args):
            history.append('resource '+args[-2])
            yield
        with patch.object(pairs.rel,'provider',base),patch.object(pairs.scope,'resource',resource):
            with pairs.matching(['x','p','s','r'],dict(subjects=['B'])):
                for name in ['A','B',pairs.view.ALL]:
                    with pairs.rel.provider(cfg,name) as output:
                        self.assertEqual(output,name)
                cfg.serial='other'
                with self.assertRaises(ValueError):
                    with pairs.rel.provider(cfg,'B'):
                        pass
            self.assertIs(pairs.rel.provider,base)
        self.assertEqual(history,['lookup A','resource B','lookup B','lookup '+pairs.view.ALL])
