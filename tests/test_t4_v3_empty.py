"""Only a verified zero-eligible intraday receipt can supply an empty reference."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tickmark import storage,t4_v3_store as disk,t4_v3_pressure as p,t4_wide as w

class Empty(unittest.TestCase):
    def test_empty(self):
        bk=SimpleNamespace(label='etf_ARTY_0',n=0,commits=['grid','etf_ARTY_0'])
        x=dict(design='expected',label=bk.label,source=storage.digest(bk.commits),group='intraday',cutoff=w.END,
               origins=0,fits=0,rows=0,reason='no eligible data')
        for phase in ['candidates','terminal']:
            with patch.object(disk,'complete',return_value=x),p.empty_parent(bk,phase):
                self.assertIsNone(disk.complete(bk.label,'intraday')['head'])
                self.assertNotIn('head',disk.complete(bk.label,'paired'))
            for bad in (dict(rows=1),dict(source='changed'),dict(head='unrelated'),dict(fits=1),dict(label='wrong')):
                with patch.object(disk,'complete',return_value=dict(x,**bad)),p.empty_parent(bk,phase):
                    with self.assertRaises(ValueError):
                        disk.complete(bk.label,'intraday')
        bk.n=1
        with patch.object(disk,'complete',return_value=x),p.empty_parent(bk,'terminal'):
            self.assertNotIn('head',disk.complete(bk.label,'intraday'))
