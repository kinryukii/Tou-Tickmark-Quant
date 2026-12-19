from types import SimpleNamespace
import unittest
from tickmark import t4_v3_candidate_review as adapter
from tickmark.t4_research_ten_hooks import temporary

class EmptyParent(unittest.TestCase):
    def test_only_verified_empty_inputs_get_a_null_head(self):
        core=adapter.core
        original=core.reference
        codes=core.CODE
        bk=SimpleNamespace(label='A',n=0,commits=['asset'])
        parent=dict(source=core.storage.digest(bk.commits),label='A',group='intraday',cutoff=core.w.END,
            origins=0,fits=0,rows=0,reason='no eligible data',design='signed')
        def fake(bk,k,cfg):
            return core.disk.complete(bk.label,'intraday')
        with temporary(core,'reference',fake),temporary(core.disk,'complete',lambda *args:parent),adapter.adapted():
            self.assertIsNone(core.reference(bk,'candidates',None)['head'])
            self.assertNotIn('head',parent)
            self.assertNotIn('head',core.reference(bk,'window',None))
            for k,z in [('rows',1),('origins',1),('head','changed'),('source','bad'),('design',None)]:
                with temporary(core.disk,'complete',lambda *args:dict(parent,**{k:z})):
                    with self.assertRaises(ValueError):
                        core.reference(bk,'candidates',None)
            bk.n=9
            self.assertNotIn('head',core.reference(bk,'candidates',None))
        self.assertIs(core.reference,original)
        self.assertIs(core.CODE,codes)
