"""Admission and repeatability checks for measured stock methods, without historical data."""
import unittest
from types import SimpleNamespace
from tickmark import t4_tech_dispatch as d


class RoutingTests(unittest.TestCase):
    def test_original_worker_identity(self):
        args=SimpleNamespace(key='a',profile='b',serial='c',receipt='r',mode='stocks',
                             efficiency=dict(subjects=['hold_test']))
        worker=d.rt.Workers(args)
        pick=d.command(d.rt.Workers.command)
        argv=['python','-B','-u','-m','tickmark.t4_tech_train','a','b','c','XLI','backward']
        self.assertEqual(pick(worker,argv),argv)
        argv[-2]='hold_test'
        for stage in ('backward','denseforest','ledger','score'):
            argv[-1]=stage
            self.assertEqual(pick(worker,argv),argv[:4]+[d.MODULE,'a','b','c','r','hold_test',stage])

    def test_failed_or_unpaired_is_blocked(self):
        release={}
        for rec in [dict(approved=False),dict(approved=True,methods=[]),
                    dict(approved=True,methods=['forest'],prefix=[19],step=20)]:
            with self.assertRaises(ValueError):
                d.add(release,rec,'z')

    def test_old_and_new_can_coexist(self):
        release={}
        first=dict(approved=True,methods=['denseforest'],prefix=[],step=19)
        d.add(release,first,'x')
        d.add(release,first,'x')
        d.add(release,dict(first,prefix=[19],step=20),'y')
        self.assertEqual(d.choose(release,{},'denseforest'),{19:'x',20:'y'})
        self.assertEqual(d.choose(release,{'denseforest':('prior',{})},'denseforest'),{})
        self.assertEqual(d.choose(release,{'denseforest':('prior',{19:'x'})},'denseforest'),{19:'x'})
        self.assertEqual(d.choose(release,{},'forest'),{})
        with self.assertRaises(ValueError):
            d.add(release,first,'replaced')
        with self.assertRaises(ValueError):
            d.choose(release,{'denseforest':('old',{20:'y'})},'denseforest')

    def test_new_code_binds_one_method_only(self):
        spec=dict(code={'one':'1'},input=dict(projection={'name':'hold_test'}))
        self.assertIs(d.annotate(spec,'forest',{}),spec)
        result=d.annotate(spec,'denseforest',{19:'x'})
        self.assertNotEqual(d.run.key_for(spec),d.run.key_for(result))
        self.assertEqual(result['input']['projection'],spec['input']['projection'])
        self.assertIn('t4_tech_r19',result['code'])
        self.assertNotIn('runtime_checks',spec['input'])
        with self.assertRaises(ValueError):
            d.annotate(spec,'intraday',{19:'x'})


if __name__=='__main__':
    unittest.main()
