"""Pre-13 and measured code paths retain the first fit IDs in both catalogs."""
import unittest
from types import SimpleNamespace
from tickmark import t4_tech_pending as p


class Pending(unittest.TestCase):
    def test_route(self):
        args=SimpleNamespace(key='a',profile='b',serial='c',receipt='d',
            mode='stocks',efficiency=dict(subjects=['hold_new']))
        worker=p.rt.Workers(args)
        choose=p.dispatch.command(p.command(p.rt.Workers.command))
        cmd=['python','-B','-u','-m','tickmark.t4_tech_train','a','b','c','XLI','backward']
        for method in ('forest','backward','denseforest','ledger','score'):
            cmd[-1]=method
            self.assertEqual(choose(worker,cmd),cmd[:4]+[p.MODULE,'a','b','c','d','XLI',method])
        cmd[-1]='intraday'
        self.assertEqual(choose(worker,cmd),cmd)
        cmd[-2]='hold_new'
        self.assertEqual(choose(worker,cmd)[4],p.dispatch.MODULE)
        cmd[-2:]=['per_security','individual']
        self.assertEqual(choose(worker,cmd),cmd)

    def test_previous_tasks_win(self):
        root=dict(code={},input=dict(projection=dict(index='index',name='XLI')))
        proof={'backward':('receipt',{18:'k'})}
        previous={'backward':(p.run.key_for(root),{})}
        self.assertIs(p.stamp(root,'backward',proof,previous),root)
        self.assertIs(p.stamp(root,'intraday',proof,{}),root)
        stamped=p.stamp(root,'backward',proof,{})
        self.assertIs(stamped['input']['projection'],root['input']['projection'])
        self.assertEqual(stamped['input']['original_profile_comparison'],'receipt')
        saved={'backward':(p.run.key_for(stamped),{18:'k'})}
        self.assertEqual(stamped,p.stamp(root,'backward',proof,saved))
        with self.assertRaises(ValueError):
            p.stamp(root,'backward',{},saved)
        with self.assertRaises(ValueError):
            p.stamp(root,'backward',{'backward':('different',{18:'k'})},saved)

    def test_unknown_or_without_measurements(self):
        with self.assertRaises(ValueError):
            p.plain.released(None,(),'legacy',[18])
        with self.assertRaises(ValueError):
            p.plain.compare((),[101],[102])
        with self.assertRaises(ValueError):
            p.plain.compare((),[101,102],[102,104])


if __name__=='__main__':
    unittest.main()
