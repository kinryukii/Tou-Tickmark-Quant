"""Check the dispatch boundary and unchanged parent implementations without a quote archive."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tickmark import (t4_tech_runtime_run as dispatch,t4_tech_runtime_perf as proof,
                      t4_tech_runtime_scope as scope,t4_tech_runtime as ops,t4_tech_time_rules as timing,
                      t4_tech_train as train,t4_wide_four as four)
from tools import t4_tech_full as queue


class Validation(unittest.TestCase):
    def test_gates(self):
        base=dict(input_rows='ids',short=2,proof='same',rows=20,wall=3.,cpu=3.,allocated=6*proof.MIB,
                  resource=dict(job_peak_commit_bytes=330*proof.MIB,process_peak_working_set_bytes=310*proof.MIB))
        self.assertTrue(proof.assess(base,dict(base,wall=2,cpu=2))['approved'])
        self.assertFalse(proof.assess(base,dict(base,wall=4,cpu=2))['approved'])
        self.assertFalse(proof.assess(base,dict(base,wall=2,cpu=2,allocated=10*proof.MIB))['approved'])
        for other in (dict(input_rows='other'),dict(short=0),dict(proof='changed'),dict(rows=10)):
            with self.assertRaises(ValueError):
                proof.assess(base,dict(base,**other))

    def test_subjects(self):
        args=SimpleNamespace(key='index',profile='compute',serial='serialize',receipt='receipt',
                             efficiency=dict(subjects=['XLP']),mode='stocks')
        launch=dispatch.Workers(args)
        argv=['python','-B','-u','-m','tickmark.t4_tech_train','index','compute','serialize','XLE','forest']
        self.assertEqual(launch.command(argv),argv)
        for p in train.PHASES:
            a=launch.command([*argv[:-2],'XLP',p])
            self.assertEqual(a[:4],argv[:4])
            self.assertEqual(a[4:], [dispatch.MODULE,*argv[5:8],'receipt','XLP',p])
        args.mode='advance'
        with self.assertRaises(ValueError):
            launch.command(argv)
        with self.assertRaises(ValueError):
            launch.command([*argv[:7],'different','XLP','forest'])

    def test_subset(self):
        items=[*dispatch.EARLY,('XLP','intraday'),('XLP','context'),('XLF','context')]
        policy=dict(origin=8000,subjects=sorted({name for name,_ in dispatch.EARLY}))
        checkpoint=dict(trial=8000,check=False,failed={},items=list(map(queue.batch.slug,items)))
        checkpoint['queued']=checkpoint['items'][:-1]
        self.assertEqual(dispatch.subset(items,policy,checkpoint),items[:-1])
        for bad in (dict(trial=7999),dict(queued=checkpoint['queued'][1:]),dict(failed={'broken':{}})):
            with self.assertRaises(ValueError):
                dispatch.subset(items,policy,dict(checkpoint,**bad))

    def test_scope_unwinds(self):
        policy=dict(subjects=['XLP'],choices=list(ops.STEPS))
        original=train.sampled.apply
        origin=scope.view.provider
        self.assertIn('advance',queue.ACTIVE)
        with patch.object(scope,'roster',return_value=policy):
            with self.assertRaises(ValueError),scope.resource('k','c','s','r','XLV','forest'):
                pass
            with timing.activate(),scope.resource('k','c','s','r','XLP','sequence'):
                conf=dict(profile='c',opening=[1,2,3,4,6],certified=[1,2,3,4,5])
                with train.sampled.apply(conf,'sequence'):
                    self.assertIs(four.layout,ops.layout)
                    self.assertIs(four.b.fixed,ops.realtime)
                    self.assertIs(four.seq.expand_sequence,ops.expand)
                with self.assertRaises(ValueError),train.sampled.apply(conf,'terminal'):
                    pass
            self.assertIs(train.sampled.apply,original)
            self.assertIs(scope.view.provider,origin)


if __name__=='__main__':
    unittest.main()
