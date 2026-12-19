import unittest
from unittest.mock import patch
from types import SimpleNamespace
from contextlib import contextmanager
from tools import t4_v3_terminal_ready as t

class Admission(unittest.TestCase):
    def test_admit_actual_sample_and_restore(self):
        def batches():
            for n in (20,0,108):
                yield (range(n),object(),object(),object())
        data=list(batches())
        calls=[]
        @contextmanager
        def active(*args):
            with patch.object(t.final,'sample',lambda *a:iter(data)):
                yield {}
        def guard():
            return {'system_available_physical_bytes':620*2**20}
        bk=SimpleNamespace(label='XLK')
        prior=t.final.sample
        with patch.object(t.pressure,'applying',active),patch.object(t.w,'emit'),patch.object(t.v,'JobMeter'),patch.object(t.pressure,'headroom',lambda meter,n:calls.append(n)),t.admission():
            with t.pressure.applying(bk,'terminal') as totals:
                stream=t.final.sample(bk,None,None,2,1,guard)
                for d in data:
                    self.assertIs(next(stream),d)
                self.assertFalse(calls)
                self.assertEqual(list(stream),[])
                self.assertEqual(calls,[t.minimum(128)])
                self.assertEqual(totals['admission_count'],1)
            with self.assertRaises(ValueError),t.pressure.applying(bk,'smooth'):
                pass
        self.assertIs(t.final.sample,prior)
        self.assertGreaterEqual(t.minimum(17776274),1721)
        self.assertFalse(list(t.drain([],lambda n:self.fail())))
        self.assertRaises(ValueError,t.minimum,-1)
    def test_bad_source(self):
        def source():
            yield (range(100),)
            raise LookupError('broken')
        with self.assertRaises(LookupError):
            list(t.drain(source(),lambda n:self.fail()))
