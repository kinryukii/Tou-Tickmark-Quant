import unittest
from threadpoolctl import threadpool_info
from tickmark import t4_v3_fast102 as fast
from tickmark.t4_research_ten_hooks import temporary

class Inventory(unittest.TestCase):
    def test_nested_and_restored(self):
        seq=fast.seq
        base=seq.threadpool_limits
        def state():
            return [(e['filepath'],e['num_threads']) for e in threadpool_info() if e['user_api']=='blas']
        def check():
            for _ in range(3):
                before=state()
                with seq.threadpool_limits(limits=seq._TCN['cpu_threads'],user_api='blas'):
                    self.assertTrue(all(n==2 for _,n in state()))
                self.assertEqual(state(),before)
            raise RuntimeError('expected')
        with temporary(fast.family,'predict',check),fast.enable('candidates') as counts:
            with self.assertRaisesRegex(RuntimeError,'expected'):
                fast.family.predict()
            self.assertGreater(counts['reused'],0)
            self.assertIs(seq.threadpool_limits,base)
