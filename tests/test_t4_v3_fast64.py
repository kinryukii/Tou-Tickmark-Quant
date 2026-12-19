import unittest
import torch
from contextlib import nullcontext
from tickmark import t4_research_sequence as seq,t4_v3_fast64 as compact,t4_v3_fast61 as six
from tests import test_t4_v3_neural as prior

class Inference(unittest.TestCase):
    def test_fitted_weights_predictions(self):
        with six.enable('densesequence'):
            prior.SequenceTimeTests().compare_fits(compact)
    def test_layout_and_small_batches(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(14071)
            for nthreads in (1,seq.THREADS):
                torch.set_num_threads(nthreads)
                for p in (False,True):
                    with (six.enable('densesequence') if p else nullcontext()):
                        for width in (14,26):
                            original=seq._network('tcn',width).eval()
                            with compact.enable('densesequence') as c:
                                new=seq._network('tcn',width).eval()
                                new.load_state_dict(original.state_dict())
                                for n in (1,15,16,17,31,32,33,63,128,255,263,511,601,1023,1024,1025):
                                    x=torch.randn(n,width)
                                    y=torch.randn(n,30,5)
                                    for candles in (y,y.transpose(1,2).contiguous().transpose(1,2)):
                                        with torch.inference_mode():
                                            ref=original(x,candles)
                                            self.assertTrue(torch.equal(new(x,candles),ref),(p,width,nthreads,n))
                                self.assertGreater(c['predicted'],0)
                                self.assertGreater(c['fallback'],0)
