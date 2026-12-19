"""Synthetic equivalence checks on T4 sequence accelerations. No price files."""
import unittest
import numpy as np
from tickmark import t4_research_sequence as seq, t4_sector_sequence as dual
from tickmark import t4_v3_fast61 as six
from tickmark import t4_tech_r22 as eager, t4_v3_fast62 as rows

class SequenceTimeTests(unittest.TestCase):
    def test_forward_and_parameter_gradients(self):
        import torch
        previous=torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,previous)
        base=seq._network
        with torch.random.fork_rng(devices=[]):
            for threads in (1,seq.THREADS):
                torch.set_num_threads(threads)
                for seed in (47,334,1741,9134):
                    torch.manual_seed(seed)
                    for n in (1,3,15,16,17,31,53,64,117,256,511,513,999,1023,1024):
                        net=base('tcn',14)
                        with six.enable('densesequence') as activity:
                            check=seq._network('tcn',14)
                            check.load_state_dict(net.state_dict())
                            x=torch.randn(n,14)
                            candles=torch.randn(n,30,5)
                            y=torch.randn(n,4)
                            a,b=net(x,candles),check(x,candles)
                            self.assertTrue(torch.equal(a,b),(threads,seed,n))
                            for out in (a,b):
                                torch.nn.functional.huber_loss(out,y).backward()
                            for k,p in net.named_parameters():
                                self.assertTrue(torch.equal(p.grad,check.get_parameter(k).grad),(k,threads,seed,n))
                            self.assertEqual(activity['reduced'],n if n>=16 else 0)
                        self.assertIs(seq._network,base)

    def compare_fits(self,mod):
        import torch
        from contextlib import nullcontext
        rng=np.random.default_rng(231)
        n=3073
        x=rng.normal(size=(n,14)).astype('f')
        candles=rng.normal(size=(n,30,5)).astype('f')
        labels=rng.normal(size=(n,4)).astype('f')
        labels[1250::54,1]=np.nan
        labels[1260::29]=np.nan
        x[1330,3]=np.nan
        candles[1377,4,1]=np.nan
        assets=np.ones(n,'i')
        def batches():
            for s in (slice(0,2150),slice(2150,None)):
                yield x[s],labels[s],assets[s],candles[s]
        def pairs():
            for s in (slice(0,2048),slice(2048,None)):
                a=np.nan_to_num(labels[s])
                q=np.arange(2*len(a)).reshape(-1,2)%5 / 6.
                yield np.pad(np.nan_to_num(x[s]),((0,0),(0,len(dual.STATIC_SCALE)-14))),a,q,assets[s],assets[s],candles[s]
        for pair in (False,True):
            phase='densepairedseq' if pair else 'densesequence'
            if phase not in mod.PHASES:
                continue
            def evaluate(enabled):
                with eager.enabled(True), (mod.enable(phase) if enabled else nullcontext()) as activity:
                    items=dual.fit_pair(pairs) if pair else {k:seq.fit_sequence(k,batches) for k in ('sequence_linear','tcn')}
                    results={}
                    for k,model in items.items():
                        pred=(model.predict(next(pairs())[0],candles[:2048]) if pair
                              else model.predict(x,assets,candles))
                        results[k]=(model.training_rows,model.head_counts,model.weights,pred)
                    if enabled:
                        self.assertGreater(sum(v for k,v in activity.items() if k!='fallback'),0)
                    return results
            old,new=evaluate(False),evaluate(True)
            for name in old:
                self.assertEqual(old[name][:2],new[name][:2])
                a,b=old[name][2],new[name][2]
                self.assertEqual(a.keys(),b.keys())
                for k in a:
                    np.testing.assert_array_equal(a[k],b[k])
                np.testing.assert_array_equal(old[name][3],new[name][3])

    def test_complete_sliced_and_partial(self):
        self.compare_fits(rows)
        with six.enable('densesequence'):
            self.compare_fits(rows)
        a=np.arange(40).reshape(10,4)
        used=dict(slices=0)
        wrapped=rows.Rows(a,used)
        for index in [[0,1,2],[1,2,4],[2,2,4],[-2,-1],[3],[7,4],[]]:
            ix=np.asarray(index,dtype=np.intp)
            np.testing.assert_array_equal(wrapped[ix],a[ix])
        self.assertEqual(used['slices'],2)

    def test_original_and_paired_fits(self):
        self.compare_fits(six)

if __name__=='__main__':
    unittest.main()
