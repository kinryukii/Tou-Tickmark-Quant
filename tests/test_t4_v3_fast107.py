from types import SimpleNamespace
import unittest
import numpy as np
from tickmark import t4_v3_fast107 as fast
from tickmark.t4_research_ten_hooks import temporary

class SharedScaler(unittest.TestCase):
    def test_offsets(self):
        rng=np.random.default_rng(118)
        for n in (255,256,8192):
            S=rng.standard_normal((n,30,3),dtype='f')
            X=rng.standard_normal((n,14),dtype='f')
            scale=fast.seq._Scaling.fit(S,X,rng.normal(size=n))
            bundle={'temporal':{k:SimpleNamespace(scaling=scale) for k in ('tcn','lag_ridge')}}
            def score(bundle,x,s,*args):
                out=[]
                for stride in (256,2048):
                    for i in range(0,n,stride):
                        out.extend(z.tobytes() for z in scale.inputs(s[i:i+stride],x[i:i+stride]))
                out.extend(z.tobytes() for z in scale.inputs(s[1:],x[:-1]))
                out.extend(z.tobytes() for z in scale.inputs(s[:8].copy()+1,x[:8]))
                return out
            ref=score(bundle,X,S)
            with temporary(fast.run,'model_scores',score),fast.enable('candidates') as counts:
                self.assertEqual(fast.run.model_scores(bundle,X,S,None,None),ref)
                if n>=256:
                    self.assertEqual(counts['requested'],2*n)
                    self.assertEqual(counts['other'],2)
