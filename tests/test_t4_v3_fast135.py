import unittest
import numpy as np
from tickmark import t4_v3_fast135 as opt,t4_v3_fast133 as basis

class RawTerms(unittest.TestCase):
    def test_independent_effects_sides_and_slices(self):
        rng=np.random.default_rng(135)
        m=opt.group.pair
        X=rng.normal(size=(4,316,26)).astype('f')
        X[::3,5,4]=np.nan
        original=X.tobytes()
        b=m._Basis(np.zeros(26),np.ones(26))
        def terms():
            return tuple(m._Terms(np.arange(27),rng.normal(size=27)) for _ in range(2))
        shared=terms()
        bias=rng.normal(size=(len(m.ETFS)+1,2,3))
        d={'mars':m._Prediction(b,shared),
           'mars_sector_bias':m._Prediction(b,shared,sector_columns=(5,2),effects=bias),
           'mars_sector':m._Prediction(b,shared,sector_columns=(5,2),effects=-bias),
           'ridge_delta':m._Prediction(b,terms())}
        other=dict(d,mars_sector=m._Prediction(b,terms()))
        def fixed(sign):return X*sign
        def forecast(engine,models,out):
            for sign,table in zip((1,-1),models,strict=True):
                design=opt.group.b.fixed(sign)
                for obj in table.values():
                    for sl in (slice(0,2),slice(2,4),slice(1,2)):
                        x=design[sl].reshape(-1,26)
                        out.append(obj.predict(x,np.ones(len(x),dtype='i1')).tobytes())
        g=opt.group
        with basis.enable('paired'),opt.temporary(g.b,'fixed',fixed),opt.temporary(g,'paired_predict',forecast):
            expected=[]
            forecast(None,[d,other],expected)
            for limit in (0,opt.LIMIT):
                out=[]
                with opt.temporary(opt,'LIMIT',limit),opt.enable('paired') as cnt:
                    g.paired_predict(None,[d,other],out)
                self.assertEqual(out,expected)
                self.assertEqual(cnt['rows']>0,limit>0)
        self.assertEqual(X.tobytes(),original)
        self.assertTrue(X.flags.writeable)
