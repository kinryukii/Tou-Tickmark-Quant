import unittest
import numpy as np
from tickmark import t4_v3_fast136 as opt,t4_v3_fast133 as basis

class Block(unittest.TestCase):
    def test_all_arms_and_fallbacks(self):
        g=opt.group
        m=g.pair
        rng=np.random.default_rng(136)
        x=rng.normal(size=(36,316,26)).astype('f')
        x[::4,7,10]=np.nan
        x[-2:]=np.nan
        x[1,:50,0]=-0.
        original=x.tobytes()
        b=m._Basis(rng.normal(size=26),rng.random(26)+.01)
        def terms(paths=False):
            return tuple(m._Terms(np.arange(27),rng.normal(size=(27,3) if paths else 27)) for _ in range(2))
        common=terms()
        bias=rng.normal(size=(len(m.ETFS)+1,2,3))
        d={'ridge_paths':m._Prediction(b,terms(True),paths=True),
           'ridge_delta':m._Prediction(b,terms()),
           'mars':m._Prediction(b,common),
           'mars_sector_bias':m._Prediction(b,common,sector_columns=(5,2),effects=bias),
           'mars_sector':m._Prediction(b,common,sector_columns=(5,2),effects=-bias)}
        def fixed(a,n,side):
            return x if side==0 else -x
        def forecast(engine,models,out):
            for i,side in enumerate(models):
                data=g.b.fixed(None,316,i)
                for arm in g.PAIRED:
                    obj=side.get(arm)
                    if obj is None:
                        continue
                    for lo,hi in ((0,32),(32,34),(34,36)):
                        y=data[lo:hi].reshape(-1,26)
                        sec=np.ones(len(y),dtype='i1')
                        if i and obj is d['mars_sector_bias']:
                            sec[2]=0
                        if i and obj is d['mars_sector']:
                            sec[:]=2
                        out.append(obj.predict(y,sec).tobytes())
        with basis.enable('paired'),opt.temporary(g.b,'fixed',fixed),opt.temporary(g,'paired_predict',forecast):
            for modes,hit in (([d,d],True),([dict(d,mars=None)]*2,False)):
                expected=[]
                forecast(None,modes,expected)
                for limit in (0,32*316*64,opt.LIMIT):
                    out=[]
                    with opt.temporary(opt,'LIMIT',limit),opt.enable('paired') as cnt:
                        g.paired_predict(None,modes,out)
                    self.assertEqual(out,expected)
                    self.assertEqual(bool(cnt['rows']),bool(limit) and hit)
        self.assertEqual(x.tobytes(),original)
