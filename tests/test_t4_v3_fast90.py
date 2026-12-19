import unittest
from contextlib import ExitStack
import numpy as np
from tickmark import t4_v3_fast90 as opt, t4_v3_fast85 as solver,t4_v3_fast8 as eig

class Pruning(unittest.TestCase):
    def test_proof(self):
        rng=np.random.default_rng(90)
        f,gemv=opt.library()
        used=returned=0
        for n in range(3,18):
            for style in range(72):
                x=rng.normal(size=(3*n,n))
                g=x.T@x
                if style%6==0:g=np.eye(n)
                e,u=np.linalg.eigh(g)
                ids=rng.permutation(n+6)[:n]
                c=rng.normal(size=(n+6,3))
                if style%5==0:c.fill(0)
                if style%3==0:c[:]=1.
                s=100. if style%7 else 1.e16
                trace=np.full((3,n),np.nan)
                j=opt.screen(f,gemv,e,u,c,ids,s,trace)
                rhs=c[ids,2]
                diag=np.square(u)@(1/e)
                beta=u@((u.T@rhs)/e)
                inc=np.square(beta)/diag
                self.assertTrue(trace.tobytes()==np.stack((diag,beta,inc)).tobytes(),(n,style))
                scale=128*np.finfo(float).eps*e[-1]/e[0]
                maximum=inc[1:].min()+scale*(abs(s)+np.abs(rhs*beta).sum())
                if j:
                    self.assertEqual([j],list(np.flatnonzero(inc[1:]<=maximum)+1))
                    used+=1
                else:
                    returned+=1
        self.assertGreater(used,500)
        self.assertGreater(returned,100)

    def test_fits(self):
        p=opt.previous
        sm=p.sm
        rng=np.random.default_rng(900)
        with ExitStack() as stack:
            stack.enter_context(p.geo.enabled(True))
            stack.enter_context(p.screen.enabled(True))
            stack.enter_context(p.enable('backward'))
            stack.enter_context(eig.enable('backward'))
            stack.enter_context(solver.enable('backward'))
            base=p.tm._prune_mars
            from functools import partial
            for i in range(16):
                x=rng.normal(size=(60+i*8,7))
                if i%3==0:x[:,3:]=0
                d=sm._Basis(np.zeros(7),np.ones(7)).full(x)
                g=d.T@d
                y=rng.normal(size=(len(x),3))
                spec=sm._Stats(g,d.T@y,float(y[:,2]@y[:,2]))
                def fit():
                    geo=sm._MarsGeometry(g)
                    return sm._mars(spec,8,geometry=geo,prune=partial(p.tm._prune_mars,geometry=geo,screens={}))
                source=fit()
                with opt.enable('backward',audit=True):
                    checked=fit()
                with opt.enable('backward'):
                    out=fit()
                for z in (checked,out):
                    self.assertTrue(source.columns.tobytes()==z.columns.tobytes())
                    self.assertTrue(source.coefficients.tobytes()==z.coefficients.tobytes())
            self.assertIs(base,p.tm._prune_mars)
