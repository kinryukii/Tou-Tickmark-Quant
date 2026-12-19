"""Safeguarded small-sample solver for the existing exact T6 pinball objective."""
import numpy as np
from scipy.optimize import brentq, minimize
from . import t6_a2_fit as fit
from .t6_a2_local_plan import require


def quantile(z,y,w,tau,pen):
    # Small groups can have fewer observations inside the smoothing band than
    # coefficients. Damping regulates the direction, never the target objective.
    beta=np.zeros(z.shape[1])
    beta[0]=fit.risk._quantile(y,w,tau)
    reg=np.full(len(beta),pen)
    reg[0]=0.
    diag=np.diag(reg)
    diag[0,0]=1.e-5
    total=0
    lower=tau-1.
    bound=fit.risk.PINBALL_DUAL_GAP
    def certify(dual):
        gap=fit.certificate(z,y,w,tau,pen,beta,dual)
        if -1.e-10<=gap<=bound:
            return dict(duality_gap=max(0.,gap),iterations=total,solver="safeguarded")
    for eps in (.003,.00020,.000012):
        r=y-z@beta
        for _ in range(42):
            total+=1
            dual=w*np.clip(r/eps,lower,tau)
            grad=reg*beta-z.T@dual
            if abs(grad[0])<1.e-5 and grad[1:]@grad[1:]<8.e-6*pen:
                info=certify(dual)
                if info:
                    return beta,info
                if grad@grad<1.e-14:
                    break
            active=(r>eps*lower)&(r<eps*tau)
            x=z[active]
            h=(x.T*(w[active]/eps))@x+diag
            step=np.linalg.solve(h,grad)
            change=z@step
            linear=(reg*beta)@step
            quad=(reg*step)@step
            scale=w*change
            def slope(a):
                return scale@np.clip((r+a*change)/eps,lower,tau)-linear+quad*a
            size=1.
            if slope(1.)>0.:
                if slope(0.)>=0:
                    break
                # Unlike fixed 14-step bisection, this resolves steps much smaller
                # than 1e-4 when the intercept direction is nearly unidentifiable.
                size=brentq(slope,0.,1.,xtol=1.e-15,rtol=1.e-7,maxiter=100)
            beta-=size*step
            r+=size*change
    # Safeguard for highly collinear or tied input. Check the same nonsmooth gap.
    for eps in (.000008,.000002):
        def objective(b):
            r=y-z@b
            dual=np.clip(r/eps,lower,tau)
            value=(w@((r-.5*eps*dual)*dual)+.5*((reg*b)@b))
            return value,reg*b-z.T@(w*dual)
        opt=minimize(objective,beta,jac=True,method="L-BFGS-B",
                     options=dict(maxiter=1600,ftol=1.e-15,gtol=1.e-10,maxls=60,maxcor=24))
        total+=int(opt.nit)
        beta=opt.x
        info=certify(w*np.clip((y-z@beta)/eps,lower,tau))
        if info:
            return beta,dict(info,solver="safeguarded-lbfgs")
    return fit.risk._pinball_l2(z,z.T@z,y,w,tau,pen,beta)


def model(x,y,days,anchors,pen,taus=fit.T):
    z,w,params=fit.scaled(x,days)
    values=[quantile(z,y-anchors[:,j],w,t,pen) for j,t in enumerate(taus)]
    require(all(np.isfinite(b).all() and v["duality_gap"]<=fit.risk.PINBALL_DUAL_GAP for b,v in values),
            "Pinball certificate")
    return dict(params,penalty=pen,coef=[b.tolist() for b,_ in values],checks=[v for _,v in values])


def conditional(x,y,days,pen):
    hit=y>=fit.risk.THRESHOLD-1.e-12
    if hit.sum()<fit.risk.MIN_SEVERITY_EVENTS or len(np.unique(days[hit]))<fit.risk.MIN_SEVERITY_DATES:
        return None
    x,y,days=x[hit],y[hit],days[hit]
    w=fit.risk._weights(days)
    base=[fit.risk._quantile(y,w,t) for t in fit.risk.QUANTILES]
    fitted=model(x,y,days,np.zeros((len(y),2)),pen,fit.risk.QUANTILES)
    return dict(fitted,base=base,events=len(y),dates=len(np.unique(days)))
