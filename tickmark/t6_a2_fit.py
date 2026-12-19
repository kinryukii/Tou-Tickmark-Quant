"""Learners used by T6. Date weights and certification match the existing gap fits."""
from functools import lru_cache
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from . import t2_tech_learners as tech, t6_gap_fit as risk, t6_gap_recalibrate as recal
from .t6_a2_plan import LAYOUT, require, T
from .t6_overnight_proxy_fit import MIN_TRAIN_DATES, MIN_TAIL_DATES

METHODS = dict(quantile="unpenalized intercept, 0.5*lambda*L2^2. Exact pinball gap <=2e-6",
               logistic="shared logistic L-BFGS. Elastic net via signed nonnegative coefficient split",
               probability_calibration="mature prior expanding P OOF intercept, never in-sample",
               trees=dict(version=tech.TREE_VERSIONS["lightgbm"],seed=611,threads=1,bin_count=63,
                          objective=["binary","quantile-offset"],l2=1.0),
               hazard="discrete pooled logistic, post-shock A2 + indicators for days 2-5",
               preprocessing="own training-date weighted mean and variance. No validation imputation")


@lru_cache(maxsize=1)
def light():
    runtime=LAYOUT.path("training","engineering","t2","tech_vtwo",tech.RUNTIME)
    if str(runtime) not in sys.path:
        sys.path.insert(0,str(runtime))
    import lightgbm
    require(lightgbm.__version__==tech.TREE_VERSIONS["lightgbm"], "Unexpected tree runtime")
    return lightgbm


def design(x, params):
    z=(x-np.asarray(params["center"]))/np.asarray(params["scale"])
    return np.column_stack((np.ones(len(z)),z))


def scaled(x,days):
    require(len(x)>0 and len(days)==len(x) and np.isfinite(x).all(),"Incomplete training matrix")
    w=risk._weights(days)
    center=w@x
    scale=np.sqrt(w@np.square(x-center))
    scale[scale<1e-12]=1.
    params=dict(center=center.tolist(),scale=scale.tolist())
    return design(x,params),w,params


def certificate(x,y,w,tau,pen,beta,dual):
    # Match the reference ADMM solver's feasible dual. Smoothing is used only to
    # locate a solution. Acceptance uses the original, nonsmoothed pinball loss.
    dual=np.clip(dual,w*(tau-1.),w*tau)
    offset=dual.sum()
    if offset:
        room=dual-w*(tau-1.) if offset>0 else w*tau-dual
        dual-=room*(offset/room.sum())
    u=x[:,1:].T@dual
    slopes=beta[1:]
    primal=w@risk._pinball(y,x@beta,tau)+.5*pen*(slopes@slopes)
    bound=dual@y-.5/pen*(u@u)
    return float(primal-bound)


def pinball(x,y,w,tau,pen):
    """Damped Newton search in the Huber transition band, with exact dual check."""
    beta=np.zeros(x.shape[1])
    beta[0]=risk._quantile(y,w,tau)
    reg=np.full(len(beta),pen)
    reg[0]=0.
    it=0
    for eps in (.0005,.00005,.000005):
        r=y-x@beta
        for _ in range(28):
            it+=1
            g=np.clip(r/eps,tau-1.,tau)
            dual=w*g
            grad=reg*beta-x.T@dual
            if abs(grad[0])<1e-5 and np.linalg.norm(grad[1:])<np.sqrt(1.e-5*pen):
                gap=certificate(x,y,w,tau,pen,beta,dual)
                if -1.e-10<=gap<=risk.PINBALL_DUAL_GAP:
                    return beta,dict(iterations=it,duality_gap=max(gap,0.),solver="certified-newton")
                if np.linalg.norm(grad)<1e-7:
                    break
            h=(r>eps*(tau-1.))&(r<eps*tau)
            z=x[h]
            H=(z.T*(w[h]/eps))@z+np.diag(reg)
            H[0,0]+=1.e-6
            step=np.linalg.solve(H,grad)
            delta=x@step
            # Exact line search on the convex, piecewise quadratic approximation.
            def derivative(a):
                return (w@((np.clip((r+a*delta)/eps,tau-1.,tau))*delta)-
                        (reg*(beta-a*step))@step)
            a=1.
            if derivative(1.)>0:
                lo,hi=0.,1.
                for _ in range(14):
                    a=(lo+hi)*.5
                    if derivative(a)>0:
                        hi=a
                    else:
                        lo=a
                a=(lo+hi)*.5
            beta-=a*step
            r+=a*delta
    beta,info=risk._pinball_l2(x,x.T@x,y,w,tau,pen,beta)
    return beta,dict(info,solver="reference-admm",newton=it)


def fit_quantile(x,y,days,anchors,pen,taus=T):
    z,w,p=scaled(x,days)
    fits=[pinball(z,y-anchors[:,k],w,tau,pen) for k,tau in enumerate(taus)]
    return dict(p,penalty=pen,coef=[b.tolist() for b,_ in fits],checks=[c for _,c in fits])


def predict_quantile(model,x,anchor):
    raw=anchor+design(x,model)@np.asarray(model["coef"]).T
    return np.sort(raw,axis=1),np.any(np.diff(raw,axis=1)<0,axis=1)


def elastic(x,y,w,pen,mix,initial):
    # Penalize slopes only. Splitting a slope into p-n yields the exact L1 objective.
    n=x.shape[1]-1
    def unpack(u):
        return np.r_[u[0],u[1:n+1]-u[n+1:]]
    def loss(u):
        beta=unpack(u)
        score=x@beta
        residual=expit(score)-y
        grad=x.T@(w*residual)
        grad[1:]+=pen*(1-mix)*beta[1:]
        value=(w@(np.logaddexp(0.,score)-y*score)+pen*mix*u[1:].sum()+
               .5*pen*(1-mix)*(beta[1:]@beta[1:]))
        return value,np.r_[grad[0],grad[1:]+pen*mix,-grad[1:]+pen*mix]
    opt=minimize(loss,np.r_[initial[0],np.zeros(2*n)],method="L-BFGS-B",jac=True,
                 bounds=[(None,None)]+[(0.,None)]*(2*n),
                 options=dict(gtol=1.e-9,ftol=1.e-14,maxiter=600,maxls=60))
    pg=opt.jac.copy()
    pg[1:]=np.where(opt.x[1:]==0,np.minimum(pg[1:],0.),pg[1:])
    err=float(abs(pg).max())
    require(err<2.e-6 and np.isfinite(opt.fun),"EN projected gradient "+str(err))
    beta=unpack(opt.x)
    return beta,dict(iterations=int(opt.nit),gradient_max=err,active=int((beta[1:]!=0).sum()))


def fit_logistic(x,y,days,pen,mix=0.):
    z,w,p=scaled(x,days)
    require(y.any() and not y.all(),"Both classes required")
    initial=np.r_[logit(w@y),np.zeros(x.shape[1])]
    if mix:
        b,info=elastic(z,y,w,pen,mix,initial)
    else:
        b,info=risk._logistic(z,y,w,pen,initial)
    return dict(p,penalty=pen,mix=mix,coef=b.tolist(),checks=info)


def logodds(model,x):
    return design(x,model)@model["coef"]


def calibration(history, start):
    use=[(d,s,y,ns) for d,s,y,ns in history if len(d) and d.min()+5<start]
    if not use:
        return dict(status="no_mature_history",intercept=0.,fit_rows=0)
    d,s,y,ns=[np.concatenate(x) for x in zip(*use)]
    ok=(d+5<start)&np.isfinite(s)&np.isfinite(y)
    return recal._fit_shift(s[ok],y[ok].astype(bool),d[ok],ns[ok])


def fit_tree(x,y,days,recipe,alpha=None):
    lib=light()
    params=dict(objective="binary" if alpha is None else "quantile",verbosity=-1,metric="None",
        num_leaves=2**recipe["depth"],max_depth=recipe["depth"],min_data_in_leaf=recipe["min_leaf"],
        learning_rate=recipe["learning_rate"],max_bin=63,lambda_l2=1.,feature_fraction=1.,
        num_threads=1,deterministic=True,force_col_wise=True,seed=611)
    if alpha is not None:
        params["alpha"]=alpha
    train=lib.Dataset(np.ascontiguousarray(x),label=y.astype(float),
                      weight=risk._weights(days)*len(y),free_raw_data=True)
    bst=lib.train(params,train,num_boost_round=recipe["trees"])
    return bst.model_to_string()


def tree_predict(model,x):
    if not len(x):
        return np.empty(0)
    return light().Booster(model_str=model).predict(x,num_threads=1)


def support(days, y, anchor=None):
    count=len(np.unique(days))
    info=dict(rows=len(days),dates=count,latest_day=int(days.max()) if len(days) else None)
    if anchor is not None:
        lo=len(np.unique(days[y<=anchor[:,0]]))
        hi=len(np.unique(days[y>anchor[:,2]]))
        return count>=MIN_TRAIN_DATES and min(lo,hi)>=MIN_TAIL_DATES,dict(info,low_dates=lo,high_dates=hi)
    pos=int(y.sum())
    return count>=MIN_TRAIN_DATES and min(pos,len(y)-pos)>=risk.MIN_PROBABILITY_PER_CLASS,dict(
        info,events=pos,event_dates=len(np.unique(days[y.astype(bool)])))


def severity(x,y,days,pen):
    hit=y>=risk.THRESHOLD-1.e-12
    if hit.sum()<risk.MIN_SEVERITY_EVENTS or len(np.unique(days[hit]))<risk.MIN_SEVERITY_DATES:
        return None
    x,y,days=x[hit],y[hit],days[hit]
    w=risk._weights(days)
    base=[risk._quantile(y,w,t) for t in risk.QUANTILES]
    m=fit_quantile(x,y,days,np.zeros((len(y),2)),pen,risk.QUANTILES)
    return dict(m,base=base,events=len(y),dates=len(np.unique(days)))


def severity_predict(model,x):
    q=design(x,model)@np.asarray(model["coef"]).T
    return np.column_stack(risk._project(q[:,0],q[:,1]))


def periods(x,k):
    return np.column_stack((x,k[:,None]==np.arange(2,6)))


def survival(x,first,days,pen):
    event=first>0
    dates=len(np.unique(days[event]))
    log=dict(windows=len(first),events=int(event.sum()),event_dates=dates)
    if len(first)<100 or event.sum()<20 or dates<10:
        return dict(log,reason="insufficient_recurrences")
    stop=np.where(event,first,5)
    idx,k=np.nonzero(np.arange(5)<stop[:,None])
    y=(k+1)==first[idx]
    m=fit_logistic(periods(x[idx],k+1),y,days[idx],pen)
    w=risk._weights(days)
    baseline=[float(w@(event&(first<=h))) for h in (1,3,5)]
    return dict(log,model=m,baseline=baseline,at_risk=len(idx))


def hazard_predict(model,x):
    risk_by_day=np.column_stack([expit(logodds(model["model"],periods(x,np.full(len(x),k))))
                                 for k in range(1,6)])
    return (1.-np.cumprod(1.-risk_by_day,axis=1))[:,[0,2,4]]


def lines(q,anchor):
    """Ratios only. A crossed upper estimate cannot loosen the empirical high guard."""
    valid=(q[:,0]>-1.)&(q[:,0]<0.)
    back=(anchor[:,0]>-1.)&(anchor[:,0]<0.)
    s=np.where(valid,q[:,0],np.where(back,anchor[:,0],np.nan))
    a90,a95=np.maximum(0.,anchor[:,1]),np.maximum(0.,anchor[:,2])
    u=np.clip(np.maximum(q[:,2],0.),a90,a95)
    h=np.minimum(np.minimum(a90,np.maximum(q[:,1],0.)),u)
    return np.column_stack((s,u,h)),~valid
