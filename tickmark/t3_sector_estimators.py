"""Industry-local training with common-support controls and explicit maturity checks."""
import warnings

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

from . import t3_sector_plan as plan


def weights(day, sector):
    """Days carry equal weight, then sectors, then stocks. Mean weight is one."""
    key = np.asarray(day, np.int64)*32+np.asarray(sector, np.int64)
    cells, inverse, sizes = np.unique(key,return_inverse=True,return_counts=True)
    dates, dates_inverse, sectors_on_date = np.unique(cells//32, return_inverse=True, return_counts=True)
    return len(key)/len(dates)/sizes[inverse]/sectors_on_date[dates_inverse[inverse]]


def quantile(x,w,p):
    order=np.argsort(x,kind="stable")
    k=np.searchsorted(np.cumsum(w[order]),p*w.sum())
    return float(x[order[min(len(order)-1,k)]])


def support(days):
    _,n=np.unique(days,return_counts=True)
    counts=dict(dates=len(n), rows=len(days), multi=int((n>=2).sum()))
    return counts,all(counts[k]>=v for k,v in plan.MINIMUM.items())


def transform(model,x):
    if "scale" not in model:
        return x
    scaled=model["scale"].transform(x)
    scaled[:,model["flags"]]=x[:,model["flags"]]
    if "knots" in model:
        # Knots fitted in standardized space. Preserve the feature's original linear term.
        basis=np.maximum(scaled[:,model["hinges"]]-model["knots"],0.)
        return np.column_stack([scaled,model["hinge_scale"].transform(basis)])
    return scaled


def fit(name,columns,x,y,w):
    if not (len(columns)==x.shape[1] and len(y)==len(x)==len(w) and np.isfinite(x).all()
            and np.isfinite(y).all() and np.isfinite(w).all() and (w>0).all()):
        raise ValueError("Incomplete or invalid fit support")
    fit_object={"algorithm":name,"columns":columns}
    params=plan.PARAMS[name]
    if name in ("en","ridge","hinge"):
        scaler=StandardScaler().fit(x,sample_weight=w)
        flags=[j for j,key in enumerate(columns) if key.endswith("_present")]
        fit_object.update(scale=scaler,flags=flags)
        if name=="hinge":
            indices=[j for j,key in enumerate(columns) if key in plan.HINGES]
            z=transform(fit_object,x)[:,indices]
            knots=np.array([quantile(a,w,.5) for a in z.T])
            basis=np.maximum(z-knots,0.)
            fit_object.update(hinges=indices,knots=knots,
                              hinge_scale=StandardScaler().fit(basis,sample_weight=w))
        cls=ElasticNet if name=="en" else Ridge
    else:
        cls=HistGradientBoostingRegressor if name=="hist" else GradientBoostingRegressor
    X=transform(fit_object,x)
    responses=(np.maximum(y,0.),np.maximum(-y,0.)) if name=="parts" else (y,)
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        fit_object["models"]=[cls(**params).fit(X,r,sample_weight=w) for r in responses]
    return fit_object


def predict(model,x):
    if not len(x):
        return np.empty(0)
    z=transform(model,x)
    answers=[reg.predict(z) for reg in model["models"]]
    pred=(np.maximum(answers[0],0.)-np.maximum(answers[1],0.)
          if model["algorithm"]=="parts" else answers[0])
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite sector prediction")
    return pred


class Panel:
    """Keep matrices only for rows with valid features. Never drop unlabelled OOF rows."""
    def __init__(self,table,meta):
        self.table=table
        self.days=sorted(meta["calendar"])
        self.clocks=[meta["calendar"][d] for d in self.days]
        if self.clocks!=sorted(self.clocks) or self.days[-1]>=plan.RULES["cutoff_exclusive"]:
            raise ValueError("Bad calendar boundary")
        self.code=dict(zip(plan.ACTIVE,range(len(plan.ACTIVE))))
        day_id={v:i for i,v in enumerate(self.clocks)}
        self.day=np.array([day_id[k] for k in table["decision_at"].to_pylist()])
        self.sector=np.array([self.code[k] for k in table["benchmark"].to_pylist()])
        self.trade=(np.asarray(table["rank"])<=plan.direction.TRADE_RANK)&np.asarray(table["trade_eligible"])
        self.y=table["y"].to_numpy()
        self.maturity=np.array([s or "z" for s in table["label_available_at"].to_pylist()])
        if np.any(np.isfinite(self.y)&(self.maturity>=plan.RULES["cutoff_exclusive"])):
            raise ValueError("Immature target")
        self.x={k:np.full((len(self.y),n),np.nan) for k,n in
                (("base",len(plan.BASE)),("enhanced",len(plan.ENHANCED)),("bridge",len(plan.ADAPTED)),
                 ("custom",max(len(plan.feature_names(s,"custom")) for s in plan.ACTIVE)))}
        valid=np.zeros(len(self.y),bool)
        i=0
        for batch in table.select(["benchmark","enhanced","adapted","extra"]).to_batches(4096):
            for row in batch.to_pylist():
                sector=row["benchmark"]
                if sector==plan.SHORT:
                    if row["extra"] is not None:
                        self.x["custom"][i,:len(plan.EXTRA[sector])]=row["extra"]
                        valid[i]=True
                elif row["enhanced"] is not None:
                    z=row["enhanced"]
                    self.x["base"][i]=z[:len(plan.BASE)]
                    self.x["enhanced"][i]=z
                    bank=dict(zip(plan.ENHANCED,z,strict=True))
                    if row["adapted"] is not None:
                        self.x["bridge"][i]=row["adapted"]
                        bank.update(zip(plan.ADAPTED,row["adapted"],strict=True))
                    elif row["extra"] is not None:
                        keys=[n for n in plan.EXTRA[sector] if n not in bank]
                        bank.update(zip(keys,row["extra"],strict=True))
                    cols=plan.feature_names(sector,"custom")
                    if all(k in bank for k in cols):
                        self.x["custom"][i,:len(cols)]=[bank[k] for k in cols]
                        valid[i]=True
                i+=1
        self.valid=valid
        self.joint=valid & np.isfinite(self.x["bridge"]).all(axis=1)
        self.primary=self.sector!=self.code[plan.SHORT]
        self.start=next(i for i,d in enumerate(self.days) if d>=plan.OUTER)
        self.starts=list(range(self.start,len(self.days),plan.BLOCK))

    def origin(self,start):
        return self.clocks[start] if start<len(self.days) else plan.RULES["cutoff_exclusive"]+"T00:00:00+00:00"

    def fit_mask(self,start):
        return self.valid & (self.day<start) & np.isfinite(self.y) & (self.maturity<self.origin(start))

    def train(self,start):
        mask=self.fit_mask(start)
        fits,groups,stats={}, {},{}
        for s,code in self.code.items():
            group=mask & (self.sector==code)
            for bridge in ((False,True) if s!=plan.SHORT else (False,)):
                ids=np.flatnonzero(group & self.joint if bridge else group)
                key=s+("/long" if bridge else "/main")
                evidence,ok=support(self.day[ids])
                stats[key]=evidence
                evidence["admitted"]=ok
                if not ok:
                    continue
                w=weights(self.day[ids],self.sector[ids])
                evidence.update(last_maturity=str(max(self.maturity[ids])),q10=quantile(self.y[ids],w,.10),
                                q90=quantile(self.y[ids],w,.90))
                for alias,(method,view) in plan.arms(s).items():
                    if bridge!=(alias in ("H8","H34","H32")):
                        continue
                    cols=plan.feature_names(s,view)
                    if view=="custom" and cols==plan.ENHANCED:
                        view="enhanced"
                    pooled=alias=="P"
                    ref=("pool" if pooled else key)+"/"+method+"/"+view
                    if ref not in fits:
                        idx=np.flatnonzero(mask & self.primary) if pooled else ids
                        sw=weights(self.day[idx],self.sector[idx]) if pooled else w
                        obj=fit(method,cols,self.x[view][idx,:len(cols)],self.y[idx],sw)
                        obj["support_rows"]=len(idx)
                        obj["latest_maturity"]=str(max(self.maturity[idx]))
                        if obj["latest_maturity"]>=self.origin(start):
                            raise ValueError("Training maturity leak")
                        fits[ref]=obj
                    groups[s,alias]=(ref,view,bridge)
        return dict(estimators=fits,bindings=groups,stats=stats,origin=self.origin(start))

    def predictions(self,start,fit_state):
        if fit_state["origin"]!=self.origin(start):
            raise ValueError("Different fold origin")
        validation=self.trade&(self.day>=start)&(self.day<start+plan.BLOCK)
        # The final refit has no forward predictions. Exercise it only for reload parity.
        ids=(np.flatnonzero(validation) if start<len(self.days) else
             np.concatenate([np.flatnonzero(self.valid & (self.sector==i))[-8:] for i in self.code.values()]))
        scores={name:np.full(len(ids),np.nan) for name in plan.arms(plan.PRIMARY[0])}
        for (s,arm),(key,view,long) in fit_state["bindings"].items():
            obj=fit_state["estimators"][key]
            pick=(self.sector[ids]==self.code[s]) & (self.joint[ids] if long else self.valid[ids])
            scores[arm][pick]=predict(obj,self.x[view][ids[pick],:len(obj["columns"])])
        return ids,scores
