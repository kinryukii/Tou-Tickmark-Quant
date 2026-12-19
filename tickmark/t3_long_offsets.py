"""Replay the original five median calibration steps on chronological, expanding-mean forecasts."""
from dataclasses import asdict
import gc

import numpy as np

from . import (methods,storage,t3_own_calibration as core,t3_deep as deep,t3_long_bank as bank,
               t3_long_blend as blend,t3_long_calibration as cal,t3_long_read as read,
               t3_sector_plan as plan,t3_long_structure as structure)
from .layout import safe_child

BASES=('Own8_expanding_mean','Own34_expanding_mean')
METHODS=('median','mean','optimized_median')
LOCK=methods._utc(core.REVIEW_START,cutoff=True).isoformat()


def replay(d,history,actual,direct,release,days,names):
    """Use all earlier OOF errors for offsets. Only earlier errors with a direct comparator select the recipe."""
    if (not np.isfinite(history).all() or np.any(np.isfinite(actual) & (release>=bank.CUTOFF))
            or np.any(days<d.starts[0]) or np.any(days>=len(d.days))):
        raise ValueError('Unbound own calibration history')
    n=len(history)
    current=np.asarray(d.days)[days]
    residue=actual-history
    common=np.isfinite(direct)
    losses=np.full((n,len(core.RECIPES)),np.nan)
    output={}
    initialized=np.zeros(n,bool)
    locked=None
    for start in d.windows():
        origin=d.origin(start)
        known=(days<start)&(release<origin)&np.isfinite(residue)
        choose=known&common&(current<core.REVIEW_START)&(release<LOCK)
        if locked is None:
            newly=choose&~initialized
            losses[newly]=np.abs(losses[newly]-residue[newly,None])
            initialized[newly]=True
            if not np.isfinite(losses[choose]).all():
                raise ValueError('Incomplete earlier error grid')
            recipe,rounds=core._select(losses,current,choose)
            if origin>=LOCK:
                locked=recipe
        else:
            recipe,rounds=locked,[]
        mean,centers=core._centers(residue[known],current[known],names[known])
        valid=(days>=start)&(days<start+plan.BLOCK)&common&(current<core.REVIEW_START)
        for name in np.unique(names[valid]):
            ix=np.flatnonzero(valid&(names==name))
            shifts=[centers[r][1].get(name,centers[r][0]) for r in core.RECIPES]
            losses[ix]=np.asarray(shifts)
        dates=len(np.unique(days[known]))
        baseline=centers[core.DEFAULT][0]
        default,offset=centers[recipe]
        report=dict(rows=int(known.sum()),days=dates,eligible_selection_rows=int(choose.sum()),
            last=str(max(release[known],default='')),review_frozen=bool(locked),
            recipe=asdict(recipe),rounds=rounds,mean=mean,median=baseline,default=default,groups=offset)
        output[start]=report
    return output


class Offset(blend.Wave):
    DEPENDENCIES=(__file__,core.__file__,cal.__file__,*blend.DEPS)
    def __init__(self,layout,b,ek,scope):
        super().__init__(layout,b,ek,scope,'own-offset',dict(direct=structure))
        self.source=(layout,b,ek)
        key,_,roots=cal.design(layout,b,ek,scope)
        receipt=storage.read(safe_child(roots['training'],'summary','fit.json'))
        if receipt['fit']!=key:
            raise ValueError('Invalid anchor calibration receipt')
        self.links['two']=key,roots,receipt
        self.SPEC.update(rules=core.PROTOCOL,bases=BASES,locked=LOCK,
                  pooling='pooled primary sectors with industry shrinkage or disjoint estimation per leaf, no duplicated memberships',
                  maturity='own forecast error only after actual own maturity, using previously issued forecasts',
                  direct='own_ridge fit on joint input universe with independent own-mask',
                  fallback='original default when fewer than 20 eligible selection dates at lock',
                  source=[key,storage.digest(receipt)])
        self.model=None
        self.forecasts={}

    def attach(self,g):
        pooled=self.scope=='sector'
        if pooled and self.model is not None:
            return
        names=sorted(plan.PRIMARY) if pooled else [g.name]
        if pooled:
            ready=deep.panels(*self.source)
        data=[]
        for name in names:
            if name==g.name:
                h=g
            else:
                cohort=deep.Extended(*self.source[:2],ready,name)
                h=cohort.group(name)
            direct=self.layer(h,'direct',['own_ridge'])['own_ridge']
            f=self.layer(h,'two',list(BASES))
            self.forecasts[name]=f
            ix=np.flatnonzero(h.trade&h.fit)
            data.append((*[f[c][ix] for c in BASES],h.own[ix],direct[ix],
                         h.own_mature[ix],h.day[ix],np.full(len(ix),name,object)))
            if h is not g:
                del h,cohort
                gc.collect()
        cols=[np.concatenate(v) for v in zip(*data,strict=True)]
        self.model={}
        for j,base in enumerate(BASES):
            mask=np.isfinite(cols[j])
            self.model[base]=replay(self.d,cols[j][mask],*[v[mask] for v in cols[2:]])

    def fit(self,g,start,origin,test,terminal):
        if not hasattr(g,'offsets_attached'):
            self.attach(g)
            g.offsets_attached=True
        if self.d.origin(start)!=origin:
            raise ValueError('Offset origin mismatch')
        units,model,stats,preds,status={},{},{},{},{}
        fits=0
        for base in BASES:
            r=self.model[base][start]
            ready=r['days']>=core.MIN_HISTORY
            adjustment=r['groups'].get(g.name,r['default'])
            step=(r['median'],r['mean'],adjustment)
            model[base]=dict(r,applied=step)
            stats[base]={k:r[k] for k in ('rows','days','last','eligible_selection_rows','review_frozen')}
            for suffix,shift in zip(METHODS,step,strict=True):
                key=base+'_'+suffix
                values=self.forecasts[g.name][base][test]+shift
                units[key]='own_return'
                preds[key]=values
                status[key]=np.where(np.isfinite(values),0,5).astype(np.uint8)
            # All pooled coefficients live with XLK. Each cohort also has its applied values in its receipt.
            if self.scope=='themes' or g.name=='XLK':
                fits+=len(step)*int(ready)
        return dict(fits=fits,model=model,pred=preds,status=status,stats=stats,units=units,
                    selected={k:[v['recipe'],v['applied']] for k,v in model.items()})


def run(layout,b,ek,scope,*,verify=False):
    return Offset(layout,b,ek,scope).run(layout,b,ek,verify)
