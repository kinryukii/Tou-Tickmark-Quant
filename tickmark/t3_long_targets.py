"""Shared two-target masks, dates and inputs. Never use a missing relative target as a zero own label."""
from types import SimpleNamespace
import numpy as np

from . import (t3_long_bank as bank,t3_long_inputs as li,t3_direction_models as direction,
               t3_sector_estimators as models,t3_sector_plan as plan)

CHOICE=dict(primary='34 enhanced; use all 34 for joint models, paired controls independently reported',
            leaf='14 stock + lagged anchor + leave-one-out peer variables; supplemental rows out of fit',
            own='independent own return mask; class, positive and negative realized magnitude',
            relative='independent relative label mask; union for shared scaling only',
            classes=direction.PARAMS['flat_abs_return'],weights='equal dates, equal stock within date',
            source=plan.ENHANCED,leaf_names=bank.PEER)
DEPS=(__file__,direction.__file__,models.__file__,plan.__file__)
MOMENTS=dict(own='own_return',up='positive_magnitude',down='negative_magnitude',
             relative='excess_return',pdown='probability_down',pflat='probability_flat',pup='probability_up')
RAW=dict(MOMENTS,pdown='raw_down_score',pflat='raw_flat_score',pup='raw_up_score')


def include(name):
    return name!=plan.SHORT


def targets(g,ids,own,rel):
    y=np.full((len(ids),6),np.nan)
    mask=own[ids]
    v=g.own[ids[mask]]
    y[mask,:3]=np.eye(3)[direction.classify(v)]
    y[mask,3]=np.maximum(v,0)
    y[mask,4]=np.maximum(-v,0)
    mask=rel[ids]
    y[mask,5]=g.y[ids[mask]]
    return y


def prepare(g,start,origin,test,view=None):
    view=view or ('peer' if g.kind=='leaf' else 'enhanced')
    eligible=bank.eligibility(g,view)
    own,rel=np.zeros(len(g.ids),bool),np.zeros(len(g.ids),bool)
    stats={}
    for flag,mask in ((True,own),(False,rel)):
        ids=bank.training(g,start,origin,eligible,own=flag)
        counts,ok=models.support(g.day[ids])
        if len(ids):
            release=g.own_mature if flag else g.mature
            counts['last']=str(max(release[ids]))
        counts['ready']=ok
        if ok:
            mask[ids]=True
        stats['own' if flag else 'relative']=counts
    ids=np.flatnonzero(own|rel)
    y=targets(g,ids,own,rel)
    regular=eligible[test]
    chosen=test[regular]
    return SimpleNamespace(x=g.x[view][ids],y=y,asset=g.asset[ids].astype(str),day=g.day[ids],
                names=g.names[view],ids=ids,stats=stats,own=own[ids],rel=rel[ids],
                valid=regular,test=chosen,z=g.x[view][chosen],names_test=g.asset[chosen].astype(str))


class Block:
    def __init__(self,parts,units):
        self.d=parts
        self.pred={k:np.full(len(parts.valid),np.nan) for k in units}
        self.status={k:np.where(parts.valid,2,1).astype(np.uint8) for k in units}
        self.units=units
        self.model={}
        self.selected={}
        self.fits=0

    def put(self,key,value):
        if len(value)!=self.d.valid.sum() or np.isinf(value).any():
            raise ValueError('Invalid output '+key)
        self.pred[key][self.d.valid]=value
        self.status[key][self.d.valid]=np.where(np.isfinite(value),0,3)

    def moments(self,prefix,values):
        for head in ('up','down','relative'):
            self.put(prefix+'_'+head,values[head])
        self.put(prefix+'_own',values['up']-values['down'])
        for i,label in enumerate(direction.CLASSES):
            self.put(prefix+'_p'+label,values['probability'][:,i])

    def result(self):
        return dict(pred=self.pred,status=self.status,units=self.units,model=self.model,stats=self.d.stats,
                    fits=self.fits,selected=self.selected)


def prefix_units(arms,units):
    return {k+'_'+name:unit for k in arms for name,unit in units.items()}
