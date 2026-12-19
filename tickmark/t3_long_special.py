"""Run the original T3 specialist heads on the enlarged development grid and new OOF lineages."""
import numpy as np

from . import (storage,t3_long_inputs as li,t3_long_context as context,t3_long_read as read,
               t3_long_anchors as anchors,t3_long_targets as target,t3_deep as deep,
               t3_sector_plan as plan,t3_long_bank as bank,t3_next_tech as tech)


class Forecast:
    """A sparse set of application-specific forecasts with the common per-row reason convention."""
    def __init__(self,g,test,units):
        self.position={k:j for j,k in enumerate(g.ids[test])}
        self.pred={k:np.full(len(test),np.nan) for k in units}
        self.reason={k:np.where(g.ok['enhanced'][test],2,1).astype(np.uint8) for k in units}
        self.units=units

    def add(self,key,sample,value,reason=3):
        i=self.position[sample]
        if value is None:
            self.reason[key][i]=reason
        elif np.isfinite(value):
            self.pred[key][i]=value
            self.reason[key][i]=0
        else:
            raise ValueError('Nonfinite forecast '+key)

    def heads(self,name,sample,point):
        if name+'_relative' in self.units:
            self.add(name+'_relative',sample,point.get('relative'))
        if name+'_up' not in self.units:
            return
        u,v=point.get('up'),point.get('down')
        self.add(name+'_up',sample,u)
        self.add(name+'_down',sample,v)
        self.add(name+'_own',sample,u-v if u is not None and v is not None else None)
        if name+'_pup' in self.units:
            self.probability(name,sample,point.get('probability'))

    def probability(self,key,sample,p):
        if p is not None and (len(p)!=3 or min(p)<-1e-10 or abs(sum(p)-1)>1e-8):
            raise ValueError('Invalid ternary probabilities')
        for j,name in enumerate(('down','flat','up')):
            self.add(key+'_p'+name,sample,p[j] if p is not None else None)

    def result(self,fits,stats,models,selected=None):
        return dict(pred=self.pred,status=self.reason,units=self.units,model=models,stats=stats,
                    fits=int(fits),selected=selected or {})


class Unit:
    """Specialist groups reuse the normal deep-study checkpoint, probe and study registry."""
    HEAVY=True
    def __init__(self,layout,b,ek,name,groups,rules,code,*,inputs=None,context_required=True):
        self.layout,self.b,self.ek=layout,b,ek
        self.NAME=name
        self.groups=tuple(groups)
        self.context=None
        if context_required:
            spec,_,meta=context.design(layout,b,ek)
            self.context,m=context.verified(layout,spec)
            key=storage.digest(m)
        else:
            _,meta=deep.panels(layout,b,ek)
            key=None
        self.d=anchors.Windows(meta)
        self.SPEC=dict(target='T3',design=li.NAME+'-'+name,cutoff_exclusive=li.END,groups=self.groups,
            rules=rules,context=key,dependencies=inputs or {},features=plan.ENHANCED,
            original_inputs='34 physical fields including dedicated known flags; algorithm transforms fit inside each fold',
            validation='historical qualified forecast only, actual clocks, mature before fit, no carry from a later trial',
            prior='newly fitted upstream OOF only. No legacy scoreboard or testing outcome imported')
        self.DEPENDENCIES=(__file__,context.__file__,read.__file__,anchors.__file__,*code)

    def include(self,name):
        return name in self.groups

    def ensure(self,g,callback=None):
        if not hasattr(g,'raw'):
            g.raw=context.rows(g,self.d,self.context)
            if callback:
                callback(g,self.d)
            g.history=list(g.raw.values())

    def subset(self,g,test):
        return [g.raw[i] for i in test if i in g.raw]


class Technology(Unit):
    def __init__(self,layout,b,ek):
        rules=dict(legacy=tech.PARAMS,specs=tech.SPECS,profile=tech.FRAME,
                systematic='T01 fixed, T02 and T13 stock-specific slopes, mixed intercept otherwise',
                reference='eight plus six paired price/strength/path variables and masks for 20. T09 and T13 reach 34.',
                interval='T10 and T11 reuse T01 own heads and are retained only for their distinct ranking score')
        super().__init__(layout,b,ek,'technology-13',('XLK',),rules,
                         [tech.__file__,tech.repair.__file__,tech.joint.__file__,context.risk.__file__,*target.DEPS])

    def fit(self,g,start,origin,test,terminal):
        self.ensure(g)
        predictions=self.subset(g,test)
        units={}
        for name in tech.SPECS:
            if name in ('T10','T11'):
                units[name+'_relative']='excess_return' if name=='T10' else 'rank_score'
            else:
                units.update(target.prefix_units([name],target.MOMENTS))
        output=Forecast(g,test,units)
        models,audit,points=tech.fit_predict({'XLK':g.history},predictions,origin,plan.MINIMUM['dates'],li.END)
        stats={'data':{k:v for k,v in audit.items() if k!='specs'},'details':audit['specs']}
        for own in (False,True):
            ids=bank.training(g,start,origin,g.ok['enhanced'],own=own)
            stamps=g.own_mature if own else g.mature
            name='own' if own else 'relative'
            stats[name]=dict(rows=len(ids),last=str(max(stamps[ids])) if len(ids) else '')
            expected=len(ids) if len(np.unique(g.day[ids]))>=plan.MINIMUM['dates'] else 0
            if audit[name+'_rows']!=expected:
                raise ValueError('Specialist cohort differs from registered grid')
        widths={}
        for name,model in models.items():
            if isinstance(model,tech.Mixed):
                widths[name]=len(model.center)
                if not 1<=len(model.center)<=34:
                    raise ValueError('Unregistered T3 technology width')
        for sample,views in points.items():
            for name,point in views.items():
                output.heads(name,sample,point)
        fits=sum(m is not None for m in models.values())
        return output.result(fits,stats,models,dict(widths=widths))


def run(layout,b,ek,*,verify=False):
    return deep.run(layout,b,ek,Technology(layout,b,ek),verify=verify)
