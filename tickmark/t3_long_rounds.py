"""Legacy pre-next32 medical shrinkage and technology ETF-context rounds, within the 34-field budget."""
import numpy as np
import pyarrow.parquet as pq

from . import (t3_health_refit as medical,t3_tech_refit as tech,t3_long_special as special,
        t3_long_context as context,t3_long_sector_heads as heads,t3_long_structure as structure,
        t3_long_targets as target,t3_long_read as read,t3_long_bank as bank,t3_long_inputs as li,
        t3_sector_estimators as models,t3_sector_plan as plan,t3_long_scales as scales,t3_deep as deep)

HEALTH=('Medical1','Medical2')
CODE=(__file__,medical.__file__,tech.__file__,heads.__file__,scales.__file__,*target.DEPS)
PROB={k:v for k,v in target.MOMENTS.items() if k.startswith('p')}


class Health(special.Unit):
    def __init__(self,layout,b,ek):
        self.parents=heads.reference(layout,b,ek,structure,'XLV')
        rules=dict(original=medical.PARAMS,inputs='retrained prior and logistic probabilities, matured OOF only',
                   rounds='original GAM shrinkage and signal-path shrinkage, historical-frequency fallback')
        super().__init__(layout,b,ek,'rounds-health',('XLV',),rules,CODE,
                inputs=[self.parents[0],self.parents[2]],context_required=False)

    def attach(self,g,d):
        k,r,manifest=self.parents
        names=['prior','logistic']
        values=read.stage(d,g,k,r,[a+'_'+b for a in names for b in PROB],expected=manifest).values
        for i,row in g.raw.items():
            for name,field in zip(names,['old_historical','old_logistic'],strict=True):
                p=np.array([values[name+'_'+u][i] for u in PROB])
                if np.isfinite(p).all():
                    row[field]=list(p)
        g.all_rows=heads.complete_history(g)
        g.prior=[row for row in g.raw.values() if row['trade_eligible']]

    def fit(self,g,start,origin,test,terminal):
        self.ensure(g,self.attach)
        units=target.prefix_units(HEALTH,PROB)
        units.update({k+'_weight':'logistic_fraction' for k in HEALTH})
        results=special.Forecast(g,test,units)
        stats=dict(support=heads.evidence(g,start,origin,all_rows=True))
        fitted={}
        for i,name in enumerate(HEALTH,1):
            model,audit=medical.fit({'XLV':g.all_rows},{'XLV':g.prior},origin,heads.MIN,li.END,i)
            stats[name]=audit
            fitted[name]=model
            for sample,p in medical.predict(model,self.subset(g,test),i).items():
                results.probability(name,sample,p[medical.ESTIMATE])
                results.add(name+'_weight',sample,p['health_weight'])
        return results.result(sum(m.transform is not None for m in fitted.values()),stats,fitted)


# Same effective rows for all three correlation methods. The first entry is their unaugmented control.
CORR=('relative_only',*tech.CORRELATION)
NAMES=dict(base=plan.BASE,soxx=tech.R1_NAMES,compact=scales.COMPACT,
           **{k:scales.CORRELATED[:28] if k=='relative_only' else scales.CORRELATED for k in CORR})
REGRESSORS=dict(elastic_net='en',shallow_gbr='tree')


def vectors(raw,row):
    data=dict(zip(plan.ENHANCED,raw['enhanced_features'],strict=True))
    values={'base':raw['base_features'],'soxx':(*raw['base_features'],*row['soxx']),
           'compact':(*(data[k] for k in scales.COMPACT[:22]),*row['extra'])}
    if row['corr'] is not None:
        z=values['relative_only']=(*(data[k] for k in scales.CORRELATED[:16]),*row['extra'])
        strength=raw['rank_predictions']['relative_20']
        for k,x in zip(tech.CORRELATION,row['corr'],strict=True):
            aux=(x,x*strength if strength is not None else None,x*row['norm'] if row['norm'] is not None else None)
            values[k]=(*z,*plan.paths._additions(aux))
    if any(len(v)!=len(NAMES[k]) or len(v)>34 or not np.isfinite(v).all() for k,v in values.items()):
        raise ValueError('Incompatible technology profile')
    return values


class Technology(special.Unit):
    def __init__(self,layout,b,ek):
        spec,_,_=scales.design(layout,b,ek)
        self.path,m=scales.verified(layout,spec)
        rules=dict(original=tech.PLAN,names=NAMES,compact=scales.RULE,estimators=plan.PARAMS,
                   regression='same-date weighted elastic net and shallow regression trees on previously observed outcomes',
                   control='rolling, Ledoit-Wolf and DCC compared on common availability, including same-input no-correlation alternative')
        super().__init__(layout,b,ek,'rounds-tech',('XLK',),rules,CODE,inputs=[m['id'],m['sha256']],context_required=False)

    def attach(self,g):
        table=pq.read_table(self.path,columns=['sample_id','decision_at','soxx','extra','corr','norm'],use_threads=False)
        data={p['sample_id']:p for p in table.to_pylist() if p['soxx'] is not None}
        g.raw={}
        for j in np.flatnonzero(g.fit & g.ok['enhanced']):
            r=context.raw(g,self.d,j)
            p=data.pop(g.ids[j])
            if p['decision_at']!=g.decision[j]:
                raise ValueError('Unaligned stock context')
            r['vectors']=vectors(r,p)
            g.raw[int(j)]=r
        if data:
            raise ValueError('Unpaired historical technology day')
        g.history=list(g.raw.values())

    def fit(self,g,start,origin,test,terminal):
        if not hasattr(g,'history'):
            self.attach(g)
        units={'Tech_'+k+'_pairwise':'rank_score' for k in NAMES}
        units.update({'Tech_'+k+'_'+a:'excess_return' for k in ('soxx','compact') for a in REGRESSORS})
        out=special.Forecast(g,test,units)
        fitted={}
        stats={'support':heads.evidence(g,start,origin,own=False)}
        valid=self.subset(g,test)
        for k,names in NAMES.items():
            key='Tech_'+k+'_pairwise'
            def get(row):
                return row['vectors'].get(k)
            admitted=[r for r in g.history if r['decision_at']<origin and get(r) is not None and
                             r['label_available_at'] and r['label_available_at']<origin]
            if k in ('soxx','compact') and not any(any(r['vectors']['soxx'][12:14]) for r in admitted):
                continue
            model,audit=tech._pairwise(admitted,origin,heads.MIN,names,get)
            stats[key]=audit
            available=[r for r in valid if get(r) is not None]
            z=np.asarray([get(r) for r in available],float).reshape(-1,len(names))
            def emit(key,v):
                for row,val in zip(available,v,strict=True):
                    out.add(key,row['sample_id'],val)
            if model is not None:
                fitted[key]=model
                if len(z):
                    emit(key,model.predict(z))
            if k not in ('soxx','compact'):
                continue
            ids=np.array([r['_index'] for r in admitted],dtype=int)
            counts,ready=models.support(g.day[ids])
            stats[k]=counts
            if ready:
                x=np.asarray([get(r) for r in admitted],float)
                for label,kind in REGRESSORS.items():
                    name='Tech_'+k+'_'+label
                    m=models.fit(kind,names,x,g.y[ids],bank.date_weights(g.day[ids]))
                    fitted[name]=m
                    if len(z):
                        emit(name,models.predict(m,z))
        return out.result(len(fitted),stats,fitted)


def run(layout,b,ek,*,verify=False):
    for cls in (Health,Technology):
        deep.run(layout,b,ek,cls(layout,b,ek),verify=verify)
