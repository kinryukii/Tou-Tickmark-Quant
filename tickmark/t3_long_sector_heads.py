"""Specialist sector replays. Forecasts reference new pre-cutoff folds, never frozen scores from another cohort."""
import numpy as np

from . import (methods,storage,t3_next_sector as ns,t3_sector_plan as plan,t3_long_bank as bank,
               t3_long_inputs as li,t3_long_special as special,t3_long_read as read,t3_long_rank as rank,
               t3_long_distribution as dist,t3_deep as deep,t3_long_targets as target)
from .layout import safe_child

A=ns.action
MIN=plan.MINIMUM['dates']
CODE=(__file__,ns.__file__,A.__file__,ns.medical.__file__,ns.tail.__file__,ns.industry.__file__,*target.DEPS)
TAIL=('tail_probability','tail_severity','tail_expected','tail_alert_threshold','tail_historical_q90')
RULES=dict(protocol=ns.PARAMS,old=A.PARAMS,
       cohort='verified active stocks, top 200 for training and 150 for scoring; no forward availability filter',
       maturity='past OOF nominations and labels strictly before each origin',
       medical='original prior offsets, full curve, and mature inner 80 percent distance matching',
       consumer='round one uses the base eight, round two the 34 source fields and original deterministic signal/mask transform',
       original='Tree34 on the complete enhanced panel, extra and leaf20 from the repeated ranking study, fixed three-way average for availability only',
       action='only the original candidate carries the forecast. The alternative index references the same group and time.',
       reference='C selects the first two new Tree34 candidates with mature OOF tail estimates when available, never selects by realized returns')


def complete_history(g):
    # A missing vector may still contribute a real historical loss to the tail threshold or medical prior.
    out=[]
    for i in np.flatnonzero(g.fit):
        if i in g.raw:
            out.append(g.raw[i])
        elif np.isfinite(g.own[i]):
            out.append(dict(asset=g.asset[i],sample_id=g.ids[i],decision_at=g.decision[i],end_at=g.end[i],
                 rank=int(g.rank[i]),industry=g.parent,own_return=float(g.own[i]),own_label_available_at=g.own_mature[i],
                 _own_maturity=methods._utc(g.own_mature[i])))
    return out


def evidence(g,start,origin,*,own=True,all_rows=False):
    eligible=np.ones(len(g.ids),bool) if all_rows else g.ok['enhanced']
    ids=bank.training(g,start,origin,eligible,own=own)
    maturity=g.own_mature if own else g.mature
    return dict(last=str(max(maturity[ids])) if len(ids) else '',dates=len(np.unique(g.day[ids])),rows=len(ids))


def reference(layout,b,ek,module,name):
    key,_,roots,_=deep.design(layout,b,ek,module)
    r=read.checked_group(roots,key,name)
    return key,roots,storage.digest(r)


class Basic(special.Unit):
    def __init__(self,layout,b,ek,industry):
        code={'XLC':'communication-S01','XLF':'financial-S02','XLV':'health-H01-H02','XLY':'consumer-two-part'}
        super().__init__(layout,b,ek,code[industry],(industry,),RULES,CODE,context_required=industry in ns.OTHER)

    def fit(self,g,start,origin,test,terminal):
        self.ensure(g)
        if not hasattr(g,'all_rows'):
            g.all_rows=complete_history(g)
        rows=self.subset(g,test)
        now=methods._utc(origin)
        prior=evidence(g,start,origin,own=g.name not in ns.OTHER,all_rows=g.name in ('XLY','XLV'))
        if g.name in ns.OTHER:
            head=ns.OTHER[g.name]+'_relative'
            out=special.Forecast(g,test,{head:'excess_return'})
            model,audit=ns._fit_other(g.history,now,MIN)
            if model is not None and rows:
                matrix=np.asarray([ns._other_vector(r) for r in rows])
                raw=model[1].predict(model[0].transform(matrix))
                for r,v in zip(rows,raw,strict=True):
                    out.add(head,r['sample_id'],v)
            return out.result(model is not None,dict(support=prior,details=audit),model)
        if g.name=='XLV':
            prefixes=(*ns.HEALTH,'medical_prior')
            units=target.prefix_units(prefixes,{k:v for k,v in target.MOMENTS.items() if k.startswith('p')})
            out=special.Forecast(g,test,units)
            bundle,audit=ns._fit_medical(g.all_rows,now,MIN)
            points=ns._health_forecasts(bundle,rows)
            for sample,p in points.items():
                out.probability('medical_prior',sample,p['H01']['historical_probability'])
                for name in ns.HEALTH:
                    out.probability(name,sample,p[name]['probability'])
            return out.result(len(bundle[1]) if bundle else 0,dict(support=prior,details=audit),bundle)
        units={f'R{r}_'+k:('tail_event_probability' if k=='tail_probability' else 'loss_magnitude')
               for r in A.ROUNDS for k in TAIL}
        out=special.Forecast(g,test,units)
        stats={'support':prior}
        models={}
        count=0
        for r in A.ROUNDS:
            key=f'R{r}'
            bundle,audit=A.fit({'XLY':g.all_rows},{},origin,MIN,li.END,r)
            stats[key]=audit['XLY']
            trained=bundle['XLY']
            if trained is not None:
                count+=sum(trained[h] is not None for h in ('probability','severity'))
                models[key]=trained
                stats[key]['transformed_width']=int(trained['scaler'].n_features_in_)
                for sample,p in A.predict(bundle,rows,r).items():
                    for k in TAIL:
                        out.add(key+'_'+k,sample,p[k])
        return out.result(count,stats,models)


def number(v):
    return float(v) if np.isfinite(v) else None


class Actions(special.Unit):
    def __init__(self,layout,b,ek,industry):
        if industry not in ('XLI','XLY'):
            raise ValueError('Unknown action sector')
        key,_,roots,_=deep.design(layout,b,ek)
        baseline=read.controls.verified_manifest(roots,key)
        self.refs={'controls':(key,roots,storage.digest(baseline))}
        if industry=='XLI':
            self.refs['nominees']=reference(layout,b,ek,rank,industry)
        else:
            self.refs['previous']=reference(layout,b,ek,Basic(layout,b,ek,'XLY'),industry)
            self.refs['tails']=reference(layout,b,ek,dist,industry)
        stage='industrial-I01-I03' if industry=='XLI' else 'consumer-C01-C04'
        deps={k:[a,v] for k,(a,_,v) in self.refs.items()}
        super().__init__(layout,b,ek,stage,(industry,),RULES,CODE,inputs=deps,context_required=False)

    def attach(self,g,d):
        key,roots,digest=self.refs['controls']
        base=read.reference(key,roots)
        if storage.digest(base.manifest)!=digest:
            raise ValueError('Changed industrial baseline')
        aligned=read.aligned(d,g,base)
        def upstream(name,fields):
            k,r,h=self.refs[name]
            return read.stage(d,g,k,r,fields,expected=h).values
        if g.name=='XLI':
            ranks=upstream('nominees',['extra','mlp','leaf20'])
            indices=[plan.ENHANCED.index(k) for k in A.PEER_CONTEXT_FEATURES]
            for i,r in g.raw.items():
                r['peer_context_features']=tuple(r['enhanced_features'][j] for j in indices)
                r['rank_predictions'].update({ns.industry.ORIGINAL:number(aligned['Tree34'][i]),
                        ns.industry.EXTRA:number(ranks['extra'][i]),ns.industry.LEAF20:number(ranks['leaf20'][i]),
                        'frozen_three':number((ranks['mlp'][i]+aligned['Tree34'][i]+aligned['EN34'][i])/3)})
        else:
            prior=upstream('previous',['R2_'+k for k in TAIL])
            tail=upstream('tails',['loss_q90','loss_mean'])
            for i,r in g.raw.items():
                r['rank_predictions'][ns.tail.TREE]=number(aligned['Tree34'][i])
                info={k:number(prior['R2_'+k][i]) for k in TAIL}
                r['new_scores']={2:info}
                r['old_tail']=dict(q90=number(tail['loss_q90'][i]),ridge=number(tail['loss_mean'][i]),
                                  historical_q90=info['tail_historical_q90'])
        g.all_rows=complete_history(g)
        g.by_id={r['sample_id']:i for i,r in g.raw.items()}

    def fit(self,g,start,origin,test,terminal):
        self.ensure(g,self.attach)
        now=methods._utc(origin)
        old=[r for r in g.history if r['trade_eligible'] and r['decision_at']<origin]
        validation=self.subset(g,test)
        names=(*ns.INDUSTRIAL,*ns.DROPS) if g.name=='XLI' else ns.CONSUMER
        fields={'switch':'binary_switch','candidate':'alternative_group_row','delta_bp':'own_gap_bp'}
        if g.name=='XLY':
            fields['alert']='tail_alarm'
        units={name+'_'+k:v for name in names for k,v in fields.items()}
        if g.name=='XLI':
            units.update({f'R{i}_industrial_delta_bp':'own_gap_bp' for i in A.ROUNDS})
        out=special.Forecast(g,test,units)
        stats={'support':evidence(g,start,origin,all_rows=g.name=='XLY')}
        models={}
        count=0
        if g.name=='XLI':
            for r in A.ROUNDS:
                k=f'R{r}'
                bundle,audit=A.fit({},{g.name:old},origin,MIN,li.END,r)
                stats[k]=audit['XLI']
                if bundle['XLI'] is not None:
                    models[k]=bundle['XLI']
                    count+=1
                    for sample,p in A.predict(bundle,validation,r).items():
                        out.add(k+'_industrial_delta_bp',sample,p['industrial_delta_bp'])
            industrial,knots,stats['pairs']=ns._fit_pairs(old,'XLI',now,MIN)
            models.update(pairs=industrial,knots=knots)
            count+=len(industrial)
            result=ns._forecast_actions(industrial,{},knots,None,validation)
        else:
            pair,_,stats['pairs']=ns._fit_pairs(old,'XLY',now,MIN)
            alert,stats['alert']=ns._fit_alert(g.all_rows,now,MIN)
            models.update(pairs=pair,alert=alert)
            count+=len(pair)+int(alert is not None and alert.tree is not None)+int(alert is not None and alert.severity is not None)
            result=ns._forecast_actions({},pair,None,alert,validation)
        for sample,points in result.items():
            first=g.by_id[sample]
            for method,item in points.items():
                if not item['available']:
                    continue
                other=g.by_id[item['alternative']]
                if g.day[first]!=g.day[other] or not (g.trade[first] and g.trade[other]):
                    raise ValueError('Ineligible action alternative')
                for k in fields:
                    val=other if k=='candidate' else item.get(k)
                    if val is not None:
                        out.add(method+'_'+k,sample,float(val))
        return out.result(count,stats,models)


def run(layout,b,ek,industries,*,verify=False,actions=False):
    for s in industries:
        mod=Actions(layout,b,ek,s) if actions else Basic(layout,b,ek,s)
        deep.run(layout,b,ek,mod,verify=verify)
