"""Time-indexed design matrices and same-day pair losses for the new T3 technology fit."""
from collections import Counter

import numpy as np

from . import t3_long_blend as blend,t3_packed_calibration as packed,t3_fold_projection as columns

risk=blend.risk


def named(w):
    return dict(zip(risk.MEMBERS,map(float,w),strict=True))


class History:
    """Projection shared by the repeated XLK time folds. Positions always refer to the original row."""
    def __init__(self,rows):
        by_head={k:[] for k in risk.HEADS}
        states={}
        for i,r in rows:
            state=risk._regime(r)
            day=r['decision_at'][:10]
            if states.setdefault(day,state)!=state:
                raise ValueError('Inconsistent intraday regime')
            for head in risk.HEADS:
                value=risk._frozen_vector(r,head)
                if value is not None:
                    by_head[head].append((i,state,value))
        self.matrices={}
        for k in risk.HEADS:
            records=by_head.pop(k)
            if records:
                ix,s,x=zip(*records,strict=True)
                self.matrices[k]=(np.array(ix),np.array(s,dtype=object),np.asarray(x))
            else:
                self.matrices[k]=(np.array([],dtype=int),np.array([],dtype=object),np.empty((0,len(risk.MEMBERS))))
        self.loss={}

    def relative(self,ix,x,y,day):
        # Exactly one state per date. Use original row ids as well as the date:
        # delayed outcomes can make the same date acquire different eligible pairs.
        cuts=np.r_[0,np.flatnonzero(day[1:]!=day[:-1])+1,len(day)]
        daily=[]
        for lo,hi in zip(cuts[:-1],cuts[1:],strict=True):
            if hi-lo<2:
                continue
            key=(int(day[lo]),ix[lo:hi].tobytes())
            if key not in self.loss:
                self.loss[key]=risk._pair_error(x[lo:hi],y[lo:hi])
            if self.loss[key] is not None:
                daily.append(self.loss[key])
        if not daily:
            return None,0
        avg=np.mean(daily,axis=0)
        n=len(risk.MEMBERS)
        if avg.mean()<=1e-15:
            return np.full(n,1./n),len(daily)
        inv=1./(avg+risk.PARAMS['reliability_stabilizer']*avg.mean())
        mix=risk.PARAMS['reliability_equal_mix']
        return (1.-mix)*(inv/inv.sum())+mix/n,len(daily)

    def fit(self,g,origin,minimum):
        weights,audit={},{}
        n=len(risk.MEMBERS)
        local_min=risk.PARAMS['regime_minimum_dates']
        for head,(ix,states,points) in self.matrices.items():
            relative=head=='relative'
            actual,release=(g.y,g.mature) if relative else (g.own,g.own_mature)
            use=(g.decision[ix]<origin)&(release[ix]<origin)&np.isfinite(actual[ix])
            rows=ix[use]
            days=g.day[rows]
            if np.any(days[1:]<days[:-1]) or np.any(g.end[rows]>release[rows]) or np.any(g.decision[rows]>=g.end[rows]):
                raise ValueError('Unordered or immature technology outcome')
            count=len(np.unique(days))
            anchor=np.eye(n)[0]
            pooled=np.full(n,1./n)
            local,records={},{}
            used=0
            if count>=minimum:
                state=states[use]
                x=points[use]
                y=actual[rows]
                if head=='probability':
                    y=np.eye(len(risk.CLASSES))[risk.classify(y)]
                elif not relative:
                    y=np.maximum(y if head=='up' else -y,0.)
                anchor=risk._sparse(x,y,risk._weights(days))
                def reliability(i,p,v,t):
                    return self.relative(i,p,v,t) if relative else risk._reliability(head,p,v,t)
                candidate,used=reliability(rows,x,y,days)
                if used>=minimum:
                    pooled=candidate
                for label in sorted(k for k in set(state) if k is not None):
                    chosen=state==label
                    m=len(np.unique(days[chosen]))
                    if m>=local_min:
                        current,m=reliability(rows[chosen],x[chosen],y[chosen],days[chosen])
                    info=records[label]=dict(dates=m,status='global_fallback')
                    if m>=local_min:
                        factor=m/(m+risk.PARAMS['regime_prior_dates'])
                        local[label]=factor*current+(1.-factor)*pooled
                        info.update(status='estimated',weights=named(local[label]))
            weights[head]=dict(F01=anchor,F03=pooled,F04=local,sparse_estimated=count>=minimum,
                               reliability_estimated=used>=minimum)
            audit[head]=dict(mature_oof_rows=len(rows),mature_oof_dates=count,reliability_dates=used,state=records,
                             sparse_weights=named(anchor),reliability_weights=named(pooled))
        return weights,audit


class Fusion(packed.Inputs,blend.Fusion):
    def attach(self,g):
        def fetch(tag,fields):
            key,roots,proof=self.inputs[tag]
            return columns.stage(self.d,g,key,roots,fields,expected=proof).values
        g.banks=blend.layers(fetch)
        g.states=blend.regimes(self.layout,self.d.days)
        g.usable=g.fit&g.trade&g.ok['enhanced']
        g.tape=History((i,self.row(g,i)) for i in np.flatnonzero(g.usable))

    def row(self,g,i):
        r=blend.context.raw(g,self.d,i)
        r['frozen']=blend.frozen(g.banks,1,i)
        day=r['decision_at'][:10]
        if day in g.states:
            label,prior=g.states[day]
            r.update(t2_regime=label,t2_regime_available_at=self.d.meta['calendar'][prior])
        return r

    def fit(self,g,start,origin,test,terminal):
        if not hasattr(g,'tape'):
            self.attach(g)
        models,audit=g.tape.fit(g,origin,blend.plan.MINIMUM['dates'])
        points={}
        risk._fuse(models,(self.row(g,i) for i in test if g.usable[i]),points)
        units=blend.heads.prefix_units(('F01','F03','F04'),blend.heads.MOMENTS)
        units['F02_relative']='rank_score'
        out=blend.special.Forecast(g,test,units)
        counters=Counter()
        for sample,methods in points.items():
            for name,p in methods.items():
                out.heads(name,sample,p)
                for head,state in p.get('head_states',{}).items():
                    counters[name+'_'+head+'_'+state]+=1
        count=sum(int(m['sparse_estimated'])+int(m['reliability_estimated'])+len(m['F04']) for m in models.values())
        return out.result(count,dict(**blend.last(g,start,origin),audit=audit,method_states=counters),models)
