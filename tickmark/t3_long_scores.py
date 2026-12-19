"""Unit-aware diagnostics. Pure arrays of earlier-fold predictions, no fitting or promotion."""
import numpy as np

from . import (t3_direction_models as direction,t3_next_risk_fusion as risk,t3_emos_model as emos,
               t3_long_metrics as mt,t3_long_bank as bank)

BOUND=risk.PARAMS['tail_boundary_inclusive']
DIRECTIONS=('pdown','pflat','pup')
RULES=dict(target='T3',score='forecast-specific coverage plus fixed pair intersection, original position accounting',
    direction=direction.CLASSES,flat=direction.PARAMS['flat_abs_return'],tail=BOUND,
    probability='date-equal Brier sum over classes, log loss clipped at 1e-15 only for scoring, confidence and class calibration in ten bins',
    binary='Brier event component, forecast fraction and observed fraction, calibration gap. No Brier on raw scores.',
    quantile='pinball loss in basis points, empirical lower tail fraction, crossings and central 80 percent coverage',
    uncertainty='incremental primary estimates live in the paired-control and intraday studies. Secondary arms descriptive only.',
    candidate='use nominated alternative only, same-day gate, switch rule fixed at prediction. No counterfactual substitution',
    scope='exposed historical development only. All statements conditional on coverage.')


def agg(d,g,ix,v):
    return mt.average(mt.dates(g.day[ix],np.asarray(v,float),len(d.days)))


def calibration(probability,outcomes,w):
    """Each observation carries its inverse cross-sectional size. Do not overweight busy dates."""
    if not len(w):
        return {}
    if (np.any(probability< -1e-10) or np.any(probability>1+1e-10)
            or not np.isclose(w.sum(),1.) or not np.isfinite(probability).all()):
        raise ValueError('Invalid calibrated inputs')
    p=np.clip(probability,0.,1.)
    k=np.minimum((p*10).astype(int),9)
    size=np.bincount(k,weights=w,minlength=10)
    x=np.bincount(k,weights=w*p,minlength=10)
    y=np.bincount(k,weights=w*outcomes,minlength=10)
    return dict(expected=float(x.sum()),observed=float(y.sum()),ece=float(np.abs(x-y).sum()),
                bins=[[int(i),float(size[i]),float(x[i]/size[i]),float(y[i]/size[i])] for i in np.flatnonzero(size)])


def weights(days):
    _,k,n=np.unique(days,return_inverse=True,return_counts=True)
    return 1./(len(n)*n[k])


def probs(d,g,p,mask,reference=None):
    use=mask&np.isfinite(p).all(axis=1)
    if np.any(np.any(np.isfinite(p[mask]),axis=1)!=np.isfinite(p[mask]).all(axis=1)):
        raise ValueError('Partial probability simplex')
    if (np.any(p[use]<-1e-8) or np.any(p[use]>1+1e-8)
               or not np.allclose(p[use].sum(axis=1),1.,atol=1e-8,rtol=0.)):
        raise ValueError('Invalid probabilities, check score units')
    ix=np.flatnonzero(use&np.isfinite(g.own))
    summary=mt.stats(d,g,use&np.isfinite(g.own))
    summary['scored']=int(use.sum())
    if not len(ix):
        return summary
    w=weights(g.day[ix])
    cls=direction.classify(g.own[ix])
    y=np.eye(3)[cls]
    v=np.clip(p[ix],0.,1.)
    chosen=v.argmax(axis=1)
    hit=(chosen==cls)
    loss=((v-y)**2).sum(axis=1)
    summary.update(brier=float(w@loss),logloss=float(-w@np.log(np.maximum(1.e-15,v[np.arange(len(v)),cls]))),
        hit=float(w@hit),confidence=calibration(v.max(axis=1),hit,w),
        classes={k:calibration(v[:,j],y[:,j],w) for j,k in enumerate(direction.CLASSES)})
    if reference is not None:
        both=np.isfinite(reference[ix]).all(axis=1)
        summary.update(reference_rows=int(both.sum()),brier_gain=agg(d,g,ix[both],
               ((reference[ix[both]]-y[both])**2).sum(axis=1)-loss[both]))
    return summary


def binary(d,g,p,truth,mask,ref=None):
    use=mask&np.isfinite(p)&np.isfinite(truth)
    ix=np.flatnonzero(use)
    r=mt.stats(d,g,use)
    if len(ix):
        w=weights(g.day[ix])
        miss=(p[ix]-truth[ix])**2
        r.update(brier=float(w@miss),calibration=calibration(p[ix],truth[ix],w))
        if ref is not None:
            both=np.isfinite(ref[ix])
            r.update(reference_rows=int(both.sum()),brier_gain=agg(d,g,ix[both],
                      (ref[ix[both]]-truth[ix[both]])**2-miss[both]))
    return r


def quantile(d,g,p,y,mask,q):
    valid=mask&np.isfinite(y)&np.isfinite(p)
    ix=np.flatnonzero(valid)
    error=y[ix]-p[ix]
    return dict(**mt.stats(d,g,valid),pinball=agg(d,g,ix,np.maximum(q*error,(q-1.)*error)*10000),
                covered=agg(d,g,ix,error<=0),q=q)


def interval(d,g,lo,hi,mask):
    valid=mask&np.isfinite(g.own)&np.isfinite(lo)&np.isfinite(hi)
    ix=np.flatnonzero(valid)
    left,right=np.minimum(lo[ix],hi[ix]),np.maximum(lo[ix],hi[ix])
    return dict(**mt.stats(d,g,valid),crossed=int((lo[ix]>hi[ix]).sum()),
        covered=agg(d,g,ix,(left<=g.own[ix])&(g.own[ix]<=right)),width=agg(d,g,ix,(right-left)*10000))


def uncertainty(d,g,mu,sigma,mask):
    valid=mask&np.isfinite(g.y)&np.isfinite(sigma)&np.isfinite(mu)
    ix=np.flatnonzero(valid)
    if np.any(sigma[ix]<=0):
        raise ValueError('Invalid predicted standard deviation')
    r=mt.stats(d,g,valid)
    if len(ix):
        outcomes=emos.scores(g.y[ix]-mu[ix],sigma[ix])
        for k,v in zip(('crps','coverage80','score80','width80','lower','upper'),outcomes.T,strict=True):
            r[k]=agg(d,g,ix,v*(10000 if k in ('crps','score80','width80') else 1))
    return r


def actions(d,g,values,mask):
    out={}
    for k in values:
        if not k.endswith('_switch'):
            continue
        name=k[:-7]
        chosen=values[k]
        candidate=values[name+'_candidate']
        rows=np.flatnonzero(mask&np.isfinite(chosen)&np.isfinite(candidate))
        other=candidate[rows].astype(int)
        go=chosen[rows].astype(bool)
        if (not np.all(np.isin(chosen[rows],(0.,1.))) or len(set(g.day[rows]))!=len(rows)
            or not np.all(candidate[rows]==other) or np.any(other<0) or np.any(other>=len(g.ids))
            or np.any(g.day[rows]!=g.day[other]) or not mask[other].all()):
            raise ValueError('Invalid switch nominations')
        # The nominated incumbent can also be its own alternative. Retain non-switches on eligible days.
        baseline=values['Tree34']
        support=mask&np.isfinite(baseline)
        if not support[rows].all() or not support[other].all():
            raise ValueError('Missing nominated incumbent score')
        original=np.full(len(g.ids),np.nan)
        use=support&np.isin(g.day,g.day[rows])
        original[use]=0.
        original[rows]=1.
        marked=original.copy()
        marked[rows[go]]=0.
        marked[other[go]]=1.
        result,_,_=mt.selection(d,g,marked,original,mask)
        result.update(decisions=len(rows),switches_issued=int(go.sum()),nontrivial=int((other!=rows).sum()))
        if name+'_alert' in values:
            result['alarms']=int(np.nansum(values[name+'_alert'][rows]))
        delta=values[name+'_delta_bp']
        finite=np.isfinite(g.own[other])&np.isfinite(g.own[rows])&np.isfinite(delta[rows])
        err=delta[rows[finite]]-10000*(g.own[other[finite]]-g.own[rows[finite]])
        result.update(predicted_gaps=len(err),gap_mae=mt.average(np.abs(err)))
        out[name]=result
    return out


def matrix(v,name):
    return np.column_stack([v[name+'_'+k] for k in DIRECTIONS])


def diagnostic(d,g,v,units,control,*,detail=True):
    mask=mt.eligible(d,g)
    result=dict(eligible=mt.stats(d,g,mask),coverage={},points={},probabilities={},tail={},quantile={},dispersion={},
                comparisons={},selection={},intervals={},fallback={},actions={})
    threshold=np.where(np.isfinite(g.own),(g.own<=BOUND).astype(float),np.nan)
    baseline=matrix(v,'prior')
    for k,unit in units.items():
        x=v[k]
        active=mask&np.isfinite(x)
        result['coverage'][k]=dict(unit=unit,scored=int(active.sum()),shadow=int((g.shadow&g.trade&np.isfinite(x)).sum()))
        if unit in ('own_return','excess_return','positive_magnitude','negative_magnitude'):
            actual=(g.y if unit=='excess_return' else g.own if unit=='own_return' else
                    np.maximum(0.,g.own if unit=='positive_magnitude' else -g.own))
            r=mt.point(d,g,x,actual,mask)
            if unit in ('excess_return','own_return'):
                ref=control if unit=='excess_return' else 'own_ridge'
                if k!=ref:
                    r['versus']=ref
                    r['paired']=mt.errors(d,g,x,v[ref],actual,mask)[0]
            result['points'][k]=r
        elif unit=='probability_up':
            label=k[:-4]
            ref=matrix(v,'medical_prior') if label in ('H01','H02') else baseline
            result['probabilities'][label]=probs(d,g,matrix(v,label),mask,ref)
        elif unit in ('probability_loss','probability_below_10bp'):
            threshold_name=unit.removeprefix('probability_')
            event=0. if unit=='probability_loss' else -.001
            truth=np.where(np.isfinite(g.own),g.own<event,np.nan)
            ref=v[k.split('_')[0]+'_frequency_'+threshold_name]
            result['tail'][k]=binary(d,g,x,truth,mask,ref)
        elif unit in ('tail_event_probability','probability_tail'):
            if k.startswith('R') and k.endswith('_tail_probability'):
                point=v[k.split('_')[0]+'_tail_historical_q90']
                truth=np.where(np.isfinite(g.own)&np.isfinite(point),-g.own>point,np.nan)
                ref=None
            else:
                truth=threshold
                ref=v.get('D02_historical_tail_probability')
            result['tail'][k]=binary(d,g,x,truth,mask,ref)
        elif unit.startswith(('own_quantile_','relative_quantile_')):
            y=g.own if unit.startswith('own') else g.y
            result['quantile'][k]=quantile(d,g,x,y,mask,int(unit.split('_')[-1])/100)
        elif unit=='conditional_loss_q90':
            result['quantile'][k]=quantile(d,g,x,-g.own,mask&(g.own<0.),.9)
        elif unit=='conditional_loss_mean':
            result['points'][k]=mt.point(d,g,x,-g.own,mask&(g.own<0))
        elif unit in ('conditional_excess_loss','excess_loss','loss_magnitude'):
            boundary=-v[k.split('_')[0]+'_tail_historical_q90'] if k.startswith('R') else BOUND
            y=np.maximum(boundary-g.own,0.)
            if k.endswith('severity'):
                result['points'][k]=mt.point(d,g,x,y,mask&((g.own<boundary) if k.startswith('R') else (g.own<=boundary)))
            elif k.endswith('expected'):
                result['points'][k]=mt.point(d,g,x,y,mask)
        elif unit=='logistic_fraction':
            ix=np.flatnonzero(active)
            result['fallback'][k]=dict(rows=len(ix),mean=agg(d,g,ix,x[ix]),nonzero=int((x[ix]>0).sum()))
        elif unit=='binary_flag':
            result['fallback'][k]=dict(rows=int(active.sum()),ones=int(x[active].sum()))
        elif unit=='relative_sigma':
            suffix='34' if k.endswith('34') else '8'
            result['dispersion'][k]=uncertainty(d,g,v['AB'+suffix],x,mask)
    for a,b in (('q10','q90'),('D04_q10','D04_q90'),('D04_historical_q10','D04_historical_q90')):
        if a in v:
            result['intervals'][a+'-'+b]=interval(d,g,v[a],v[b],mask)
    for z in ('8','34'):
        a,b='SpreadSigma'+z,'VolSigma'+z
        if a in v and b in v:
            use=mask&np.isfinite(v[a])&np.isfinite(v[b])
            left,right=[uncertainty(d,g,v['AB'+z],v[c],use) for c in (a,b)]
            result['dispersion'][a+'-'+b]=dict(rows=left['rows'],days=left['days'],
                    crps_gain=right['crps']-left['crps'] if left['rows'] else None)
    for a,b in (('C_logistic','logistic'),('C_gam','gam'),('Pool1Learned','Pool1Equal'),
                ('Pool2Learned','Pool2Equal')):
        if a+'_pup' in v and b+'_pup' in v:
            p,q=matrix(v,a),matrix(v,b)
            result['probabilities'][a+'-'+b]=probs(d,g,p,mask&np.isfinite(q).all(axis=1),q)
    result['actions']=actions(d,g,v,mask)
    # Explicit single-change comparisons. No choice over the listed penalties or methods.
    extras=[('Learned8','AB8'),('Learned34','AB34'),('C_own_ridge','own_ridge'),('D01_own','D01_direct')]
    for k in ('8','34'):
        for j in ('median','mean','optimized_median'):
            extras.append(('Own'+k+'_expanding_mean_'+j,'Own'+k+'_expanding_mean'))
    for n in ('1','2'):
        for h in ('own','relative'):
            extras.append(('Pool'+n+'Learned_'+h,'Pool'+n+'Equal_'+h))
    for k in v:
        if k.startswith('full_'):
            extras.append((k,k[5:]))
        if 'rff_ridge' in k:
            extras.append((k,k.replace('rff_ridge','ridge')))
    for a,b in extras:
        if a in v and b in v:
            actual=g.own if units[a]=='own_return' else g.y
            result['comparisons'][a+'-'+b]=mt.errors(d,g,v[a],v[b],actual,mask)[0]
    if detail:
        pairs=[('pairwise','paired_ridge'),('lambdamart','paired_ridge'),('T11_relative','T10_relative'),
               ('Pool1Learned_relative','Pool1Equal_relative'),('Pool2Learned_relative','Pool2Equal_relative')]
        names=['pairwise','lambdamart','mlp','extra','leaf20','Learned34','Pool2Learned_relative',
               'F01_relative','F02_relative','F03_relative','F04_relative','S01_relative','S02_relative']
        names.extend(k for k in v if k.startswith('T') and k.endswith('_relative'))
        pairs.extend([('Tech_soxx_pairwise','Tech_base_pairwise'),('Tech_compact_pairwise','Tech_soxx_pairwise'),
                  ('Tech_rolling_pairwise','Tech_relative_only_pairwise'),('Tech_shrinkage_pairwise','Tech_rolling_pairwise'),
                  ('Tech_dcc_pairwise','Tech_shrinkage_pairwise')])
        for a,b in (*pairs,*[(k,control) for k in names]):
            if a not in v or b not in v:
                continue
            val,_,_=mt.selection(d,g,v[a],v[b],mask,rank=a in ('pairwise','lambdamart','T11_relative'))
            result['selection'][a+'-'+b]=val
    return result
