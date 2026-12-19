"""Sector- and direction-local daily-context tournament. Only earlier, frozen OOF guides selection."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from . import (t4_wide as w,t4_wide_run as run,t4_wide_bank as b,t4_intraday as base,
               t3_direction_features as daily)

DEPENDENCIES=('t4_intraday','t4_intraday_data','t4_sector_data','t4_sector_models','t3_direction_features')
VIEWS={'minute':(), 'base8':daily.BASE_FEATURES, 'path26':daily.SIGNAL_PATH_FEATURES,
       'peer16':daily.PEER_CONTEXT_FEATURES,'all34':daily.ENHANCED_FEATURES}
PAIRS=tuple((i,w.DAILY.index(name+'_present')) for i,name in enumerate(w.DAILY)
            if i>=8 and not name.endswith('_present'))
if len(PAIRS)!=13:
    raise ValueError('Unexpected enhanced feature schema')
VIEWS['local16']=w.DAILY[:8]+tuple(w.DAILY[i] for i in sorted(k for pair in PAIRS[:4] for k in pair))
ALGORITHMS=('ridge','hist')
MATCHED=tuple(a+'_'+v for a in ALGORITHMS for v in VIEWS)
ARMS=('ridge_unrestricted',*MATCHED,'adaptive','all34_with_fallback')
WIDTH=len(b.sector.FEATURES)
COLS={v:np.array([*range(WIDTH),*(WIDTH+w.DAILY.index(x) for x in names)],dtype=int) for v,names in VIEWS.items()}
MIN_SESSIONS=10
MIN_PLANS=20
LOOKBACK=120
GRID=15


def protocol(group):
    if group!='context':
        raise ValueError('Expected context group')
    return dict(arms=ARMS,step=20,first=30,methods=ALGORITHMS,inputs=VIEWS,minute_features=b.sector.FEATURES,
        maturity='all path heads paired separately, same session mark observed before next session',
        target='net cost in bps at next historical capacity start minus current start; cost gate',
        weight='total weight one per supported original plan within training design',
        ridge='alpha=1 on standardized columns; all previously mature minutes since first eligible day',
        hist=dict(**base.GBDT,training_sessions=LOOKBACK,minute_stride=GRID,extra_clock=[0,10],
                  offset='calendar index modulo 15; fit all original plans and score every minute'),
        support='matched rows require 34-column input at decision, unrestricted minute-only ridge is separate',
        local16='base eight plus four signal/availability pairs, ranked by sum of squared standardized full ridge coefficients from the preceding fit of this industry and side. Initial order by frozen schema.',
        minimum=dict(sessions=MIN_SESSIONS,orders=MIN_PLANS),fill='no outcome-conditioned fallback',
        primary='adaptive vs immediate and wait_10m on common evidence; all34 vs matched minute,8 and path/peer',
        select=dict(method='nested historical OOF only, by sector and side; latest 120 exchange days; at least 20 paired days',
            eligibility='all matching views with rank <=150; joint proofs both costs and fills, both scenarios',
            score='maximize smaller of mean normal and stress bps saving vs waiting ten minutes',
            guard='fill no worse than -0.5pp in both regimes, else use full34 ridge; ties use arm order',
            fallback='full34 ridge until sufficient evidence, then chosen view, unrestricted ridge if no usable view, capacity last'))


def moment(width):
    return dict(gram=np.zeros((width+2,width+2)),days=0,plans=0,rows=0)


def update(state,x,y,weight,days,orders):
    if not len(x):
        return
    state['days']+=len(np.unique(days))
    state['plans']+=len(np.unique(orders))
    state['rows']+=len(x)
    for lo in range(0,len(x),8192):
        subset=slice(lo,lo+8192)
        block=np.column_stack((np.ones(len(x[subset])),x[subset],y[subset]))
        block*=np.sqrt(weight[subset,None])
        state['gram']+=block.T@block


def linear(state,columns):
    if state['days']<MIN_SESSIONS or state['plans']<MIN_PLANS:
        return None
    gram=state['gram']
    weight=gram[0,0]
    means=gram[0,1:]/weight
    cross=gram[1:,1:]-np.outer(means,gram[0,1:])
    # Centered sufficient statistics avoid reloading the historical minute sample per fold.
    xx=cross[np.ix_(columns,columns)]
    var=np.diag(xx)/weight
    floor=1.e-10*(1.+means[columns]**2)
    scale=np.sqrt(np.where(var>floor,var,1.))
    flat=var<=floor
    z=xx/np.outer(scale,scale)
    z[flat,:]=0
    z[:,flat]=0
    rhs=cross[columns,-1]/scale
    rhs[flat]=0
    z.flat[::len(z)+1]+=1.
    coef=np.linalg.solve(z,rhs)/scale
    return np.r_[means[-1]-means[columns]@coef,coef]


def train_rows(bk,ids,side,*,sampled=False):
    a=bk.load(ids,fields=('history','live','schedule','paths'),side=side,stress=0)
    ends=b.deadline(a['width'])
    x=b.fixed(a,b.WIDTH,side)
    sch=a['schedule'].reshape(-1,b.WIDTH)
    p=b.paths(a,0)[:,:,0]
    later=b.grid(sch,ends)
    y=p[np.arange(len(p))[:,None],later]-p
    steps=np.arange(b.WIDTH)
    ok=np.isfinite(y)&(steps<ends[:,None])
    if sampled:
        offset=np.repeat(a['day'],2)[:,None]%GRID
        ok&=((steps%GRID)==offset)|(steps==0)|(steps==10)
    i,j=np.where(ok)
    return x[i,j],a['daily'][i//2],y[i,j],1./ok.sum(axis=1)[i],a['day'][i//2],i


def add_minutes(bk,ids,side,state):
    # Split at exchange-day boundaries, preserving every paired minute of one plan.
    for d in np.unique(bk.meta['day'][ids]//5):
        group=ids[bk.meta['day'][ids]//5==d]
        x,z,y,weight,days,orders=train_rows(bk,group,side)
        update(state['unrestricted'],x,y,weight,days,orders)
        ok=np.isfinite(z).all(axis=1)
        update(state['matched'],np.column_stack((x[ok],z[ok])),y[ok],weight[ok],days[ok],orders[ok])


def local_columns(earlier):
    if not earlier or 'ridge_all34' not in earlier['pred']:
        return COLS['local16'].copy()
    gram=earlier['state']['matched']['gram']
    # Only information that had entered the preceding fold is eligible for this screen.
    coef=earlier['pred']['ridge_all34'][1+WIDTH:]
    means=gram[0,1+WIDTH:-1]/gram[0,0]
    variance=np.diag(gram)[1+WIDTH:-1]/gram[0,0]-means**2
    effect=coef**2*np.maximum(variance,0)
    priority=sorted(PAIRS,key=lambda p:-(effect[p[0]]+effect[p[1]]))
    return np.r_[np.arange(WIDTH+8),WIDTH+np.sort(np.asarray(priority[:4]).reshape(-1))]


def trees(bk,ids,side,columns):
    eligible=ids[np.isfinite(bk.meta['daily'][ids]).all(axis=1)]
    if not len(eligible):
        return {},dict(plans=0,days=0,rows=0)
    data=[]
    for start in range(0,len(eligible),100):
        batch=eligible[start:start+100]
        x,z,y,weight,days,orders=train_rows(bk,batch,side,sampled=True)
        data.append((x,z,y,weight,days,orders+2*start))
    x,z,y,weight,days,orders=map(np.concatenate,zip(*data))
    info=dict(plans=len(np.unique(orders)),days=len(np.unique(days)),rows=len(y))
    if info['days']<MIN_SESSIONS or info['plans']<MIN_PLANS:
        return {},info
    values=np.column_stack((x,z))
    params=base.GBDT
    result={}
    for view,cols in columns.items():
        if view=='local16' and np.array_equal(cols,columns['peer16']):
            result['hist_'+view]=result['hist_peer16']
        else:
            result['hist_'+view]=HistGradientBoostingRegressor(**params).fit(values[:,cols],y,sample_weight=weight)
    return result,info


def choose_view(history,side):
    if not history:
        return 'ridge_all34',0
    values=np.concatenate(history,axis=0)[:,side]
    values=values[np.isfinite(values).all(axis=(1,2,3))]
    if len(values)<20:
        return 'ridge_all34',len(values)
    means=values.mean(axis=0)
    if not np.isfinite(means).all():
        raise ValueError('Nonfinite inner selection statistic')
    valid=(means[:,:,1]>=-.005).all(axis=1)
    scores=np.where(valid,means[:,:,0].min(axis=1),-np.inf)
    if not valid.any():
        return 'ridge_all34',len(values)
    return MATCHED[int(np.argmax(scores))],len(values)


def train(engine):
    bk=engine.bk
    previous=None
    recent=[]
    last=bk.day0
    if engine.number:
        prev=engine.completed[-1][0]
        previous=run.read_model(engine.training/prev)
        last=engine.origins[engine.number-1]
        for ix in range(engine.number-1,-1,-1):
            if engine.origins[ix+1]<=engine.origin-LOOKBACK:
                break
            if not len(bk.dates(engine.origins[ix],engine.origins[ix+1])):
                continue
            past=run.read_output(engine.result/engine.completed[ix][0],('validation_day','validation'))
            days=past['validation_day']
            if len(days) and (max(days)>=engine.origin or bk.clocks[max(days)]>=bk.cutoff(engine.origin)):
                raise ValueError('Forward observation entered local selection')
            recent.append(past['validation'][(days>=engine.origin-LOOKBACK)])
    add=bk.history(engine.origin,engine.origin-last)
    hist=bk.history(engine.origin,LOOKBACK)
    models,details=[],[]
    n=0
    for side in (0,1):
        local=local_columns(previous[side] if previous is not None else None)
        columns=dict(COLS,local16=local)
        state=previous[side]['state'] if previous is not None else dict(unrestricted=moment(WIDTH),matched=moment(WIDTH+34))
        if len(add):
            add_minutes(bk,add,side,state)
        pred={'ridge_unrestricted':linear(state['unrestricted'],COLS['minute'])}
        for view,cols in columns.items():
            if view=='local16' and np.array_equal(cols,columns['peer16']):
                pred['ridge_'+view]=pred['ridge_peer16']
            else:
                pred['ridge_'+view]=linear(state['matched'],cols)
        pred={k:v for k,v in pred.items() if v is not None}
        fitted,record=trees(bk,hist,side,columns)
        pred.update(fitted)
        chosen,period=choose_view(recent,side)
        details.append(dict(chosen=chosen,past_days=period,hist=record,active=list(pred),local=[w.DAILY[i-WIDTH] for i in local[WIDTH:]],
                      **{k:{n:u[n] for n in ('days','plans','rows')} for k,u in state.items()}))
        models.append(dict(state=state,pred=pred,chosen=chosen,local=local))
        n+=len(set(map(id,pred.values())))
        engine.guard()
    return models,dict(by_side=details,added=len(add),rolling=len(hist)),n


def apply(pred,values,ix):
    if isinstance(pred,np.ndarray):
        return values[:,ix]@pred[1:]+pred[0]
    return pred.predict(values[:,ix])


def predict_grid(bank,a,side,bundle,out,parts):
    x=b.fixed(a,b.WIDTH,side)
    sched=a['schedule'].reshape(-1,b.WIDTH)
    ends=b.deadline(a['width'])
    supported=np.repeat(np.isfinite(a['daily']).all(axis=1),2)
    values=x.reshape(-1,WIDTH)
    good=np.flatnonzero(supported)
    if len(good):
        data=np.column_stack((x[good].reshape(-1,WIDTH),np.repeat(a['daily'][good//2],b.WIDTH,axis=0)))
    actions={}
    for arm in ('ridge_unrestricted',*MATCHED):
        pred=bundle['pred'].get(arm)
        score=np.full(sched.shape,np.nan)
        if pred is not None:
            if arm=='ridge_unrestricted':
                score[:]=apply(pred,values,COLS['minute']).reshape(score.shape)
            elif len(good):
                view=arm.split('_',1)[1]
                score[good]=apply(pred,data,bundle['local'] if view=='local16' else COLS[view]).reshape(len(good),-1)
        result=b.choose(score,sched,ends)
        if pred is None:
            result[1][:]=3
        if arm!='ridge_unrestricted':
            result[1][~supported]=6
            result[0][~supported]=-1
        out.put(side,arm,result,indices=parts)
        actions[arm]=result
    for alias,key in [('adaptive',bundle['chosen']),('all34_with_fallback','ridge_all34')]:
        can=supported & (key in bundle['pred'])
        fallback=actions['ridge_unrestricted']
        final=[np.where(can,current,old) for current,old in zip(actions[key],fallback,strict=True)]
        final[1][~can & (final[1]!=3)]=4
        out.put(side,alias,final,indices=parts)


def scored_days(bk,a,out,parts):
    # Inner rolls use only complete, common OOF comparisons. They cannot remove any order from outer reporting.
    arms=[out.where[k] for k in MATCHED]
    acts=out.start[parts][:,:,:,arms]
    support=out.reason[parts][:,:,:,arms]
    days=[]
    stats=[]
    for d in np.unique(a['day']):
        mask=(a['day']==d)&(a['rank']<=150)
        if not mask.any():
            continue
        candidate=acts[mask].reshape(-1,2,len(arms))
        reasons=support[mask].reshape(candidate.shape)
        paths=a['paths'][mask].reshape(-1,2,2,b.WIDTH,2)
        joints=[]
        for side in (0,1):
            pos=candidate[:,side]
            good=(reasons[:,side]<=1).all(axis=1)
            ix=np.arange(len(pos))[:,None,None]
            ref=paths[:,side,:,10]
            picked=paths[ix,side,np.arange(2)[None,None,:],np.maximum(0,pos)[:,:,None]]
            delta=(ref[:,None,:,:]-picked)*np.array([1.,-1.])
            keep=good&np.isfinite(delta).all(axis=(1,2,3))&(picked[:,:,:,1]>=0).all(axis=(1,2))&(ref[:,:,1]>=0).all(axis=1)
            joints.append(delta[keep].mean(axis=0) if keep.any() else np.full(delta.shape[1:],np.nan))
        days.append(d)
        stats.append(joints)
    return days,stats


def predict(engine,models,details,out):
    bk=engine.bk
    ids=out.rows
    days=[]
    stats=[]
    for d in np.unique(bk.meta['day'][ids]//4):
        parts=np.flatnonzero(bk.meta['day'][ids]//4==d)
        a=bk.load(ids[parts],fields=('history','live','schedule','paths'))
        for side in (0,1):
            predict_grid(bk,a,side,models[side],out,parts)
        date,measure=scored_days(bk,a,out,parts)
        days.extend(date)
        stats.extend(measure)
    out.extra['validation_day']=np.asarray(days,dtype=np.int16)
    out.extra['validation']=np.asarray(stats,dtype=float).reshape(-1,2,len(MATCHED),2,2)

