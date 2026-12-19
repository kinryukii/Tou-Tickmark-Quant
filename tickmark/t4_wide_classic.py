"""The two-action legacy baseline, paired MARS models and windowed stopping controls."""
import numpy as np
from . import (methods,storage,t4_wide as w,t4_wide_bank as b,t4_wide_run as run,
               t4_windowed_models as win,t4_sector_models as pair,t4_timing_models as tm,t4_samples)

DEPENDENCIES=('t4_windowed_models','t4_sector_models','t4_timing_models','t4_samples','methods','t4_intraday_data')
PAIRED=('ridge_paths','ridge_delta','mars','mars_sector_bias','mars_sector')
LEGACY=('ten_gbr','ten_34','ten_control')
HISTORY=30


def protocol(group):
    common=dict(first=30,step=20,control='separate industry and side; no use of future action or forecast')
    if group=='paired':
        return dict(**common,arms=PAIRED,partners=[127],parameters=pair.MODEL_SPEC,
                   features=b.sector.FEATURES,lookback=30,weights='one per order and observed paired target',
                   contrast='all five estimators trained locally, category deviations now within sector',
                   target='wait at least a minute then follow capacity vs now; dual nonnegative gates')
    if group=='window':
        return dict(**common,arms=win.ARMS,partners=[162,163],parameters=win.MODEL_SPEC,
                    features=b.sector.FEATURES,lookback='expanding; OOF continuations from preceding fold',
                    fallback='same-minute layer then capacity, until deadline')
    if group=='legacy':
        return dict(**common,arms=LEGACY,partners=[15,44],parameters=methods.PARAMS['shallow_gbr'],
                    features=t4_samples.FEATURES,extended=w.DAILY,lookback='rolling 30 sessions, all history terminal refit',
                    minimum='at least two sessions and 15 usable decisions, otherwise unavailable',
                    target='10 shares; immediate advantage vs delay 10 minutes, common +15 minute mark; evaluate every half hour',
                    overlap='use the exact minute 60 prediction only to compare common all-day simulation, 10 shares only',
                    daily='as traded or complete regular same source Finnhub minute aggregation, no inferred raw share scale',
                    missing='action not comparable, kept explicitly missing')
    raise ValueError('Unsupported T4 family')


def legacy_fit(engine):
    bk=engine.bk
    ids=bk.history(engine.origin,None if engine.origin==bk.stop else 30)
    models=[{},{}]
    details={}
    if not len(ids):
        return models,details,0
    a=bk.load(ids,fields=('legacy',))
    leg=a['legacy']
    for side in (0,1):
        all_ok=np.isfinite(leg[:,:,:15]).all(axis=2)&np.isfinite(leg[:,:,15+side])
        extra_ok=all_ok&np.isfinite(a['daily']).all(axis=1)[:,None]
        for name in LEGACY:
            order,clock=np.where(all_ok if name=='ten_gbr' else extra_ok)
            n_days=len(np.unique(a['day'][order]))
            details[f'{name}.{side}']=[len(order),n_days]
            if n_days<2 or len(order)<15:
                continue
            features=leg[order,clock,:15]
            if name=='ten_34':
                features=np.column_stack((features,a['daily'][order]))
            target=leg[order,clock,15+side]
            models[side][name]=methods._model('shallow_gbr').fit(features,target)
        engine.guard()
    return models,details,sum(map(len,models))


def legacy_predict(engine,models,out):
    a=engine.bk.load(out.rows,fields=('legacy',))
    values=a['legacy']
    forecast=np.full((len(out.rows),12,2,len(LEGACY)),np.nan,dtype=np.float32)
    for side in (0,1):
        for j,name in enumerate(LEGACY):
            fitted=models[side].get(name)
            if fitted is None:
                continue
            ready=np.isfinite(values[:,:,:15]).all(axis=2)
            if name!='ten_gbr':
                ready &= np.isfinite(a['daily']).all(axis=1)[:,None]
            i,k=np.where(ready)
            if not len(i):
                continue
            features=values[i,k,:15]
            if name=='ten_34':
                features=np.column_stack((features,a['daily'][i]))
            y=fitted.predict(features)
            forecast[i,k,side,j]=y
            first=k==1
            ids=i[first]
            out.start[ids,0,side,j]=np.where(y[first]>=0,0,10)
            out.initial[ids,0,side,j]=y[first]
            out.final[ids,0,side,j]=y[first]
            out.reason[ids,0,side,j]=0
    out.extra['half_hour']=forecast


def training(bk,ids,side):
    a=bk.load(ids,side=side,stress=0)
    x=b.fixed(a,b.WIDTH,side)
    stops=b.deadline(a['width'])
    sched=a['schedule'].reshape(-1,b.WIDTH)
    y=b.paired(b.paths(a,0),b.grid(sched,stops))
    weights,ok=b.ready_rows(y,stops)
    return a,x,y,weights,ok


def paired_fit(engine):
    bk=engine.bk
    ids=bk.history(engine.origin,HISTORY)
    trained=[{},{}]
    details={}
    if not len(ids):
        return trained,details,0
    idx=w.SECTORS.index(bk.sector)+1
    for side in (0,1):
        a,x,y,ww,ok=training(bk,ids,side)
        row,k=np.where(ok)
        counts=np.count_nonzero(ww>0,axis=(0,1))
        details[str(side)]=dict(cost=int(counts[0]),fill=int(counts[1]),orders=int(ok.any(axis=1).sum()))
        if min(counts)>0:
            def batches():
                for lo in range(0,len(row),4096):
                    part=row[lo:lo+4096],k[lo:lo+4096]
                    yield x[part],y[part],ww[part],np.full(len(part[0]),idx,np.int8)
            trained[side]=pair.fit_tabular(batches,capacity_column=5,remaining_column=2)
        del a,x,y,ww,ok,row,k
        engine.guard()
    return trained,details,sum(map(len,trained))


def paired_predict(engine,models,out):
    bk=engine.bk
    a=bk.load(out.rows,fields=('history','live','schedule'))
    scheduler=a['schedule'].reshape(-1,b.WIDTH)
    ends=b.deadline(a['width'])
    sec=w.SECTORS.index(bk.sector)+1
    for side in (0,1):
        x=b.fixed(a,b.WIDTH,side)
        for arm in PAIRED:
            m=models[side].get(arm)
            g=np.full(scheduler.shape,np.nan)
            advantage=np.full_like(g,np.nan)
            if m is not None:
                for lo in range(0,len(x),32):
                    ix=slice(lo,lo+32)
                    z=x[ix].reshape(-1,26)
                    values=m.predict(z,np.full(len(z),sec,dtype=np.int8))
                    g[ix]=np.where((values>=0).all(axis=1),1.,-1.).reshape(-1,b.WIDTH)
                    advantage[ix]=values[:,0].reshape(-1,b.WIDTH)
            start,reason,_,_=b.choose(g,scheduler,ends)
            if m is None:
                reason[:]=3
            out.put(side,arm,(start,reason,advantage[:,0],advantage[np.arange(len(x)),start]))


def windows(engine):
    bk=engine.bk
    previous=None
    lo=bk.day0
    history=[]
    continuations=None
    if engine.number:
        prev=engine.completed[-1][0]
        previous=run.read_model(engine.training/prev)
        lo=engine.origins[engine.number-1]
        if previous is not None:
            if previous['pending']:
                raise ValueError('Unexpected delayed close')
            history=[dict(first_at=k) for k in previous['history']]
        if len(bk.dates(lo,engine.origin)):
            continuations=run.read_output(engine.result/prev,('row','later'))
    ids=bk.history(engine.origin,engine.origin-lo)
    if not len(ids):
        return previous,dict(updated=False),0
    if continuations is not None and not np.array_equal(bk.meta['row'][ids],continuations['row']):
        raise ValueError('Continuation and T4 stock day disagree')
    # First fit on all newly supported trading days. Subsequent folds reuse their earlier OOF actions.
    for n in (b.WIDTH,b.SHORT):
        ix=np.flatnonzero(bk.meta['width'][ids]==n)
        for chunk in np.unique(bk.meta['day'][ids[ix]]//4):
            sub=ix[bk.meta['day'][ids[ix]]//4==chunk]
            rows=ids[sub]
            a=bk.load(rows,stress=0)
            block=b.make_block(bk,a,n)
            block['first_at']=bk.ref.calendar[bk.name(int(a['day'][0]))][0]
            if any(r['first_at']==block['first_at'] for r in history):
                # Split on whole dates only. Capacity at the widest disclosed sector may exceed 96 order-days.
                raise ValueError('Day split produced a duplicate time identifier')
            if continuations is None:
                block['continuation']=win.continuation(block,None)
            else:
                block['continuation']=continuations['later'][sub,:,:,:n].reshape(-1,n,len(win.ARMS))
            history.append(block)
    first=engine.bk.name(engine.origin)+'T00:00:00+00:00'
    fit=win.fit(history,first,previous=previous,guard=engine.guard)
    if fit['pending']:
        raise ValueError('Maturity cutoff violation')
    return fit,dict(updated=True,added_days=len(np.unique(bk.meta['day'][ids])),
                    training_plans=fit['training_plans'],cutoff_ns=int(fit['cutoff'])),sum(
                        head is not None for heads in fit['heads'] for head in heads)


def window_predict(engine,models,out):
    bk=engine.bk
    y=np.zeros((len(out.rows),2,2,b.WIDTH,len(win.ARMS)),np.uint16)
    for n in (b.WIDTH,b.SHORT):
        parts=np.flatnonzero(bk.meta['width'][out.rows]==n)
        for start in range(0,len(parts),96):
            idx=parts[start:start+96]
            a=bk.load(out.rows[idx],fields=('history','live','schedule'))
            x=np.stack([b.fixed(a,n,side) for side in (0,1)],axis=1)
            schedule=np.repeat(a['schedule'][:,:,:n].reshape(-1,n),2,axis=0)
            block=dict(x=x.reshape(-1,26),schedule=schedule,side=np.tile([0,1],len(idx)*2),
                       first_at=bk.ref.calendar[bk.name(int(a['day'][0]))][0])
            selected,layer=win._signals(block,models)
            later=win._next_attempt(selected) if models else win.continuation(block,None)
            y[idx,:,:,:n]=later.reshape(len(idx),2,2,n,-1)
            chosen=selected.argmax(axis=1)
            active=np.take_along_axis(layer,chosen[:,None,:],axis=1)[:,0,:]
            why=np.where(active==win._DEADLINE,1,np.where(active==win._CAPACITY,2,
                            np.where(active==np.arange(len(win.ARMS)),0,5)))
            out.start[idx]=chosen.reshape(-1,2,2,len(win.ARMS))
            out.reason[idx]=why.reshape(-1,2,2,len(win.ARMS))
            out.initial[idx]=selected[:,0,:].reshape(-1,2,2,len(win.ARMS))
            out.final[idx]=active.reshape(-1,2,2,len(win.ARMS))
    out.extra['later']=y


def train(engine):
    return {'legacy':legacy_fit,'paired':paired_fit,'window':windows}[engine.group](engine)


def predict(engine,models,details,out):
    return {'legacy':legacy_predict,'paired':paired_predict,'window':window_predict}[engine.group](engine,models,out)
