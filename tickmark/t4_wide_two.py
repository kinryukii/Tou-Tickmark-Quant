"""Two-stage timing. Round-two labels always use archived earlier forward decisions."""
from datetime import date
import numpy as np
from . import (methods, t4_intraday as intra, t4_wide as w, t4_wide_bank as b,
               t4_wide_run as run)

DEPENDENCIES=('t4_intraday','t4_intraday_data','methods','t4_research_replay')
ARMS=('r1_historical','r1_realtime','r2_historical','r2_realtime')
FEATURES=('history','live','schedule')
HISTORY=30
TEACHER=20


def protocol(group):
    if group not in ('intraday','pilot15'):
        raise ValueError('Unknown two-stage policy')
    return dict(arms=ARMS,first=30,step=20,source=108 if group=='intraday' else 104,
        features=b.orders.REALTIME_FEATURES,split=5,
        price='net now minus net wait = cost wait minus cost now, same plan and close',
        fit_minutes=1 if group=='intraday' else 15,rotation='calendar ordinal modulo stride',
        training_ranks=200 if group=='intraday' else 150,
        score_minutes=1,models=dict(ridge=methods.PARAMS['ridge'],hist=intra.GBDT,ridge_weight=.5),
        history='inclusive of all mature minutes on the registered grid and complete real-time rows',
        first_round='last 30 sessions, next available capacity, shared for historical and real-time fits',
        second_round='last 20 sessions, same earlier out-of-fold real-time R1 teacher for both estimators',
        terminal='same trailing 30 and 20 sessions, not a pooled in-sample replay',
        sparse='no previous fit yields a capacity decision and no teacher record',
        peak_limit_bytes=5*1024**3)


def rotation(bk,days,step):
    ordinal=np.array([date.fromisoformat(bk.name(int(day))).toordinal() for day in days],np.int32)
    return np.arange(b.WIDTH)%step==np.repeat(ordinal,2)[:,None]%step


def previous(engine,ids,fields=('later',),*,source=None):
    # Can span two completed folds at the terminal partial boundary.
    bk=engine.bk
    out={field:[] for field in fields}
    expected=bk.meta['row'][ids]
    actual=[]
    if not len(ids):
        return None
    low=bk.meta['day'][ids[0]]
    for j in range(engine.number):
        left,right=engine.origins[j:j+2]
        if right<=low or left>=engine.origin:
            continue
        order=bk.dates(left,right)
        if not len(order):
            continue
        folder=(source if source is not None else engine.result)/engine.completed[j][0]
        record=run.read_output(folder,('day','row',*fields))
        if not np.array_equal(record['row'],bk.meta['row'][order]) or not np.array_equal(record['day'],bk.meta['day'][order]):
            raise ValueError('Teacher alignment mismatch')
        valid=record['day']>=low
        if np.any(record['day']>=engine.origin) or bk.clocks[record['day'][-1]]>=bk.cutoff(engine.origin):
            raise ValueError('Teacher outcome not mature at origin')
        actual.append(record['row'][valid])
        for k in fields:
            out[k].append(record[k][valid])
    if not actual or not np.array_equal(np.concatenate(actual),expected):
        raise ValueError('Incomplete earlier-session order grid')
    return {k:np.concatenate(v) for k,v in out.items()}


def stage2(engine):
    if engine.origin<engine.origins[0]+TEACHER:
        return np.empty(0,int)
    return engine.bk.history(engine.origin,TEACHER)


def valid_waits(waits,ends):
    present=waits[:,0]>=0
    minute=np.arange(waits.shape[-1])
    if (np.any((waits<=minute)&(minute<ends[:,None])&present[:,None]) or
            np.any(waits>ends[:,None]) or np.any(waits[~present]!=-1)):
        raise ValueError('Non-forward teacher clock')
    return present


def rows(engine,ids,side,earlier,step,limit):
    bk=engine.bk
    if not len(ids):
        return
    for lo in range(0,len(ids),192):
        pos=slice(lo,lo+192)
        a=bk.load(ids[pos],(*FEATURES,'paths'),side=side,stress=0)
        end=b.deadline(a['width'])
        schedule=a['schedule'].reshape(-1,b.WIDTH)
        score=b.paths(a,0)[:,:,0]
        h=b.realtime(b.fixed(a,b.WIDTH,side))
        good=np.isfinite(h).all(axis=2)&(np.arange(b.WIDTH)<end[:,None])
        good&=np.repeat(a['rank']<=limit,2)[:,None]
        if step>1:
            good&=rotation(bk,a['day'],step)
        if earlier is None:
            wait=b.grid(schedule,end)
        else:
            wait=earlier[pos,:,side].reshape(-1,b.WIDTH)
            good&=valid_waits(wait,end)[:,None]
        i,j=np.where(good)
        y=score[i,wait[i,j]]-score[i,j]
        ok=np.isfinite(y)
        i,j=i[ok],j[ok]
        if len(i):
            yield h[i,j],y[ok].astype(np.float64),a['idx'][i//2],j


def train(engine):
    bk=engine.bk
    models=[{},{}]
    counts={}
    n=0
    for label,ids in [('r1',bk.history(engine.origin,HISTORY)),('r2',stage2(engine))]:
        if not len(ids):
            continue
        earlier=previous(engine,ids)['later'] if label=='r2' else None
        for side in (0,1):
            pieces=[(x,y) for x,y,_,_ in rows(engine,ids,side,earlier,engine.rule['fit_minutes'],engine.rule['training_ranks'])]
            if not pieces:
                continue
            x,y=map(np.concatenate,zip(*pieces))
            del pieces
            counts[label+'.'+w.SIDES[side]]=len(y)
            fit=intra._estimators(x,y,5)
            for view,pair in fit.items():
                models[side][label+'_'+view]=pair
                n+=2
            del x,y
            engine.guard()
    return models,dict(observations=counts),n


def score(models,x):
    ready=np.isfinite(x).all(axis=2)
    pred=np.full(x.shape[:2],np.nan)
    if models is not None and ready.any():
        current=x[ready]
        pred[ready]=.5*(models[0].predict(current)+models[1].predict(current))
    return pred


def predict(engine,models,details,out):
    later=np.full((len(out.rows),2,2,b.WIDTH),-1,np.int16)
    for lo in range(0,len(out.rows),192):
        part=slice(lo,lo+192)
        a=engine.bk.load(out.rows[part],FEATURES)
        schedule=a['schedule'].reshape(-1,b.WIDTH)
        ends=b.deadline(a['width'])
        for side in (0,1):
            x=b.realtime(b.fixed(a,b.WIDTH,side))
            for name in engine.arms:
                model=models[side].get(name)
                signals=score(model,x if name.endswith('realtime') else x[:,:,:5])
                result=b.choose(signals,schedule,ends)
                if model is None:
                    result[1][:]=3
                elif name=='r1_realtime':
                    later[part,:,side]=b.choose(signals,schedule,ends,waits=True).reshape(-1,2,b.WIDTH)
                out.put(side,name,result,indices=part)
    out.extra['later']=later
