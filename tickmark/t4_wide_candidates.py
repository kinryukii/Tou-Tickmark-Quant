"""Legacy R2 candidate suite, including its distinct 3-channel TCN and tail guards."""
from importlib.metadata import version
import numpy as np

from . import (storage,t4_wide as w,t4_wide_bank as b,t4_wide_run as runner,t4_wide_two as parent,
               t4_candidate_run as candidates,t4_candidate_models as tab,
               t4_candidate_sequence as sequence,t4_candidate_scoring as scoring)

DEPENDENCIES=('t4_wide_two',*parent.DEPENDENCIES,'t4_candidate_run','t4_candidate_rows',
              't4_candidate_models','t4_candidate_sequence','t4_candidate_scoring')


def protocol(group):
    if group!='candidates':
        raise ValueError('Expected R2 candidate family')
    return dict(arms=scoring.MODEL_POLICIES,first=30,step=20,source='candidate run using refit intraday parent',
        prerequisite=parent.protocol('intraday'),fit_minutes=15,scored_minutes=1,exposure='development',
        sample='all earlier eligible finite joined sequences and real-time rows on staggered 15-minute grid',
        channels=['signed close/open minus one','high/low minus one','log1p(volume)'],
        control='shared earlier 108 R1 actions, earlier fitted 108 R2 real-time GBDT for the STR blends',
        target='cost avoided by starting now versus the preceding R1 continuation, 20 sessions',
        methods=tab.PARAMS,temporal=sequence.SEQUENCE_PARAMETERS,torch=version('torch'),peak_limit_bytes=5*1024**3)


def source(engine):
    if 'parent_key' not in engine.cache:
        pilot=engine.spec['input']['scope']=='resource pilot'
        spec=runner.design(parent,'intraday',engine.bk.ref,pilot)
        identity=runner.key_for(spec)
        train,result=runner.locations(identity,engine.bk.sector)
        commit=storage.read(train/'complete.json')
        if commit['design']!=identity or commit['source']!=engine.source:
            raise ValueError('Earlier 108 parent identity changed')
        engine.cache.update(parent_key=identity,train=train,result=result,folds=commit['folds'])
    cache=engine.cache
    row=cache['folds'][engine.number]
    if row[0]!=engine.name or storage.file_hash(cache['train']/row[0]/'manifest.json')!=row[1]:
        raise ValueError('Misaligned 108 ensemble')
    for j in range(max(0,engine.number-2),engine.number):
        old=cache['folds'][j]
        if storage.file_hash(cache['result']/old[0]/'manifest.json')!=old[2]:
            raise ValueError('Earlier teacher receipt changed')
    return cache


def channels(raw,anchors,i,j,side):
    start=anchors[i,j].astype(np.int32)
    if np.any(start<0) or np.any(start+30>390):
        raise ValueError('Unpublished sequence')
    block=raw[i[:,None],start[:,None]+np.arange(30)]
    seq=np.empty((*block.shape[:2],3),np.float32)
    seq[:,:,0]=(1-2*side)*(block[:,:,3]/block[:,:,0]-1)
    seq[:,:,1]=block[:,:,1]/block[:,:,2]-1
    seq[:,:,2]=np.log1p(block[:,:,4])
    if not np.isfinite(seq).all():
        raise ValueError('Bad sequence support')
    return seq


def train(engine):
    ref=source(engine)
    models=[None,None]
    details=dict(parent=ref['parent_key'],fold=ref['folds'][engine.number][1],rows={})
    ids=parent.stage2(engine)
    if not len(ids):
        return models,details,0
    wait=parent.previous(engine,ids,source=ref['result'])['later']
    tree=runner.read_model(ref['train']/engine.name)
    bk=engine.bk
    tape=bk.raw(ids)
    anchor=bk.load(ids,('anchor',))['anchor']
    count=0
    for side in (0,1):
        if 'r2_realtime' not in tree[side]:
            continue
        sample=[]
        for x,y,row,k in parent.rows(engine,ids,side,wait,15,200):
            i=row-ids[0]
            good=anchor[i,k]>=0
            if good.any():
                sample.append((x[good],y[good],channels(tape,anchor,i[good],k[good],side),bk.meta['asset'][row[good]]))
        if not sample:
            continue
        x,y,s,tickers=map(np.concatenate,zip(*sample))
        details['rows'][w.SIDES[side]]=len(y)
        models[side]=dict(table=tab.fit_tabular(x,y,tickers),temporal=sequence.fit_sequence(s,y,x),
                          controls=parent.intra._estimators(x,y,5))
        count+=len(models[side]['table'])+len(models[side]['temporal'])+4
        engine.guard()
    return models,details,count


def predict(engine,models,details,out):
    ref=source(engine)
    if details['parent']!=ref['parent_key'] or details['fold']!=ref['folds'][engine.number][1]:
        raise ValueError('Changed parent fold')
    bk=engine.bk
    tree=runner.read_model(ref['train']/engine.name)
    for lo in range(0,len(out.rows),128):
        idx=slice(lo,lo+128)
        ids=out.rows[idx]
        a=bk.load(ids,(*parent.FEATURES,'anchor'))
        tape=bk.raw(ids) if any(models) else None
        sched=a['schedule'].reshape(-1,b.WIDTH)
        ends=b.deadline(a['width'])
        for side in (0,1):
            if models[side] is None:
                for arm in engine.arms:
                    out.put(side,arm,(sched[:,0],3,None,None),indices=idx)
                continue
            x=b.realtime(b.fixed(a,b.WIDTH,side))
            ok=np.isfinite(x).all(axis=2)&(np.arange(b.WIDTH)<ends[:,None])
            ok&=np.repeat(a['anchor']>=0,2,axis=0)
            valid=np.logical_and.accumulate(ok,axis=1)
            i,j=np.where(valid)
            forecasts={name:np.full(sched.shape,np.nan) for name in engine.arms}
            for lo2 in range(0,len(i),8192):
                p,q=i[lo2:lo2+8192],j[lo2:lo2+8192]
                s=channels(tape,a['anchor'],p//2,q,side)
                r=candidates.model_scores(models[side],x[p,q],s,a['asset'][p//2],tree[side]['r2_realtime'][1])
                if set(r)!=set(forecasts):
                    raise ValueError('Candidate suite changed')
                for name,pred in r.items():
                    forecasts[name][p,q]=pred
            for name,scores in forecasts.items():
                out.put(side,name,b.choose(scores,sched,ends),indices=idx)
            engine.guard()
