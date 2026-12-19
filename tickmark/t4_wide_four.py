"""Four-head estimators with policy-specific out-of-fold teachers; sector sequence controls."""
from importlib.metadata import version
import numpy as np
from . import (t4_wide as w,t4_wide_bank as b,t4_wide_two as two,
               t4_research as previous,t4_research_models as tab,t4_research_sequence as seq,
               t4_research_fast_fit as fast,t4_research_fast_predict as fastp,
               t4_sector_sequence as dual)

DEPENDENCIES=('t4_wide_two','t4_research','t4_research_models','t4_research_sequence',
              't4_research_fast_fit','t4_research_fast_predict','t4_sector_sequence',
              't4_sector_data','t4_sector_models','t4_intraday','t4_intraday_data')
SMOOTH=('ridge','str','str_ablation','mixed_ridge','gam')
FOREST=('ridge','hist_gbdt','fusion','extra_trees','quantile','tail_history')
TEMPORAL=('sequence_linear','tcn')
SETTINGS={'smooth':(SMOOTH,1),'forest':(FOREST,15),'sequence':(TEMPORAL,5),'pairedseq':(TEMPORAL,5),
          'denseforest':(FOREST,1),'densesequence':(TEMPORAL,1),'densepairedseq':(TEMPORAL,1)}
BATCH=8192


def protocol(group):
    names,stride=SETTINGS[group]
    pair=group.endswith('pairedseq')
    return dict(first=30,step=20,arms=names if pair else tuple(r+name for r in ('r1_','r2_') for name in names),
        source=[127] if pair else [114,121],families=names,paired=pair,sequence=names==TEMPORAL,
        training_stride=stride,offset='calendar ordinal modulo stride; no sampling of plans or dates',
        score_stride=1,fit_scope='30 prior sessions for R1, 20 for R2. terminal uses same lookbacks',
        targets='per-order paired cost and fill advantages' if pair else tab.TARGETS,
        features=b.sector.FEATURES if pair else b.orders.REALTIME_FEATURES,
        control='own earlier OOF first-round teachers for R2, no label before fitted R1',
        missing='first missing signal freezes residual capacity; unmatched orders stay in denominator',
        trigger='cost and clipped fill both no worse; tail policy may start at q90 >=1bp if fill no worse',
        tabular=tab.MODEL_PROTOCOL if names!=TEMPORAL else None,
        temporal=dict(**seq.SEQUENCE_SPEC,torch=version('torch'),paired=pair) if names==TEMPORAL else None,
        peak_limit_bytes=5*1024**3)


def kernels():
    fast.install(extra_jobs=1,duplicate_heads=True,histogram_bins=True)
    fastp.install()


def layout(engine,ids,side):
    a=engine.bk.load(ids,side=side,stress=0)
    rule=engine.rule
    x=b.fixed(a,b.WIDTH,side)
    if not rule['paired']:
        x=b.realtime(x)
    ends=b.deadline(a['width'])
    schedule=a['schedule'].reshape(-1,b.WIDTH)
    path=b.paths(a,0)
    ok=np.isfinite(x).all(axis=2)&(np.arange(b.WIDTH)<ends[:,None])
    if rule['sequence']:
        ok&=np.repeat(a['anchor']>=0,2,axis=0)
    if rule['training_stride']>1:
        ok&=two.rotation(engine.bk,a['day'],rule['training_stride'])
    i,j=np.where(ok)
    tape=engine.bk.raw(ids) if rule['sequence'] and len(i) else None
    return a['anchor'],a['ticker_id'][i//2],x[i,j],tape,i,j,ends,path,b.grid(schedule,ends)


def fit_round(engine,ids,side,earlier,models,counts):
    rule=engine.rule
    stage='r1_' if earlier is None else 'r2_'
    names=rule['families']
    anchor,assets,x,tape,i,j,ends,path,capacity=layout(engine,ids,side)
    if not len(i):
        return 0
    owner=w.SECTORS.index(engine.bk.sector)+1
    if rule['paired']:
        y=b.paired(path,capacity)
        weights,ok=b.ready_rows(y,ends)
        measured=weights[i,j]>0
        weight=measured/np.maximum(1,np.column_stack([np.bincount(i,weights=col,minlength=len(ends))[i] for col in measured.T]))
        y=y[i,j]
        n=measured.sum(axis=0)
        counts['paired']=n.tolist()
        if np.min(n)<=0:
            return 0
        def pairbatches():
            for lo in range(0,len(i),BATCH):
                s=slice(lo,lo+BATCH)
                yield (x[s],y[s],weight[s],np.full(len(i[s]),owner,np.int8),assets[s],
                       b.sequence(tape,anchor,i[s],j[s]))
        pair=dual.fit_pair(pairbatches)
        models.update({name:item for name,item in pair.items() if item is not None})
        return len(models)
    fit_count=0
    for idx,name in enumerate(names):
        key=stage+name
        if earlier is None:
            wait=capacity
            alive=np.ones(len(ends),bool)
        else:
            wait=earlier['wait_'+name][:,:,side].reshape(-1,b.WIDTH)
            alive=two.valid_waits(wait,ends)
        y=np.column_stack((path[i,j],path[i,np.maximum(0,wait[i,j])]))
        y[~alive[i]]=np.nan
        counts[key]=np.isfinite(y).sum(axis=0).tolist()
        if not min(counts[key]):
            continue
        def batches():
            for lo in range(0,len(i),BATCH):
                s=slice(lo,lo+BATCH)
                args=x[s],y[s],assets[s]
                yield (*args,b.sequence(tape,anchor,i[s],j[s])) if rule['sequence'] else args
        try:
            if name=='fusion':
                if earlier is None:
                    if not all('r1_'+n in models for n in ('ridge','hist_gbdt')):
                        continue
                    model=models['r1_ridge'],models['r1_hist_gbdt']
                else:
                    model=tab.fit_tabular('ridge',batches),tab.fit_tabular('hist_gbdt',batches)
                    fit_count+=2
            else:
                model=seq.fit_sequence(name,batches) if rule['sequence'] else tab.fit_tabular(name,batches)
                fit_count+=1
            models[key]=model
        except tab.MissingTargets as exc:
            counts[key+'_missing']=list(exc.targets)
        engine.guard()
    return fit_count


def train(engine):
    kernels()
    models=[{},{}]
    heads=[{},{}]
    n=0
    for stage in (1,2):
        if stage==2 and engine.rule['paired']:
            break
        ids=engine.bk.history(engine.origin,30) if stage==1 else two.stage2(engine)
        if not len(ids):
            continue
        earlier=two.previous(engine,ids,tuple('wait_'+k for k in engine.rule['families'])) if stage==2 else None
        for side in (0,1):
            n+=fit_round(engine,ids,side,earlier,models[side],heads[side])
            engine.guard()
    return models,dict(counts=heads),n


def signal(model,x,assets,sequence,pair):
    if pair:
        v=model.predict(x,sequence)
        return np.where(np.isfinite(v).all(axis=1),np.where((v>=0).all(axis=1),1.,-1.),np.nan)
    if sequence is not None:
        return previous._trigger(model.predict(x,assets,sequence))
    if isinstance(model,tuple):
        return previous._trigger(.5*(model[0].predict(x,assets)+model[1].predict(x,assets)))
    return previous._trigger(model.predict(x,assets))


def forecast(rule,a,tape,side,models,keys,earlier):
    x=b.fixed(a,b.WIDTH,side)
    ends=b.deadline(a['width'])
    if not rule['paired']:
        x=b.realtime(x)
    good=np.isfinite(x).all(axis=2)&(np.arange(b.WIDTH)<ends[:,None])
    if rule['sequence']:
        good&=np.repeat(a['anchor']>=0,2,axis=0)
    grids={k:np.full(good.shape,np.nan,np.float32) for k in keys}
    # First-round actions after every minute are required for the teacher.
    # Other policies need just the first trigger/missing value, including the deadline.
    for key in keys:
        model=models.get(key)
        if model is None:
            continue
        alive=np.ones(len(x),bool)
        step=b.WIDTH if earlier else 48
        for pos in range(0,b.WIDTH,step):
            if not alive.any():
                break
            span=slice(pos,pos+step)
            i,j=np.where(good[:,span]&alive[:,None])
            j+=pos
            limit=BATCH if rule['sequence'] else 32768
            for lo in range(0,len(i),limit):
                ij=i[lo:lo+limit],j[lo:lo+limit]
                xx=x[ij]
                features=b.sequence(tape,a['anchor'],*ij) if rule['sequence'] else None
                ids=a['ticker_id'][ij[0]//2]
                grids[key][ij]=signal(model,xx,ids,features,rule['paired'])
            if not earlier:
                alive&=(grids[key][:,span]<0).all(axis=1)
    return grids


def predict(engine,models,details,out):
    kernels()
    rule=engine.rule
    names=rule['families']
    if not rule['paired']:
        for name in names:
            out.extra['wait_'+name]=np.full((len(out.rows),2,2,b.WIDTH),-1,np.int16)
    for lo in range(0,len(out.rows),192):
        part=slice(lo,lo+192)
        ids=out.rows[part]
        a=engine.bk.load(ids,(*two.FEATURES,'anchor'))
        tape=engine.bk.raw(ids) if rule['sequence'] else None
        sched=a['schedule'].reshape(-1,b.WIDTH)
        ends=b.deadline(a['width'])
        for side in (0,1):
            for prefix in (('',) if rule['paired'] else ('r1_','r2_')):
                keys=tuple(prefix+k for k in names)
                teacher=prefix=='r1_'
                grids=forecast(rule,a,tape,side,models[side],keys,teacher)
                for name,key in zip(names,keys,strict=True):
                    values=grids[key]
                    result=b.choose(values,sched,ends)
                    if key not in models[side]:
                        result[1][:]=3
                    elif teacher:
                        actions=b.choose(values,sched,ends,waits=True)
                        out.extra['wait_'+name][part,:,side]=actions.reshape(-1,2,b.WIDTH)
                    out.put(side,key,result,indices=part)
            engine.guard()
