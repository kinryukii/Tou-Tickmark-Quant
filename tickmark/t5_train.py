"""T5 small-account development training. Frozen projection and reusable per-fold OOF outputs."""
import argparse,os,sys,time,pickle,subprocess
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,as_completed

from .resources import JobMeter
from . import storage,study,t5_train_plan as plan,t5_train_data as data,t5_train_speed as speed
from .layout import safe_child
from .t5_train_data import check,code,TR,RES,AN
import numpy as np

def weight(arr,ids):
    # One mass per date, equal within-date holding, equal within holding/date.
    day=arr['day'][ids].astype(np.int64)
    h=arr['hold'][ids]
    if not len(day):
        return np.empty(0)
    keys,ix,freq=np.unique(day*(1<<24)+h,return_inverse=True,return_counts=True)
    dates,didx,count=np.unique(keys//(1<<24),return_inverse=True,return_counts=True)
    w=1./(len(dates)*count[didx[ix]]*freq[ix])
    check(np.isclose(w.sum(),1) and np.all(w>0),'Invalid equal-day weights')
    return w

def trainids(arr,valid):
    # Only consume labels that matured before the validation day, purge the same position across the boundary.
    if not valid.size:
        return np.empty(0,int)
    start=int(arr['day'][valid[0]])
    cutoff=int(datetime.strptime(str(start),'%Y%m%d').replace(tzinfo=timezone.utc).timestamp())
    i=np.flatnonzero((arr['day']<start)&arr['ready']&(arr['available_at']<cutoff)&(arr['next_day']<start))
    return i[~np.isin(arr['hold'][i],arr['hold'][valid])]

def folds(arr,days):
    check(np.all(days[1:]>days[:-1]) and days[-1]<20260101 and np.all(arr['day'][1:]>=arr['day'][:-1]),'Calendar order')
    table=[]
    start=30
    # First fit does not depend on any validation outcome.
    while start<len(days):
        clock=days[start:start+20]
        lo,hi=np.searchsorted(arr['day'],[clock[0],clock[-1]+1])
        valid=np.arange(lo,hi)
        tr=trainids(arr,valid)
        if len(valid) and len(np.unique(arr['day'][tr]))>=30:
            table.append(dict(id=len(table),first=int(clock[0]),last=int(clock[-1]),width=len(clock),
                              start=int(lo),stop=int(hi),n_train=len(tr)))
        start+=20 if table else 1
    check(len(table)>0,'Too few mature dates')
    return table

def ids(arr,fold):
    va=np.arange(fold['start'],fold['stop'])
    tr=trainids(arr,va)
    check(len(tr)==fold['n_train'] and np.all(arr['available_at'][tr]<arr['at'][va].min()) and
          not np.intersect1d(arr['hold'][tr],arr['hold'][va]).size,'Invalid fold')
    return tr,va

def file_identity(path):
    return dict(key=path.name,manifest=storage.file_hash(path/'receipt.json'))

def fit_key(spec):
    return storage.digest(dict(stage='fit',spec=spec))
def outpath(key):
    return safe_child(RES,'t5','oof',key)
def modelpath(key):
    return safe_child(TR,'models','T5','small',key)
def check_output(out):
    rec=storage.read(out/'receipt.json')
    check(out.name==rec['key'] and storage.file_hash(out/'pred.npy')==rec['pred_sha'] and
          storage.file_hash(out/'folds.json')==rec['fold_sha'],'Damaged fit')
    return rec

def task_spec(folder,name,prior,bench,parallel):
    return data.spec(name,source=folder.name,projection=storage.file_hash(folder/'index.json'),
        models=code('t5_train','t5_r1_models','methods','t5_gam'),engineering=bench,
        concurrency=parallel,prior_mean=file_identity(prior) if prior else None)

def _one(arr,fold,name,bench,path,prior_pred,parallel):
    from . import t5_r1_models as alg
    alg.BLOCK=bench['block']
    os.environ['T5_GBR_THREADS']=str(bench['threads'] if parallel==1 else 1)
    start=time.perf_counter()
    tr,va=ids(arr,fold)
    idx=[plan.FEATURES.index(k) for k in data.PROTO['slices'].get(name,plan.FEATURES)]
    y=arr['Y'][tr]
    if prior_pred is not None:
        y[:,4]=(prior_pred[tr,0]-y[:,0])**2
    w=weight(arr,tr)
    selected=arr['X'][tr]
    if len(idx)!=len(plan.FEATURES):
        selected=selected[:,idx]
    model=alg.fit(speed.family(name),selected,y,w,arr['sector'][tr])
    scores=model.predict(arr['X'][va][:,idx],arr['sector'][va])
    check(scores.shape==(len(va),5) and np.isfinite(scores[:,0]).all(),'Invalid prediction')
    raw=pickle.dumps(model,protocol=5)
    (path/'model.pkl').write_bytes(raw)
    # Verify saved model and partition invariance of predictions for every fold.
    replay=pickle.loads(raw)
    halves=[replay.predict(arr['X'][p][:,idx],arr['sector'][p]) for p in np.array_split(va,2) if len(p)]
    check(np.allclose(scores,np.vstack(halves),equal_nan=True,rtol=1e-7,atol=1e-8),'Unequal replay')
    np.save(path/'scores.npy',scores,allow_pickle=False)
    receipt=dict(fold=fold,method=name,model_sha=storage.file_hash(path/'model.pkl'),prediction_sha=storage.file_hash(path/'scores.npy'),
        last_train_maturity=int(arr['available_at'][tr].max()),first_validation=int(arr['at'][va[0]]),
        elapsed=time.perf_counter()-start,features=idx,rows=len(va),
        mature_dates=int(np.unique(arr['day'][tr]).size),holdings=int(np.unique(arr['hold'][tr]).size))
    if name=='quantile':
        receipt['quantile_diagnostics']=json_float(model.parts[0].checks)
    storage.write(path/'receipt.json',receipt)

def json_float(vals):
    import json
    return json.loads(json.dumps(vals,default=lambda x:x.item(),allow_nan=False))

def unit(folder,key,fold,name,bench,prior,parallel):
    root=modelpath(key)/str(fold['id'])
    def build(tmp):
        arr=np.load(folder/'panel.npy',mmap_mode='r',allow_pickle=False)
        ref=np.load(prior/'pred.npy',mmap_mode='r',allow_pickle=False) if prior else None
        _one(arr,fold,name,bench,tmp,ref,parallel)
    made=storage.publish(root,build)
    info=storage.read(root/'receipt.json')
    check(info['fold']==fold and info['method']==name and info['model_sha']==storage.file_hash(root/'model.pkl')
        and info['prediction_sha']==storage.file_hash(root/'scores.npy'),'Corrupt model shard')
    return int(made),info['elapsed']

def metric(arr,scores,name,folds):
    full=np.zeros(len(arr),bool)
    for f in folds:
        if f['width']==20:
            full[f['start']:f['stop']]=True
    keep=np.flatnonzero(full & arr['ready'] & np.isfinite(scores[:,0]))
    meas={}
    w=weight(arr,keep)
    y=arr['Y'][keep,0]
    if name=='quantile':
        for j,level in enumerate(plan.METHODS['quantile']['levels']):
            e=y-scores[keep,j]
            meas[str(level)]=dict(pinball=float(w@np.maximum(level*e,(level-1)*e)),below=float(w@(e<0)))
        meas['crossed']=float(w@(np.min(np.diff(scores[keep],axis=1),axis=1)<0))
    else:
        for j,k in enumerate(plan.TARGETS[:4]):
            estimate=scores[keep,j]
            if np.isfinite(estimate).all():
                target=arr['Y'][keep,j]
                meas[k]=dict(mse=float(w@((estimate-target)**2)),predicted=float(w@estimate),observed=float(w@target))
    return dict(common_complete_windows=len(keep),predicted=int(np.isfinite(scores[:,0]).sum()),metrics=meas)

def run(folder,name,prior=None,parallel=1):
    from .t5_train_plan import NAMES
    check(name in NAMES and parallel in (1,2,3,4),'Unknown fit')
    if name not in ('gam','gam_base','gam_no_t2','gbr'):
        prior=None
    else:
        check(prior is not None and check_output(prior)['method']=='mean','OOF mean needed')
    meter=JobMeter()
    bench=speed.verified(name)
    spec=task_spec(folder,name,prior,bench,parallel)
    with study.track(TR,'fit',spec) as trial:
        key=trial.key
        out=outpath(key)
        made=0
        if not out.exists():
            arr,days,sha=data.load(folder)
            calendar=folds(arr,days)
            print('START',name,key,len(calendar),'folds',flush=True)
            # A representative fold is also a production fold and its payload is reused.
            pilot=max(calendar,key=lambda f:f['n_train'])
            made,seconds=unit(folder,key,pilot,name,bench,prior,parallel)
            snap=meter.snapshot()
            free=snap['system_available_physical_bytes']
            peak=max(snap['job_peak_commit_bytes'],snap['process_peak_working_set_bytes'])
            if free<max(800*2**20,peak*(parallel+1)):
                raise MemoryError('Not enough measured headroom to expand')
            todo=[f for f in calendar if f!=pilot]
            remaining=sum(f['n_train'] for f in todo)/pilot['n_train']*seconds/parallel
            print('PILOT',name,round(seconds,2),'sec',round(peak/2**20),'MiB','remaining_s',round(remaining),flush=True)
            work_start=time.perf_counter()
            total=sum(f['n_train'] for f in todo)
            finished=0
            def progress(j,f):
                nonlocal finished
                finished+=f['n_train']
                if j%10==0:
                    left=(time.perf_counter()-work_start)*(total-finished)/max(1,finished)
                    print('PROGRESS',name,j+1,len(calendar),'remaining_s',round(left),flush=True)
            if parallel==1:
                for j,f in enumerate(todo,1):
                    made+=unit(folder,key,f,name,bench,prior,parallel)[0]
                    progress(j,f)
            else:
                with ProcessPoolExecutor(max_workers=parallel) as pool:
                    jobs={pool.submit(unit,folder,key,f,name,bench,prior,parallel):f for f in todo}
                    for j,fut in enumerate(as_completed(jobs),1):
                        made+=fut.result()[0]
                        progress(j,jobs[fut])
            root=modelpath(key)
            def publish(tmp):
                scores=np.full((len(arr),5),np.nan)
                receipts=[]
                for f in calendar:
                    fd=root/str(f['id'])
                    scores[f['start']:f['stop']]=np.load(fd/'scores.npy',allow_pickle=False)
                    receipts.append(storage.file_hash(fd/'receipt.json'))
                np.save(tmp/'pred.npy',scores,allow_pickle=False)
                storage.write(tmp/'folds.json',calendar)
                storage.write(tmp/'receipt.json',dict(key=key,method=name,projection=sha,projection_folder=folder.name,
                    spec=spec,outputs=plan.TARGETS if name!='quantile' else plan.METHODS['quantile']['levels'],
                    rows='aligned with projection key, at, terminal, available_at, chronological fold offsets; prior to first support unavailable',
                    class_name=trial.classification,folds=len(calendar),full=sum(f['width']==20 for f in calendar),
                    pilot=snap,shards=receipts,**metric(arr,scores,name,calendar),
                    pred_sha=storage.file_hash(tmp/'pred.npy'),fold_sha=storage.file_hash(tmp/'folds.json'),resources=meter.snapshot()))
            storage.publish(out,publish)
        info=check_output(out)
        for i,digest in enumerate(info['shards']):
            fd=modelpath(key)/str(i)
            check(storage.file_hash(fd/'receipt.json')==digest and storage.file_hash(fd/'model.pkl')==storage.read(fd/'receipt.json')['model_sha'],'Invalid fold')
        trial.result=dict(key=key,new_folds=made,pred_sha=info['pred_sha'],method=name)
    print('COMPLETE',name,key,'new',made,'scored',info['common_complete_windows'],'seconds',round(meter.snapshot()['elapsed_s'],2),
          'peak_MiB',round(info['resources']['job_peak_commit_bytes']/2**20),flush=True)
    return out

def gate():
    from . import t5_simple
    check(getattr(t5_simple,'EVENT_CLOCK','')=='t5-simple-event-asof-v2','Require observation-time event clocks')
    check(plan.SOURCE!='73f1986e0e8e6572b8e515046a13455afe65fabfa49db2c73572212eb199bbe0','Original early-event projection quarantined')
    _,manifest=data.validate()
    check(manifest['event_clock']==t5_simple.EVENT_CLOCK,'Wrong event clock')
    return data.prepare()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods',nargs='+',choices=plan.NAMES,default=plan.NAMES)
    parser.add_argument('--gbr-workers',type=int,default=1,choices=(1,2,3,4))
    args=parser.parse_args()
    folder=gate()
    prior=None
    background=None
    if 'gbr' in args.methods and not speed.location('gbr').is_dir():
        from .resources import JobMeter
        if JobMeter().snapshot().get('system_available_physical_bytes',0)>2400*2**20:
            background=subprocess.Popen([sys.executable,'-B','-u','-m','tickmark.t5_train_speed','gbr'])
    for name in ['mean']+[x for x in args.methods if x!='mean']:
        if name=='gbr' and background:
            check(background.wait()==0,'GBR benchmark failed')
        if not speed.location(name).is_dir():
            speed.tune(name)
        out=run(folder,name,prior,args.gbr_workers if name=='gbr' else 1)
        if name=='mean':
            prior=out
    if background:
        check(background.wait()==0,'GBR benchmark failed')

if __name__=='__main__':
    main()
