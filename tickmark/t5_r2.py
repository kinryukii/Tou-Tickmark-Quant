"""Development-only forward policy search over historical T5 OOF predictions."""
import os,argparse,time,pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from . import storage,study,t5_train as r1,t5_train_plan as p,t5_train_data as data,t5_train_speed as speed
from . import t5_r2_bench as engineering
from . import t5_r2_scenarios as scenarios,t5_r2_tree as tree,t5_r2_stats as inference
from .t5_train_data import TR,RES,check,code
from .resources import JobMeter
from .layout import safe_child
import numpy as np

B=np.array(p.BS)
GRIDS={5:[0,1,2,3,4],3:[0,2,4],2:[0,4]}
PARAMS=[(depth,gamma) for depth in (0,1,2) for gamma in (0.,.01,.05)]
def best(scores,arr,tr,names,col):
    if not len(tr):
        return 'mean'
    w=r1.weight(arr,tr)
    y=arr['Y'][tr,col]
    eligible=[name for name in names if np.isfinite(scores[name][tr,col]).all()]
    check(len(eligible)>0,'Missing R1 predictions')
    return min(eligible,key=lambda name:float(w@np.square(scores[name][tr,col]-y)))

def slop(w,pred,y):
    xx=np.sum(pred*pred,axis=1)
    denom=float(w@xx)
    if denom<=1e-20:
        return np.nan
    return max(0.,float(w@np.sum(pred*y,axis=1))/denom)

def survey(arr,mu,risk,i,training):
    q={k:arr[k][i] for k in ('day','at','asset','sector','price','H','nav','next_day')}
    q.update(mu=mu[i],risk=risk[i],basis=arr['X'][i,12],realized=arr['X'][i,14])
    if training:
        q.update({k:arr[k][i] for k in ('now','later','div','available_at')})
    return q

def stats(arr,ix,act):
    w=r1.weight(arr,ix)
    j=act.reshape(len(ix),-1)
    check(np.all(j>=0) and np.all(j<5),'Missing action in strategy selection')
    return w@arr['g'][ix[:,None],j],w@arr['d'][ix[:,None],j]

def choose_b(arr,ix,mapping,limit):
    g,d=stats(arr,ix,mapping)
    feasible=[j for j in range(len(B)) if d[j]<=limit+1e-10]
    if not feasible:
        return -1
    return min(feasible,key=lambda j:(-g[j],d[j],j))

def actions(m,v,scale,block):
    cols=np.asarray(GRIDS[scale])
    return cols[speed.fixed(m[:,cols],v[:,cols],B,block)].astype('i1')

def estimate(arr,calendar,scores,bench,folder):
    n=len(arr)
    mu,risk,dollars=np.full((3,n),np.nan)
    m0,v0,m,v=np.full((4,n,5),np.nan)
    support=np.zeros(n,'i4')
    foldnum=np.full(n,-1,'i2')
    history=[]
    # Use a single historical prediction per observation, fixed as of its own fold.
    for f in calendar:
        tr,va=r1.ids(arr,f)
        tr=tr[np.isfinite(mu[tr])&np.isfinite(risk[tr])]
        choice=best(scores,arr,tr,['mean','elastic','gam_base','gam','pool01','pool1','pool10','gbr'],0)
        risk_name=best(scores,arr,tr,['mean','gam_base','gam','gbr'],3)
        mu[va]=scores[choice][va,0]
        risk[va]=scores[risk_name][va,3]
        dollars[va]=scores[choice][va,1]
        if f['width']==20:
            foldnum[va]=f['id']
        va=va[(arr['next_day'][va]>0)&~arr['short'][va]]
        details=dict(fold=f['id'],mean=choice,risk=risk_name,n=len(tr))
        history.append(details)
        if not len(va) or not len(tr):
            continue
        m0[va],v0[va],support[va]=scenarios.estimate(survey(arr,mu,risk,tr,True),
                      survey(arr,mu,risk,va,False),pairs=bench['scenario_pairs'])
        train=tr[support[tr]>0]
        if len(np.unique(arr['day'][train]))<20 or len(np.unique(arr['hold'][train]))<15:
            continue
        w=r1.weight(arr,train)
        a=slop(w,m0[train,1:],arr['x'][train,1:])
        b=slop(w,v0[train,1:],arr['d'][train,1:])
        if np.isfinite(a+b):
            m[va],v[va]=m0[va]*a,v0[va]*b
            details.update(slope_m=a,slope_v=b)
        if f['id']%10==0:
            print('SCENARIOS',f['id']+1,len(calendar),flush=True)
    np.savez(folder/'values.npz',mu=mu,risk=risk,dollars=dollars,m0=m0,v0=v0,m=m,v=v,support=support,fold=foldnum)
    storage.write(folder/'selection.json',history)

def fixed_grid(arr,calendar,panel,k,bench):
    n=len(arr)
    raw,cal=np.full((2,n,5),-1,'i1')
    valid0=np.flatnonzero(np.isfinite(panel['m0'][:,0]))
    valid=np.flatnonzero(np.isfinite(panel['m'][:,0])&np.isfinite(panel['v'][:,0]))
    raw[valid0]=actions(panel['m0'][valid0],panel['v0'][valid0],k,bench['block'])
    cal[valid]=actions(panel['m'][valid],panel['v'][valid],k,bench['block'])
    a1,a2,selected=np.full((3,n),-1,'i1')
    history=[]
    for f in calendar:
        tr,va=r1.ids(arr,f)
        tr=tr[cal[tr,0]>=0]
        if len(np.unique(arr['day'][tr]))<20 or len(np.unique(arr['hold'][tr]))<15:
            continue
        _,cap=stats(arr,tr,raw[tr,2])
        i=choose_b(arr,tr,raw[tr],cap[0])
        j=choose_b(arr,tr,cal[tr],cap[0])
        history.append(dict(fold=f['id'],a1=i,a2=j,cap=float(cap[0])))
        if i>=0:
            a1[va]=raw[va,i]
        if j>=0:
            a2[va]=cal[va,j]
            selected[va]=j
    return dict(A0=raw[:,2],A1=a1,A2=a2,selected=selected,raw=raw,cal=cal),history

def make_X(arr,market,scores):
    # Strictly observable features. No y, mark on exit, flags, or label support columns.
    a=arr['X']
    extra=scores['gam']
    return np.column_stack((market['mu'],market['risk'],extra[:,2],extra[:,4],scores['quantile'][:,0],
            a[:,5],a[:,6],a[:,7],a[:,8],a[:,10],a[:,11],a[:,15],a[:,16],a[:,4],a[:,2],
            np.eye(4)[arr['sector']]))
def mapping(fixed,method,k):
    if method=='B':
        return fixed['cal']
    if method=='C':
        return np.broadcast_to(np.array(GRIDS[k],'i1'),(len(fixed['A2']),k))
    if method=='C_reachable':
        grid=fixed['cal']
        out=np.empty_like(grid)
        # Map each candidate fraction to the closest B-reachable quantity; larger wins ties.
        for j in range(5):
            delta=np.abs(grid-j)
            out[:,j]=np.max(np.where(delta==np.min(delta,axis=1)[:,None],grid,-1),axis=1)
        return out
    raise ValueError(method)

def _grid(arr,X,fixed,kind,k,bench,fold,tmp):
    start=time.perf_counter()
    tr,va=r1.ids(arr,fold)
    cal=fixed['cal']
    ref=fixed['A2']
    eligible=(ref[tr]>=0)&np.isfinite(X[tr]).all(axis=1)
    tr=tr[eligible]
    va=va[np.isfinite(X[va]).all(axis=1)&(cal[va,0]>=0)]
    use=kind=='B'
    acts=mapping(fixed,kind,k)
    meta=dict(n_train=len(tr),n_valid=len(va),fold=fold['id'],budget=None)
    out=np.full((fold['stop']-fold['start'],len(PARAMS)),-1,'i1')
    pred=out.copy()
    models={}
    if len(va) and len(np.unique(arr['day'][tr]))>=20 and len(np.unique(arr['hold'][tr]))>=15:
        w=r1.weight(arr,tr)
        limit=float(w@arr['d'][tr,ref[tr]])
        ref_index=int(fixed['selected'][va[0]]) if use else k-1
        if ref_index<0:
            ref_index=2
        models=tree.fit_grid(X[tr],arr['g'][tr],arr['d'][tr],acts[tr],w,arr['day'][tr],arr['hold'][tr],
                    limit,reference=ref_index,group_block=bench['block'])
        meta.update(budget=limit,reference_index=ref_index)
        for col,param in enumerate(PARAMS):
            model=models[param]
            if model is None:
                continue
            fit_act=acts[tr,model.predict(X[tr])]
            risk=float(w@arr['d'][tr,fit_act])
            check(risk<=limit+1e-8*max(1,limit) and np.isclose(risk,model.risk,rtol=1e-7,atol=1e-8),
                  'Policy risk infeasible')
            candidate=model.predict(X[va])
            pred[va-fold['start'],col]=candidate
            out[va-fold['start'],col]=acts[va,candidate]
    storage.write(tmp/'models.json',{str(key):None if value is None else r1.json_float(vars(value)) for key,value in models.items()})
    np.savez(tmp/'grid.npz',act=out,choice=pred)
    meta.update(elapsed=time.perf_counter()-start,sha=storage.file_hash(tmp/'grid.npz'),
                trees=storage.file_hash(tmp/'models.json'))
    storage.write(tmp/'receipt.json',meta)

def select_policy(arr,calendar,X,fixed,kind,k,bench,model_folder,folder):
    grid=np.full((len(arr),len(PARAMS)),-1,'i1')
    act=np.full(len(arr),-1,'i1')
    choice=act.copy()
    seen=[]
    started=time.perf_counter()
    for f in calendar:
        admin=model_folder/str(f['id'])
        storage.publish(admin,lambda tmp:_grid(arr,X,fixed,kind,k,bench,f,tmp))
        info=storage.read(admin/'receipt.json')
        check(info['sha']==storage.file_hash(admin/'grid.npz') and info['trees']==storage.file_hash(admin/'models.json')
              and info['fold']==f['id'],'Bad policy fold receipt')
        with np.load(admin/'grid.npz',allow_pickle=False) as stream:
            out,pred=stream['act'],stream['choice']
        tr,va=r1.ids(arr,f)
        grid[va]=out
        candidates=np.nonzero((out>=0).any(0))[0]
        rec=dict(**info,selected=None,reason='no_current_feasible_model')
        if len(candidates):
            past=tr[(fixed['A2'][tr]>=0)&(grid[tr][:,candidates]>=0).all(1)]
            rec.update(validation_support=len(past),reason='insufficient_prior_oof')
            if np.unique(arr['day'][past]).size>=20 and np.unique(arr['hold'][past]).size>=15:
                g,d=stats(arr,past,grid[past][:,candidates])
                _,cap=stats(arr,past,fixed['A2'][past])
                allow=np.flatnonzero(d<=cap[0]+1e-10)
                rec.update(inner_cap=float(cap[0]),reason='no_inner_feasible_model')
                if len(allow):
                    pos=min(allow,key=lambda j:(-g[j],PARAMS[candidates[j]][0],d[j],-PARAMS[candidates[j]][1]))
                    col=candidates[pos]
                    act[va],choice[va]=out[:,col],pred[:,col]
                    rec.update(selected=int(col),inner_gain=float(g[pos]),inner_risk=float(d[pos]),reason='ok')
        seen.append(rec)
        if (f['id']+1)%15==0:
            print('POLICY',kind,k,f['id']+1,len(calendar),'elapsed',round(time.perf_counter()-started,2),flush=True)
    np.savez(folder/'suggestions.npz',action=act,choice=choice)
    storage.write(folder/'selection.json',seen)

def eligibility(arr):
    # M582 can be mapped to an endpoint only if it is due now or due at/after that endpoint.
    return np.where((arr['due']==arr['at'])&(arr['due']>0),0,np.where(
        (arr['terminal']>0)&(arr['due']>=arr['terminal']-60),4,-1)).astype('i1')

def comparisons(arr,market,fixed,all_act,calendar):
    rank=market['fold']
    controls=dict(A0=fixed['A0'],A1=fixed['A1'],A2=fixed['A2'],all_hold=np.full(len(arr),4),
                  sell=np.zeros(len(arr),int),M582=eligibility(arr),
                  positive_Y=np.where(np.isfinite(market['dollars']),4*(market['dollars']>0),-1))
    controls.update(all_act)
    for j in range(5):
        controls['fixed_'+str(j)]=fixed['cal'][:,j]
    # Inner exposure/turnover matching; actual outer differences are reported separately.
    for route in ('B','C'):
        for crit in ('exposure','sold_value','downside'):
            matched=np.full(len(arr),-1,'i1')
            for f in calendar:
                tr,va=r1.ids(arr,f)
                past=tr[(all_act[route][tr]>=0)&(fixed['cal'][tr,0]>=0)]
                if np.unique(arr['day'][past]).size<20:
                    continue
                w=r1.weight(arr,past)
                if crit=='downside':
                    mat=arr['d'][past]
                else:
                    mat=arr['X'][past,11,None]*np.arange(5)/4
                    if crit=='sold_value':
                        mat=arr['X'][past,11,None]-mat
                distance=w@(np.take_along_axis(mat,fixed['cal'][past],axis=1)-mat[np.arange(len(past)),all_act[route][past],None])
                matched[va]=fixed['cal'][va,int(np.argmin(abs(distance)))]
            controls[route+'_'+crit]=matched
    report=inference.evaluate(arr['day'],arr['hold'],arr['asset'],arr['phase'],rank,arr['flags'],
                              arr['x'],arr['g'],arr['d'],controls)
    exposure={}
    impact={}
    for name,act in controls.items():
        ix=np.flatnonzero((act>=0)&(rank>=0)&arr['ready'])
        if len(ix):
            w=r1.weight(arr,ix)
            qty=act[ix]/4
            share=arr['X'][ix,11]
            exposure[name]=dict(rows=len(ix),exposure=float(w@(share*qty)),sold=float(w@(share*(1-qty))))
        if name in ['B','C','A2']:
            impact[name]=dict(active=int(np.sum(act>=0)),unavailable=int(np.sum((rank>=0)&(act<0))),
                         fractions=[int(np.sum(act==j)) for j in range(5)])
    report.update(exposure=exposure,decisions=impact)
    return report

def npz(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)

def assert_payload(out):
    info=storage.read(out/'receipt.json')
    check(out.name==info['key'] and all(storage.file_hash(out/k)==v for k,v in info['files'].items()),'Result checksum mismatch')
    return info

def produce(label,dependencies,callback,source):
    meter=JobMeter()
    setup=data.spec('R2_'+label,source=source,dependencies=dependencies,
                implementation=code('t5_r2','t5_r2_tree','t5_r2_scenarios','t5_r2_stats','t5_train','t5_r2_bench'),
                grid=PARAMS,inner='rolling past complete cases only; exclude unsupported or risk-infeasible folds; no forced actions')
    with study.track(TR,'fit',setup) as trial:
        out=safe_child(RES,'t5','policies',trial.key)
        models=r1.modelpath(trial.key)
        def build(tmp):
            check(meter.snapshot()['system_available_physical_bytes']>950*2**20,'Insufficient resources')
            callback(tmp,models)
            files={f.name:storage.file_hash(f) for f in tmp.iterdir() if f.is_file()}
            storage.write(tmp/'receipt.json',dict(key=trial.key,label=label,spec=setup,files=files,
                          resources=meter.snapshot(),classification=trial.classification))
        made=storage.publish(out,build)
        info=assert_payload(out)
        trial.result=dict(key=trial.key,made=made,files=info['files'])
    print('COMPLETE',label,out.name,'new',made,'seconds',round(info['resources']['elapsed_s'],2),
          'peak_MiB',round(info['resources']['process_peak_working_set_bytes']/2**20),flush=True)
    return out

def inputs(folder,roots):
    arr,days,sha=data.load(folder)
    scores={}
    calendar=r1.folds(arr,days)
    for name in p.NAMES:
        fd=roots[name]
        m=r1.check_output(fd)
        check(m['spec']['protocol']==data.PROTO and m['projection']==sha and name==m['method']
           and m['projection_folder']==folder.name and storage.read(fd/'folds.json')==calendar
           and m['key']==r1.fit_key(m['spec']),'Different R1 delivery')
        scores[name]=np.load(fd/'pred.npy',mmap_mode='r',allow_pickle=False)
    return arr,calendar,scores

def downstream(folder,roots,econ,control,k,kind):
    name='C' if kind=='C_reachable' else kind
    bench=engineering.verified(name)
    def build(tmp,models):
        arr,calendar,scores=inputs(folder,roots)
        panel=npz(econ/'values.npz')
        fx=npz(control/('fixed'+str(k)+'.npz'))
        X=make_X(arr,panel,scores)
        select_policy(arr,calendar,X,fx,kind,k,bench,models,tmp)
    return produce(kind+str(k),dict(scenario=r1.file_identity(econ),A=r1.file_identity(control),engineering=bench),
                   build,folder.name)

def score(folder,roots,econ,control,methods,k):
    dependencies={name:r1.file_identity(path) for name,path in dict(scenarios=econ,controls=control,**methods).items()}
    protocol=data.spec('R2_paired_'+str(k),projection=folder.name,**dependencies,
                        analysis=code('t5_r2_stats','t5_r2'))
    fit=assert_payload(methods['C'])
    desc=dict(protocol=protocol,fit_identity=dict(key=fit['key'],made=True,files=fit['files']),
              protocol_id=storage.digest(data.PROTO))
    with study.track(TR,'evaluation',desc,planned_fit=fit['key'],weight='equal_day_holding_review') as trial:
        out=safe_child(RES,'t5','policies',trial.key)
        def build(tmp):
            arr,calendar,scores=inputs(folder,roots)
            market=npz(econ/'values.npz')
            fixed=npz(control/('fixed'+str(k)+'.npz'))
            act={n:npz(fd/'suggestions.npz')['action'] for n,fd in methods.items()}
            report=comparisons(arr,market,fixed,act,calendar)
            report.update(key=trial.key,protocol=protocol,classification=trial.classification)
            storage.write(tmp/'paired.json',report)
            storage.write(tmp/'receipt.json',dict(key=trial.key,files={'paired.json':storage.file_hash(tmp/'paired.json')}))
        storage.publish(out,build)
        validated=assert_payload(out)
        trial.result=dict(key=out.name,files=validated['files'])
        print('SCORED',k,trial.key,flush=True)
    return out

def paths(gbr_workers):
    folder=r1.gate()
    roots={}
    for name in p.NAMES:
        prior=roots.get('mean') if name in ('gam','gam_base','gam_no_t2','gbr') else None
        setup=r1.task_spec(folder,name,prior,speed.verified(name),gbr_workers if name=='gbr' else 1)
        roots[name]=r1.outpath(r1.fit_key(setup))
        check(roots[name].is_dir(),'R1 incomplete: '+name)
    return folder,roots

def run(gbr_workers=4,workers=2):
    folder,roots=paths(gbr_workers)
    signature={name:r1.file_identity(fd) for name,fd in roots.items()}
    bench=engineering.verified('scenario')
    def values(tmp,models):
        arr,calendar,scores=inputs(folder,roots)
        estimate(arr,calendar,scores,bench,tmp)
    econ=produce('scenarios',dict(base=signature,engineering=bench),values,folder.name)
    control_bench=engineering.verified('A')
    def fixed_method(tmp,models):
        arr,calendar,scores=inputs(folder,roots)
        market=npz(econ/'values.npz')
        for k in GRIDS:
            result,hist=fixed_grid(arr,calendar,market,k,control_bench)
            np.savez(tmp/('fixed'+str(k)+'.npz'),**result)
            storage.write(tmp/('selection'+str(k)+'.json'),hist)
    control=produce('A',dict(econ=r1.file_identity(econ),engineering=control_bench),fixed_method,folder.name)
    if JobMeter().snapshot()['system_available_physical_bytes']<2550*2**20:
        workers=1
    for k in GRIDS:
        kinds=['B','C']+(['C_reachable'] if k==5 else [])
        methods={}
        if workers==1:
            for kind in kinds:
                methods[kind]=downstream(folder,roots,econ,control,k,kind)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs={pool.submit(downstream,folder,roots,econ,control,k,kind):kind for kind in kinds}
                for job in as_completed(jobs):
                    methods[jobs[job]]=job.result()
        score(folder,roots,econ,control,methods,k)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gbr-workers',type=int,choices=[1,2,3,4],default=4)
    parser.add_argument('--workers',type=int,choices=[1,2],default=2)
    cfg=parser.parse_args()
    run(cfg.gbr_workers,cfg.workers)
