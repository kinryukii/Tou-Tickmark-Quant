"""Development-only OOF evaluation of T4.1 and T4.2. No open account, holdings or execution routes."""
from argparse import ArgumentParser
from contextlib import ExitStack,closing
from time import perf_counter
from threadpoolctl import threadpool_limits
import gc,json,os,sqlite3
import numpy as np
from . import (t4_v3 as v,study,storage,t4_wide as w,t4_v3_preapproval as pre,t4_v3_size as size,
    t4_v3_store as disk,t4_v3_released as release,t4_v3_bank as bank,t4_v3_features as f,
    t4_v3_compare as compare,t4_v3_scoring as score,t4_v3_diagnostics as diag,
    t4_v3_costpaths as cost,t4_v3_paths as paths,t4_v3_evidence as evidence,t4_v3_calibration as cal,
    t4_v3_clockproof as clocks,t4_v3_safeio as safe,t4_v3_pressure as pressure)
from .t4_sector import single_writer
KERNELS=('economicscheck','pairedcheck','resamplecheck','jointcheck','calibrationcheck','evidencecheck',
         'tailcheck','adjustcheck','clockproofcheck','reducecheck')
GROUPS={'batch':(pre.GROUP,release.GROUP),'conditional':(size.GROUP,)}
CODE=list(dict.fromkeys(['t4_v3_review','t4_v3_diagnostics','t4_v3_scoring','t4_v3_compare',
    *pre.CODE,*size.CODE,*('t4_v3_'+k for k in KERNELS),
    *(name for k in KERNELS for name in compare.implementation(k).MODULES)]))

def settings():
    proof={key:compare.verify(key) for key in KERNELS}
    if not all(proof[key]['accepted'] for key in ('economicscheck','pairedcheck','resamplecheck','calibrationcheck','evidencecheck')):
        raise ValueError('Missing required execution proof')
    return proof

def reference(bk,group):
    if group not in (pre.GROUP,release.GROUP,size.GROUP):
        raise ValueError('Unsupported group')
    r=disk.complete(bk.label,group)
    if (not r or r['cutoff']!=w.END or r['source']!=storage.digest(bk.commits) or r['origins']!=len(bk.folds())
            or r['label']!=bk.label or r['group']!=group or not r['head'] or r['sides']!=list(w.SIDES)
            or r['sizes']!=list(f.SIZES if group==size.GROUP else v.SHARES)):
        raise ValueError('Missing or changed training release')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        x=db.execute("""select d.spec,a.result from attempts a join designs d on d.id=a.design_id
          where d.stage='fit' and a.status='completed' and d.id=? and json_extract(d.spec,'$.protocol.target')='T4'
          and json_extract(d.spec,'$.protocol.design')=? and json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
          and json_extract(d.spec,'$.protocol.cohort')=? and json_extract(d.spec,'$.protocol.family')=?
          and json_extract(a.result,'$.complete')=1 and json_extract(a.result,'$.key')=d.id
          and json_extract(a.result,'$.rows')=? and json_extract(a.result,'$.fits')=? order by a.id limit 1""",
          (r['design'],v.NAME,w.END,bk.label,group,r['rows'],r['fits'])).fetchone()
    if x is None:
        raise ValueError('Cannot evaluate unregistered output')
    spec,result=map(json.loads,x)
    if (storage.digest(dict(stage='fit',spec=spec))!=r['design'] or spec['plan']!=storage.digest(v.plan())
        or spec['protocol']['source']!=r['source'] or spec['protocol']['range']!=[bk.day0,bk.stop]
        or spec['code']!=w.pipeline._implementation(*spec['code'])):
        raise ValueError('Changed fit or code')
    return r,spec,result

def assessment(bk,mode,refs,proof):
    parent,fit,original=refs[0]
    g=v.register('Frozen development-only T4 order evidence',CODE,mode=mode,cohort=bk.label,
        releases=[x[0] for x in refs],checks=proof,coverage=score.SCOPE,estimation=score.INFERENCE,
        stability=score.STABILITY,eligibility='Unselected candidate pool ranks 1..150 plus ETF, open+29 or later. All forward origins, no terminal or warm-up outcome. No accounting. Keep industry and constituent intersections separate.',
        outcome='Actual authorized parent share weights with common close, 5-bar child evidence, immediate and fixed ten-minute single parent. Missing proof is unavailable. Report third cost scenario separately.',
        reporting='For T4.1, per-head paired error by order and date, predicted and realized signed costs, fill, waits, 3-class Brier, q95 coverage and excess. T4.2 within-suite requires all compared arms on a day and order. Direct membership uses the first released child in the normal scenario. Fixed control rows marked other. No later decisions used as predictors.',
        arms='batch unique plans x five policies including fixed schedules, F12 and F13. Conditional includes all 28 methods plus deadline and exact prior capacity. Matched historical ablations kept in their own families.',
        gate=score.RULE,exploratory=True)
    g.update(fit_identity=parent['design'],protocol_id=storage.digest(fit['protocol']),fit_attempt=original['attempt'])
    return g

def eligible(bk):
    if not bk.n:
        return np.empty(0,'i8')
    ids=bk.dates(bk.folds()[0],bk.stop)
    return ids[bk.meta['rank'][ids]<=150]

def build_panels(mode,calendar,days,fast):
    panels={}
    labels={}
    for qty in v.SHARES:
        if mode=='batch':
            names=[cost.POLICIES[j]+'.'+paths.PLANS[int(np.flatnonzero(paths.ORDER==idx)[0])][1]
                   for idx in np.flatnonzero(paths.PARENTS==qty) for j in range(len(cost.POLICIES))]
        else:
            names=[*size.learn.ARMS,'fixed.deadline','fixed.capacity']
        if len(set(names))!=len(names):
            raise ValueError('Duplicate timing labels')
        labels[str(qty)]=names
        for side in range(2):
            panels[qty,side]=score.Panel(calendar,days,len(names),fast)
    return panels,labels

def validate_oof(bk,record,ids):
    for name in ('row','day','rank','width'):
        if not np.array_equal(record[name],bk.meta[name][ids]):
            raise ValueError('Misaligned decision input '+name)

def batch_fold(bk,src,ids,ix,teacher,saved,report,panels):
    # Fold inputs may be split for reconstruction but each date is summarized exactly once.
    days=bk.meta['day'][ids[ix]].astype('i4')
    dates,inv,count=np.unique(days,return_inverse=True,return_counts=True)
    acc=np.zeros((len(dates),*diag.TERMS,cal.M))
    targets=np.empty((len(ix),*diag.TERMS,10))
    for i in range(0,len(ix),48):
        z=slice(i,i+48)
        use=ix[z]
        b=src.block(bk,ids[use])
        oof={k:x[use] for k,x in teacher.items()}
        # Recover the actual locked forecast, never refit or use a post-period residual.
        pred,risk=pre.phase.prediction(saved,use)
        if (pred.shape!=targets[z].shape or risk.shape!=pred.shape[:-1] or
            not np.array_equal(np.isfinite(pred[...,0]),np.broadcast_to(saved['ready'].all(axis=-1),pred.shape[:-1]))):
            raise ValueError('Changed readiness')
        hits=set()
        for j,t,side,y in cost.observed(src,bk,b,oof):
            targets[z,:,j,t,side]=y
            hits.add((j,t,side))
        if len(hits)!=int(np.prod(diag.TERMS[1:])):
            raise ValueError('Incomplete T4.1 observed paths')
        acc+=cal.contributions(inv.ravel()[z],pred,targets[z],risk,len(dates))
    report.add(dates,count,acc)
    for q in v.SHARES:
        which=np.flatnonzero(paths.PARENTS==q)
        first=int(which[0])
        if paths.UNIQUE[first][1]!=(q,):
            raise ValueError('Unexpected immediate parent')
        for side in range(2):
            slate=np.take(targets[:,:,:,:,side],which,axis=1).reshape(len(ix),-1,3,10)
            baseline=targets[:,first,:2,:,side]
            reason=teacher['reason'][ix,:,side,0,:,0][:,:,which].transpose(0,2,1)
            flags=np.full((len(ix),len(which),len(cost.POLICIES)),4,'u1')
            flags[:,:,len(cost.FIXED):]=np.where(reason==0,3,reason)
            panels[q,side].add(days,slate,baseline,flags.reshape(len(ix),-1))

def size_fold(bk,src,ids,ix,saved,panels,proof):
    day=bk.meta['day'][ids[ix]].astype('i4')
    # The same previous-20-day capacity controls as used during fitting.
    raw=bk.raw(ids[ix])
    width=bk.meta['width'][ids[ix]]
    schedules=np.zeros((len(ix),len(f.SIZES)),'i2')
    for i in range(0,len(ix),64):
        sl=slice(i,i+64)
        schedules[sl]=src.block(bk,ids[ix[sl]]).schedule[:,:,0]
    for q in v.SHARES:
        qi=f.SIZES.index(q)
        control=np.column_stack((np.zeros(len(width),'i2'),np.full(len(width),10,'i2'),width-1,schedules[:,qi])).astype('i2')
        for side in range(2):
            a=saved['start'][ix,qi,side]
            why=saved['reason'][ix,qi,side]
            if (why>2).any() or (a<0).any():
                raise ValueError('Invalid saved launch')
            slots=np.column_stack((a,control))
            y=clocks.replay(raw,width,slots,q,side,proof['clockproofcheck']['accepted'])
            flags=np.full((len(ix),a.shape[1]+2),4,'u1')
            flags[:,:-2]=np.where(why==0,3,why)
            panels[q,side].add(day,np.concatenate((y[:,:-4],y[:,-2:]),axis=1),y[:,-4:-2],flags)

def write_panels(root,panels,proof,meter):
    for (qty,side),slate in panels.items():
        pressure.headroom(meter,1080)
        columns=slate.finish(proof,meter)
        dst=root/('orders-'+str(qty)+'-'+w.SIDES[side]+'.npz')
        np.savez_compressed(dst,**columns)
        with np.load(dst,allow_pickle=False) as data:
            if set(data.files)!=set(columns) or any(not np.array_equal(data[name],x,equal_nan=True) for name,x in columns.items()):
                raise ValueError('Cannot round-trip order evidence')

def evaluate(common,mode,label,proof,meter,trial,refs,bk,where,progress):
    ids=eligible(bk)
    years=np.asarray([int(d[:4]) for d in common.m.days],dtype='i4')
    days=bk.meta['day'][ids].astype('i4',copy=False)
    n=len(ids)
    panels,names=build_panels(mode,years,days,proof['reducecheck']['accepted'])
    diagnostic=diag.Report(years) if mode=='batch' else None
    reader=evidence.Windows(common)
    pos=0
    with ExitStack() as stack:
        parents=[stack.enter_context(disk.open_release(label,x[0]['group'])) for x in refs]
        for chain,ref in zip(parents,refs,strict=True):
            if chain.check_head()!=ref[0]:
                raise ValueError('Changed model reference')
            if mode!='batch' or chain is parents[1]:size.check(bk,chain)
        saved=parents[0]
        if mode=='batch':
            pre.verify(bk,saved,parents[1])
            if refs[0][0]['teacher']!=refs[1][0]['head'] or refs[0][1]['protocol']['teacher']!=[parents[1].key,parents[1].last]:
                raise ValueError('Changed release parent')
        for j,item in enumerate(saved.items):
            if item['terminal']:
                if j!=len(saved.items)-1 or item['oof'] is not None:
                    raise ValueError('No terminal evaluation')
                break
            row=bk.dates(item['origin'],item['stop'])
            if not len(row):continue
            record=saved.output(item['name'])
            validate_oof(bk,record,row)
            ix=np.flatnonzero(bk.meta['rank'][row]<=150)
            if not np.array_equal(row[ix],ids[pos:pos+len(ix)]):
                raise ValueError('Unexposed or mismatched order')
            if not len(ix):continue
            pos+=len(ix)
            pressure.headroom(meter,950)
            w.guard(meter)
            if mode=='batch':
                teacher=parents[1].output(item['name'])
                validate_oof(bk,teacher,row)
                batch_fold(bk,reader,row,ix,teacher,record,diagnostic,panels)
            else:
                size_fold(bk,reader,row,ix,record,panels,proof)
            if j%8==0:progress('evidence',pos,n)
        if pos!=n:
            raise ValueError('Unfinished evidence')
    progress('date_blocks',n,n)
    if diagnostic is not None:
        if diagnostic.n!=n:raise ValueError('Missing pre-approval rows')
        summary=diagnostic.close()
        np.savez_compressed(where/'forecast.npz',**summary)
        with np.load(where/'forecast.npz',allow_pickle=False) as saved:
            if int(saved['yearly_rows'].sum())!=n or not np.array_equal(saved['raw'],summary['raw']):
                raise ValueError('Corrupt diagnostic summary')
    write_panels(where,panels,proof,meter)
    w.seal(where,trial.key,fit=refs[0][0]['design'],cohort=label,mode=mode,eligible=n,forward=refs[0][0]['rows'],
           names=names,plans=paths.UNIQUE,aliases=paths.ORDER.tolist(),sides=w.SIDES,policies=cost.POLICIES,
           date_count=len(np.unique(days)),metrics=cost.METRICS,flags=score.FLAGS,coordinates=score.paired.COORDS,
           thresholds=score.RULE,calendar=common.key,classification=trial.classification,adjusted_grades='pending full comparison universe')

def path(mode,label):
    return v.path('results','assessment',mode,label)

def run(labels,mode):
    meter=v.JobMeter()
    pressure.headroom(meter,1680)
    common=bank.Shared()
    proof=settings()
    candidates=[label for label in common.names if label!='per_security' and
                all(disk.complete(label,k) for k in GROUPS[mode])]
    todo=labels or sorted(x for x in candidates if not (path(mode,x)/'manifest.json').is_file())
    if not todo or len(set(todo))!=len(todo) or not set(todo)<=set(candidates):
        raise ValueError('Missing verified review input')
    job=v.register('Finite evaluation of sealed T4 development forecasts',CODE,mode=mode,cohorts=todo,settings=proof,
        rule='Execution evidence only. No training, economic selection, account balances, formal test, orders, positions or model changes.')
    job.update(fit_identity={label:[disk.complete(label,g)['design'] for g in GROUPS[mode]] for label in todo},
               protocol_id=storage.digest(job['protocol']))
    mark=v.path('training','progress','review-'+mode+'.json')
    with (single_writer(v.path('training','locks','review-'+mode)),safe.progress() as retries,
          threadpool_limits(limits=1),study.track(w.scope(),'evaluation',job,weight=.5) as task):
        outcomes={}
        def status(phase,done=0,total=0):
            storage.atomic_write(mark,dict(attempt=task.attempt,mode=mode,label=label if phase!='done' else None,
                  pid=os.getpid(),stage=phase,done=done,total=total,seconds=round(perf_counter()-started,3),
                  completed=outcomes,retries=retries,meter=meter.snapshot()))
        for label in todo:
            started=perf_counter()
            status('input')
            bk=bank.Bank(common,label)
            refs=[reference(bk,k) for k in GROUPS[mode]]
            n=refs[0][0]['rows']
            target=path(mode,label)
            spec=assessment(bk,mode,refs,proof)
            with study.track(w.scope(),'evaluation',spec,planned_fit=refs[0][0]['design'],weight=.5) as trial:
                if trial.classification!='exploratory_development':
                    raise ValueError('Expected revised development status')
                if not target.exists():
                    pressure.headroom(meter,1420+(n*len(v.SHARES)*2*30*3*8)//2**20)
                    def build(where):
                        evaluate(common,mode,label,proof,meter,trial,refs,bk,where,status)
                    storage.publish(target,build)
                checked=w.verify(target,trial.key)
                if (checked['cohort']!=label or checked['fit']!=refs[0][0]['design'] or checked['mode']!=mode
                    or checked['eligible']!=len(eligible(bk))):
                    raise ValueError('Wrong evaluation receipt')
                trial.result=dict(key=trial.key,attempt=trial.attempt,cohort=label,mode=mode,rows=n,
                  eligible=checked['eligible'],days=checked['date_count'],elapsed=round(perf_counter()-started,4),
                  peak=meter.snapshot()['job_peak_commit_bytes'],new_fits=0,files=len(checked['files']),
                  digest=storage.file_hash(target/'manifest.json'))
                outcomes[label]=trial.result
                w.emit('development_review',**trial.result)
            del bk
            common.maps.clear()
            gc.collect()
        status('done')
        task.result=dict(new_fits=0,cohorts=outcomes,retries=retries)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=GROUPS)
    p.add_argument('labels',nargs='*')
    a=p.parse_args()
    run(a.labels,a.mode)
