"""Evaluation-only supplement to the verified T3 long industry studies. No new fit or production switch."""
import argparse
import gc
import json
import shutil
import time
from types import SimpleNamespace

from threadpoolctl import threadpool_limits

from . import (pipeline,storage,study,t3_long_inputs as li,t3_long_members as members,
          t3_long_runner as runner,t3_signal_math as signal,t3_long_metrics as mt,t3_sector_plan as plan)
from .layout import safe_child
from .resources import JobMeter

NAME='signal-review'
STEPS=('daily','minute','models')
PARTS=tuple(x+'-'+scope for scope in ('sector','themes') for x in STEPS)
SCOPES={'sector':'continuous-report','themes':'historical-report'}


def source(layout,b,early,scope,key):
    path=li.path(layout,'analysis',SCOPES[scope],li.digest_key(key))
    receipt=storage.read(safe_child(path,'receipt.json'))
    spec=receipt['protocol']
    if (storage.digest(dict(stage='evaluation',spec=spec))!=key or receipt['report']!=key
          or spec['input']!=storage.digest(b) or spec['early']!=early
          or spec['protocol']['target']!='T3' or spec['protocol']['cutoff_exclusive']!=li.END
          or spec['calendar'][1]>=li.END or not spec['fit_identity']):
        raise ValueError('Unbound historical report')
    return path,receipt


def scope_names(layout,b,scope):
    if scope=='sector':
        return {k:k for k in ['XLK',*[s for s in plan.ACTIVE if s!='XLK']]}
    metadata=members.verified(layout,b)[1]
    names=metadata['mapping']
    if (len(names)!=36 or set(names.values())!=set(li.PLAN['anchors'])
            or sum(n.startswith('fund_') for n in names)!=27):
        raise ValueError('Incomplete historical ETF membership')
    return {k:names[k] for k in sorted(names,key=lambda x:(x!='semiconductors',x.startswith('fund_'),x))}


def inputs(layout,args):
    b=li.binding(layout,args.cash_supplement,args.industry)
    early=li.digest_key(args.early)
    versions=dict(sector=args.continuous_report,themes=args.history_report)
    return SimpleNamespace(layout=layout,b=b,early=early,versions=versions)


def implementation(task):
    if task=='daily':
        from . import t3_signal_daily as engine
    elif task=='minute':
        from . import t3_signal_clock as engine
    elif task=='models':
        from . import t3_signal_models as engine
    else:
        raise ValueError('Unsupported T3 review')
    return engine


def design(ctx,part):
    if part not in PARTS:
        raise ValueError('Unregistered component')
    task,scope=part.split('-')
    engine=implementation(task)
    key=ctx.versions[scope]
    folder,proof=source(ctx.layout,ctx.b,ctx.early,scope,key)
    mapping=scope_names(ctx.layout,ctx.b,scope)
    protocol=dict(target='T3',design=li.NAME+'-'+NAME+'-'+part,cutoff_exclusive=li.END,
        purpose='requested individual feature and algorithm diagnostics after seeing both T3 studies',
        stage='exploratory, exposed development only. No tuning, orders, independent test or new fit',
        upstream=key,cohorts=mapping,calendar=proof['protocol']['calendar'],method=engine.RULES,
        signal=signal.TEST,periods=li.PLAN,versions=runner.VERSIONS,
        status='current archive only, no live claim, out-of-sample here means forward fold, not unseen test')
    files=dict.fromkeys([__file__,engine.__file__,signal.__file__,runner.__file__,members.__file__,
            li.__file__,*mt.DEPS,*engine.DEPS])
    spec=dict(protocol=protocol,protocol_id=storage.digest(protocol),fit_identity=proof['protocol']['fit_identity'],
         report=storage.digest(proof),code=[storage.file_hash(p) for p in files])
    uid=storage.digest(dict(stage='evaluation',spec=spec))
    root=li.path(ctx.layout,'results',NAME,part,uid)
    return SimpleNamespace(**vars(ctx),part=part,task=task,scope=scope,engine=engine,root=root,
         uid=uid,spec=spec,mapping=mapping,proof=proof,folder=folder)


def bind(job,fit):
    k,roots,record=fit
    if record['fit']!=k or job.spec['fit_identity'].get(k)!=storage.digest(record):
        raise ValueError('Fit not in the verified predecessor '+k)
    return fit


def csv_text(job,name):
    path=safe_child(job.folder,name)
    data=path.read_bytes()
    import hashlib
    if hashlib.sha256(data).hexdigest()!=job.proof['files'][name]:
        raise ValueError('Changed table '+name)
    return data.decode('utf-8-sig')


def checked(job,name):
    folder=safe_child(job.root,name)
    meta=storage.read(safe_child(folder,'receipt.json'))
    payload=safe_child(folder,'metrics.json')
    if meta!=dict(evaluation=job.uid,group=name,sha256=storage.file_hash(payload)):
        raise ValueError('Unbound metrics '+name)
    return meta['sha256']


def verify(job):
    receipt=storage.read(safe_child(job.root,'summary','receipt.json'))
    if (receipt['evaluation']!=job.uid or receipt['spec']!=json_spec(job.spec)
        or set(receipt['groups'])!=set(job.mapping)
        or any(checked(job,n)!=v for n,v in receipt['groups'].items())):
        raise ValueError('Incomplete or incompatible T3 evaluation')
    return receipt


def json_spec(v):
    return json.loads(storage.encode(v))


def publish(job,name,record):
    def build(tmp):
        path=tmp/'metrics.json'
        storage.write(path,record)
        storage.write(tmp/'receipt.json',dict(evaluation=job.uid,group=name,sha256=storage.file_hash(path)))
    directory=safe_child(job.root,name)
    storage.publish(directory,build)
    stamp=checked(job,name)
    if storage.digest(storage.read(directory/'metrics.json'))!=storage.digest(record):
        raise ValueError('Inconsistent replay')
    return stamp


def resource(meter,root):
    v=meter.snapshot()
    peak=max(v['process_peak_working_set_bytes'],v.get('job_peak_commit_bytes') or 0)
    free=shutil.disk_usage(root).free
    return dict(peak=peak,available=v['system_available_physical_bytes'],free=free,io_read=v['io_read_bytes'],
                io_write=v['io_write_bytes'],elapsed=v['elapsed_s'])


def execute(job,verify_only=False):
    meter=JobMeter()
    refs=job.spec['fit_identity']
    start=storage.tree_bytes(job.root)
    with study.track(li.scope(job.layout),'evaluation',job.spec,planned_fit=next(iter(refs))) as trial,threadpool_limits(limits=1):
        li.record(trial)
        if trial.key!=job.uid or trial.classification!='exploratory_development':
            raise ValueError('Incorrect study registration')
        first=not (job.root/'summary').is_dir()
        new=0
        probe=None
        if first and not verify_only:
            base=resource(meter,li.scope(job.layout))
            print('preflight',job.part,base,flush=True)
            if base['available']<768*1024**2 or base['free']<128*1024**2:
                raise RuntimeError('Insufficient headroom for single group')
            pending=[n for n in job.mapping if not (job.root/n).is_dir()]
            if pending:
                stream=job.engine.run(job,pending)
                for name,record in stream:
                    if name not in pending:
                        raise ValueError('Unexpected output group')
                    publish(job,name,record)
                    pending=[n for n in pending if n!=name]
                    new+=1
                    if new==1:
                        probe=resource(meter,li.scope(job.layout))
                        print('representative',name,probe,flush=True)
                        if pending and (probe['available']<probe['peak'] or probe['free']<storage.tree_bytes(job.root/name)*2*len(job.mapping)):
                            raise RuntimeError('Insufficient resources to expand beyond representative')
                    if new%4==0 or not pending:
                        print('completed',new,name,'remaining',len(pending),round(time.monotonic()-clock_start),flush=True)
                    del record
                    gc.collect()
                if pending:
                    raise ValueError('Incomplete groups')
            hashes={k:checked(job,k) for k in job.mapping}
            summary=dict(evaluation=job.uid,spec=job.spec,groups=hashes)
            storage.publish(job.root/'summary',lambda tmp:storage.write(tmp/'receipt.json',summary))
        summary=verify(job)
        trial.result=dict(evaluation=job.uid,part=job.part,groups=len(summary['groups']),
             published=new,new_fits=0,new_oof=0,new_bytes=storage.tree_bytes(job.root)-start,
             manifest=storage.digest(summary),probe=probe,resources=meter.snapshot())
        if verify_only and trial.result['new_bytes']:
            raise ValueError('Write in verification')
        print(json.dumps(trial.result),flush=True)
        return trial.result


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['run','verify'])
    p.add_argument('--part',choices=(*PARTS,'report'),required=True)
    for option in ('cash-supplement','industry','early','continuous-report','history-report'):
        p.add_argument('--'+option,type=li.digest_key,required=True)
    a=p.parse_args(argv)
    ctx=inputs(pipeline.LAYOUT,a)
    if a.part=='report':
        from . import t3_signal_report
        return t3_signal_report.run(ctx,a.action=='verify')
    return execute(design(ctx,a.part),a.action=='verify')


clock_start=time.monotonic()
if __name__=='__main__':
    main()
