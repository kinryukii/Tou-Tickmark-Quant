"""Single publication and zero-write verification path for the two parts of the T3 review."""
import hashlib
import json
from types import SimpleNamespace

from . import (storage,study,t3_signal_study as parent,t3_signal_guide as guide,
      t3_signal_tables as tabs,t3_signal_holdings as holdings,t3_signal_archive as archive,
      t3_signal_lags as lag,t3_long_inputs as li,t3_long_report as original,t3_long_fund_tables as fund)
from .layout import safe_child
from .resources import JobMeter

POLICY=dict(target='T3',cutoff_exclusive=li.END,period='previously exposed historical development, no independent test',
     tag='post-estimation explanation; no new fitting, model selection, sizing or accounts',
     claim='retain all eligible and unscored methods, including zeros and unknowns; no correction across studies',
     grouping='within group and target, include first pick spread, calibration, distribution, support and separate cost assumptions',
     support='state one-sided original bounds separately from reconstructed two-sided bounds, 120 pairs, 30 changes, 2 x 40 days for labels',
     totals='equal weight per supported group for distribution summaries, overlapping stocks are not independent')
COMMON=(parent,guide,tabs,holdings,archive,lag,li,original,fund,guide.base,guide.words)


def source(ctx,part,modules,*,prior=None):
    jobs={}
    for arm in parent.PARTS:
        if part=='daily' and arm.startswith('minute-'):
            continue
        jobs[arm]=parent.design(ctx,arm)
    jobs[holdings.PART]=holdings.design(ctx)
    for scope in parent.SCOPES:
        jobs['lag-'+scope]=lag.design(ctx,scope)
    refs={}
    for job in jobs.values():
        job.summary=parent.verify(job)
        for fit,sig in job.spec['fit_identity'].items():
            if refs.setdefault(fit,sig)!=sig:
                raise ValueError('Conflicting fit receipt')
    steps={k:dict(key=v.uid,proof=storage.digest(v.summary),groups=len(v.mapping)) for k,v in jobs.items()}
    policy=dict(POLICY,design=li.NAME+'-'+parent.NAME+'-'+part,upstream=ctx.versions,
               gate=parent.plan.GATE,inputs=steps,prior=prior)
    files=dict.fromkeys([__file__,*[v.__file__ for v in COMMON],*modules])
    spec=dict(protocol=policy,protocol_id=storage.digest(policy),fit_identity=refs,
              source=steps,input=storage.digest(ctx.b),early=ctx.early,code=[storage.file_hash(v) for v in files])
    uid=storage.digest(dict(stage='evaluation',spec=spec))
    root=li.path(ctx.layout,'analysis',parent.NAME,part,uid)
    return SimpleNamespace(ctx=ctx,jobs=jobs,spec=spec,part=part,uid=uid,root=root)


def require(obj):
    m=storage.read(safe_child(obj.root,'receipt.json'))
    if (m['report']!=obj.uid or storage.digest(m['protocol'])!=storage.digest(obj.spec)
          or set(p.name for p in obj.root.iterdir())!=set(m['files'])|{'receipt.json'}
          or any(storage.file_hash(safe_child(obj.root,k))!=v for k,v in m['files'].items())):
        raise ValueError('Invalid signed report')
    return storage.digest(m)


def describe(obj,groups):
    if len(groups)!=43 or any(len(g['groups'])!=1 for g in groups.values()):
        raise ValueError('Incomplete universe')
    return dict(evaluation=obj.uid,part=obj.part,classification='exploratory_development',formal_test=False,account=False,
        cutoff_exclusive=li.END,calendar=obj.jobs['daily-sector'].spec['protocol']['calendar'],
        protocol_id=obj.spec['protocol_id'],versions=obj.ctx.versions,studies=obj.spec['source'],
        cohorts={n:z['groups'][0]['kind'] for n,z in groups.items()},
        rows={a:sum(len(z[a]) for z in groups.values()) for a in tabs.DEFINITIONS},
        reproduction=dict(technology=sum(z.get('lag_replay',0) for z in groups.values()),
          minute=sum(z['replay'] for z in groups.values()),gap=max(z['gap'] for z in groups.values())))


def publish(obj,render,verify):
    meter=JobMeter()
    before=storage.tree_bytes(obj.root)
    spec=obj.spec
    with study.track(li.scope(obj.ctx.layout),'evaluation',spec,planned_fit=next(iter(spec['fit_identity']))) as trial:
        li.record(trial)
        if trial.key!=obj.uid or trial.classification!='exploratory_development':
            raise ValueError('Wrong registered development summary')
        print('inputs',obj.part,len(obj.jobs),'registered',obj.uid,flush=True)
        groups=archive.assemble(obj.jobs)
        summary=describe(obj,groups)
        files=render(obj,groups,summary)
        files['index.json']=storage.encode(summary)
        checks={name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
        files['receipt.json']=storage.encode(dict(report=obj.uid,protocol=spec,files=checks))
        def save(tmp):
            for name,payload in files.items():
                safe_child(tmp,name).write_bytes(payload)
        if not verify:
            storage.publish(obj.root,save)
        original.check_files(obj.root,files)
        trial.result=dict(evaluation=obj.uid,part=obj.part,metrics=storage.digest(summary),files=len(files),
            protocol_id=spec['protocol_id'],classification=trial.classification,new_fits=0,new_oof=0,
            new_bytes=storage.tree_bytes(obj.root)-before,resources=meter.snapshot(),folder=str(obj.root))
        if verify and trial.result['new_bytes']:
            raise ValueError('Extra artifact in verification')
        print(json.dumps(trial.result,ensure_ascii=False),flush=True)
        return trial.result
