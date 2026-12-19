"""Fixed-fold checks and profiling for the opening-clock resource budget. No application by default."""
from argparse import ArgumentParser
from contextlib import contextmanager,ExitStack
import cProfile,importlib,pstats
from pathlib import Path
from tempfile import TemporaryDirectory
from threadpoolctl import threadpool_limits
from . import (storage,study,t4_tech_runtime_fold as fold,t4_tech_runtime_scope as scope,
               t4_tech_open_bank as opened,t4_tech_train as train,t4_tech_views as view,
               t4_tech_runtime as ops,t4_wide as w,t4_wide_run as run,t4_wide_bank as bank)
from .resources import JobMeter

BUDGET=tuple(range(18,28))
CODE=('t4_tech_compute',*fold.CODE,'t4_tech_open_bank','t4_tech_views','t4_sector_models',
      't4_research_models','t4_research_fast_fit','t4_research_fast_predict','t4_wide_accel')
RULE=dict(fold.RULE,stage='compute budget: measure an identical mature full fold without changing selection',
          exclusion='cProfile traces are diagnostic only. Resource comparisons use independent non-profiled trials.',
          scope='Only a completed source and the rolling block that includes the short session of 2024-11-29. No evaluation metrics.',
          policy='Change one component at a time, retain failed evidence. Compare both CPU and wall and process memory, never substitute a smaller workload.')


def module_name(step):
    if step not in BUDGET:
        raise ValueError('Outside this resource budget')
    return 't4_tech_geometry' if step==18 else 't4_tech_r'+str(step)


def components(steps,phase):
    if list(steps)!=sorted(set(steps)):
        raise ValueError('Duplicate or unordered step')
    found={}
    for i in steps:
        lib=importlib.import_module('.'+module_name(i),__package__)
        if phase not in lib.PHASES:
            raise ValueError('Outside the chosen method')
        found[i]=lib
    return found


@contextmanager
def apply(parts):
    with ExitStack() as stack:
        for lib in parts.values():
            stack.enter_context(lib.enabled(True))
        yield


def design(template,subject,method,parts,profiled,keys):
    modules=[module_name(i) for i in parts]
    return dict(protocol=RULE,subject=subject,method=method,diagnostic=profiled,
                input=dict(template['input'],keys=keys),operations={str(i):lib.PURPOSE for i,lib in parts.items()},
                code=w.pipeline._implementation(*CODE,*modules))


@contextmanager
def source(keys,subject,method,meter):
    index,profile,serial,receipt=keys
    policy=scope.roster(*keys)
    with ExitStack() as stack:
        if subject in opened.UNIVERSES:
            binding=storage.read(view.index_location(index)/'spec.json')['input']['binding']
            _,conf=train.sampled.certify(binding,profile)
            io=train.speed.verify(binding,profile,serial)
            _,ref,_=stack.enter_context(opened.provider(binding,subject))
            sector=opened.PARENT
            stack.enter_context(train.sampled.apply(conf,method))
            stack.enter_context(ops.enabled(policy['choices'],method))
        else:
            stack.enter_context(scope.resource(*keys,subject,method))
            _,ref,conf,io=stack.enter_context(train.model_scope(index,profile,serial,subject))
            sector=subject
            stack.enter_context(train.sampled.apply(conf,method))
        stack.enter_context(train.binary.enable(io,method))
        if max(ref.days)>=w.END or ref.first_minute!=29:
            raise ValueError('Unexpected input clock')
        bk=bank.Bank(ref,sector)
        module=run.family_module(train.TABLE[method][0])
        engine=run.Engine(bk,run.design(module,method,ref,False),module,meter)
        template,meta,outputs=fold.define(engine,policy,'after')
        yield template,engine,meta,outputs


def costs(tracer):
    stats=pstats.Stats(tracer)
    def one(key,m):
        path,line,name=key
        return dict(file=Path(path).name,line=line,name=name[:128],calls=m[1],own=m[2],cumulative=m[3])
    raw=list(stats.stats.items())
    keep=dict(sorted(raw,key=lambda t:t[1][3],reverse=True)[:60])
    keep.update(sorted(raw,key=lambda t:t[1][2],reverse=True)[:30])
    return [one(k,v) for k,v in keep.items()]


def measure(keys,subject,method,steps,profiled=False):
    if method not in train.group.FAMILIES:
        raise ValueError('Expected a registered full fit')
    meter=JobMeter()
    parts=components(steps,method)
    with threadpool_limits(limits=1),source(keys,subject,method,meter) as (template,engine,meta,outputs):
        spec=design(template,subject,method,parts,profiled,keys)
        with (study.track(w.scope(),'fit',spec) as trial,apply(parts),
              TemporaryDirectory(dir=w.path('training','progress'),prefix='.t4-measure-') as where):
            w.emit('cost_check',attempt=trial.attempt,steps=steps,subject=subject,method=method,origin=engine.name,
                   archive=meta['models'],profiled=profiled)
            engine.guard()
            if profiled:
                with cProfile.Profile() as profiler:
                    result=fold.perform(engine,meta,outputs,trial,where)
                result['costs']=costs(profiler)
            else:
                result=fold.perform(engine,meta,outputs,trial,where)
            trial.result=result
            w.emit('cost_evidence',attempt=trial.attempt,steps=steps,subject=subject,method=method,rows=result['rows'],
                fits=result['new_fits'],proof=result['proof']['hash'][:12],seconds=result['wall'],cpu=result['cpu'],
                fit_s=result['training_s'],forward_s=result['prediction_s'],
                peak=result['resources']['process_peak_working_set_bytes']/2**20,
                commit=result['resources']['job_peak_commit_bytes']/2**20)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('keys',nargs=4)
    p.add_argument('subject')
    p.add_argument('method',choices=train.group.FAMILIES)
    p.add_argument('--steps',type=int,nargs='+',choices=BUDGET,default=[])
    p.add_argument('--profile',action='store_true')
    args=p.parse_args()
    measure(args.keys,args.subject,args.method,args.steps,args.profile)
