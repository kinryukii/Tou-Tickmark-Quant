"""T4 technology refit CLI. One process per immutable theme and model family."""
from argparse import ArgumentParser
from contextlib import nullcontext
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from . import (storage,study,t4_tech_inputs as groups,t4_tech_scope as tech,t4_wide as w,
               t4_wide_bank as b,t4_wide_run as run,t4_wide_final as final,t4_wide_five as five,
               t4_wide_accel as accel,t4_wide_book as book,t4_wide_stats as stats)
from .resources import JobMeter
from .t4_sector import single_writer
from tools.t4_wide_batch import TABLE

PARENT=groups.PARENT
PHASES=(*book.GROUPS,'terminal','ledger','score')


def validate_projection(view):
    """Compare the indexed projection to the sealed bank across long and short sessions."""
    d=view.meta['day']
    candidates=np.unique(np.r_[0,len(d)//2,len(d)-1,
                         np.flatnonzero(view.meta['width']==b.SHORT)[:2]])
    for side,stress in ((None,None),(0,1),(1,0)):
        fields=(*b.NORMAL,'prices','legacy')
        item=view.load(candidates,fields,side=side,stress=stress)
        peer=view.base.load(view.source_rows[candidates],fields,side=side,stress=stress)
        for field in peer:
            expected=peer[field] if field!='idx' else candidates
            if item[field].dtype!=expected.dtype or not np.array_equal(item[field],expected,
                    equal_nan=expected.dtype.kind in 'fc'):
                raise ValueError('Projection mismatch '+field)
    if len(view.history(int(d[0]))) or not np.array_equal(view.history(view.stop),np.arange(len(d))):
        raise ValueError('Maturity changed at cohort edges')
    return len(candidates)


def prefix(ref,theme):
    """Measure three actual nonempty folds. Resume the exact same chronological chain on full execution."""
    group='intraday'
    meter=JobMeter()
    module=run.family_module(TABLE[group][0])
    spec=run.design(module,group,ref,False)
    with study.track(w.scope(),'fit',spec) as trial,threadpool_limits(limits=1):
        w.emit('registered',attempt=trial.attempt,design=trial.key,group=group,theme=theme)
        view=b.Bank(ref,PARENT)
        check=validate_projection(view)
        engine=run.Engine(view,spec,module,meter)
        measurements=[]
        with single_writer(engine.training):
            for i in range(len(engine.origins)-1):
                before=engine.guard()
                start=perf_counter()
                engine.fold(i)
                if not len(engine.forward) or not len(view.history(engine.origin,30)):
                    continue
                after=engine.guard()
                measurements.append(dict(fold=engine.name,rows=len(engine.forward),seconds=round(perf_counter()-start,3),
                     read=after['io_read_bytes']-before['io_read_bytes'],written=after['io_write_bytes']-before['io_write_bytes'],
                     working_peak=after['process_peak_working_set_bytes'],commit_peak=after['job_peak_commit_bytes']))
                if len(measurements)>=3:
                    break
        count=engine.counts
        if len(measurements)!=3 or not count['has_fit']:
            raise ValueError('No measurable T4 pilot')
        trial.result=dict(fit=trial.key,phase='prefix only, not a complete chain',theme=theme,folds=measurements,
                          compared_rows=check,resources=engine.guard(),new_fits=count['new_fits'],
                          new_bytes=count['training_bytes']+count['result_bytes'],counts=dict(count))
        w.emit('measured',attempt=trial.attempt,**trial.result)


def execute(key,theme,phase):
    choices=[]
    if phase in ('terminal','denseforest'):
        m,_=groups.verify(key)
        _,allowed=five.verify(m['tape'],m['profile'])
        choices=[k for k in allowed if (phase=='terminal')==(k==1)]
        if choices!=([1] if phase=='terminal' else [2,3,4,5]):
            raise ValueError('Unverified T4 speed configuration')
    with tech.scoped(key,theme) as (tape,ref,shared):
        w.emit('theme',theme=theme,phase=phase,binding=key,optimizations=choices)
        if phase=='prefix':
            return prefix(ref,theme)
        if phase in ('ledger','score'):
            cat=book.catalog(tape,False)
            if cat.key==shared['ledger'] or set(cat.fits.values()) & set(shared['parent_fits'].values()):
                raise ValueError('Parent collision')
            return (book if phase=='ledger' else stats).execute(cat,[PARENT])
        with (accel.enabled(choices) if choices else nullcontext()):
            if phase=='terminal':
                return final.execute(tape,[PARENT],False)
            if phase not in book.GROUPS:
                raise ValueError('Unknown T4 family')
            return run.execute(tape,TABLE[phase][0],phase,[PARENT],False)


def main():
    p=ArgumentParser()
    p.add_argument('binding')
    p.add_argument('theme',choices=groups.THEMES)
    p.add_argument('phase',choices=(*PHASES,'prefix'))
    a=p.parse_args()
    execute(a.binding,a.theme,a.phase)


if __name__=='__main__':
    main()
