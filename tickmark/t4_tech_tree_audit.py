"""Run the native and reference T4 tree builders on every identical training shard, outside timing evidence."""
from argparse import ArgumentParser
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from threadpoolctl import threadpool_limits
from . import study,t4_tech_compute as compute,t4_wide as w,t4_tech_runtime_fold as fold,t4_tech_r20 as native
from .resources import JobMeter


def prepare():
    from .t4_research_ten_hooks import temporary
    if native.accel.storage.file_hash(native.SOURCE)!=native.SOURCE_HASH:
        raise ValueError('Revalidate the kernel source')
    with temporary(native.accel,'SOURCE',native.SOURCE):
        native.accel.compile_if_needed()
    native.load()


def verify(keys,subject,phase):
    if phase not in native.PHASES:
        raise ValueError('Expected a tree method')
    parts=compute.components([19,20],phase)
    meter=JobMeter()
    with threadpool_limits(limits=1),compute.source(keys,subject,phase,meter) as (template,engine,meta,outputs):
        contract=compute.design(template,subject,phase,parts,True,keys)
        contract['protocol']=dict(compute.RULE,stage='numerical identity audit of every T4 ExtraTree on one complete fold',
                proof='Serialize the candidate model and compare every branch, threshold, count, impurity and value to the installed reference. Compare all full saved predictions.')
        contract['code'].update(w.pipeline._implementation('t4_tech_tree_audit'))
        with (study.track(w.scope(),'fit',contract) as trial,ExitStack() as stack,
              TemporaryDirectory(dir=w.path('training','progress'),prefix='.t4-tree-audit-') as where):
            stack.enter_context(parts[19].enabled(True))
            details=stack.enter_context(native.enabled(True,audit=True))
            w.emit('tree_audit',attempt=trial.attempt,subject=subject,method=phase)
            result=fold.perform(engine,meta,outputs,trial,where)
            if details['fallback'] or details['trees']<=0 or details['nodes']<details['trees']:
                raise ValueError('Incomplete audit coverage')
            trial.result=dict(result,audit=details)
            w.emit('tree_proof',attempt=trial.attempt,measure=False,rows=result['rows'],
                   values=result['proof']['values'],proof=result['proof']['hash'],**details)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('keys',nargs=4)
    p.add_argument('subject')
    p.add_argument('method',choices=native.PHASES)
    a=p.parse_args()
    prepare()
    verify(a.keys,a.subject,a.method)
