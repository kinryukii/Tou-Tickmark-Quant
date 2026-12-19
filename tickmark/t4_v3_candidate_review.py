"""Use the training-time empty-teacher adapter when verifying an empty candidate cohort."""
from contextlib import contextmanager
from . import t4_v3_archived as core,t4_v3_pressure as pressure
from .t4_research_ten_hooks import temporary

@contextmanager
def adapted():
    original=core.reference
    def reference(bk,group,settings):
        with pressure.empty_parent(bk,group):
            return original(bk,group,settings)
    with temporary(core,'reference',reference),temporary(core,'CODE',list(dict.fromkeys([
        *core.CODE,'t4_v3_pressure','t4_v3_candidate_review']))):
        yield

def run(requested):
    # Keep the exact signed evaluation program for non-empty releases. All checks,
    # including the shape, original teacher identity and order counts, stay in core.
    meter=core.v.JobMeter()
    pressure.headroom(meter,1590)
    common=core.bank.Shared()
    pending=core.ready(common,requested)
    empty=[]
    regular=[]
    for label,k in pending:
        task=label+'/'+k
        if k=='candidates' and core.disk.complete(label,k).get('reason')=='no eligible data':
            empty.append(task)
        else:
            regular.append(task)
    del common
    if empty:
        with adapted():
            core.run(empty)
    if regular:
        core.run(regular)
    if not pending:
        core.w.emit('no_pending_review',mode='classic')

if __name__=='__main__':
    import sys
    run(sys.argv[1:])
