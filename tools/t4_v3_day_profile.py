"""Isolate the residual-fit costs after weighted-threshold acceleration."""
import cProfile
from tickmark import (t4_v3 as v,study,t4_wide as w,t4_v3_percentcheck as check,t4_v3_probe as probe,
                      t4_v3_learning as learn,storage,t4_v3_compare as compare)
from tickmark.t4_research_ten_hooks import temporary
from pathlib import Path
def run():
    receipt=compare.verify('percentcheck')
    spec=v.register('Time breakdown of the two conditional day estimators',
        ['t4_v3_percentcheck','t4_v3_probe',*check.MODULES],source=storage.file_hash(Path(__file__)),
        method=check.design(),receipt=receipt,measure='Same profile support, no economic access')
    with study.track(w.scope(),'fit',spec) as t:
        prof=cProfile.Profile()
        original=learn.nonlinear
        def measure(*args):
            return prof.runcall(original,*args)
        with temporary(learn,'nonlinear',measure):
            result=check.worker(True)
        profile=probe.stats(prof)
        t.result=dict(attempt=t.attempt,new_fits=0,performance=result)
        storage.atomic_write(v.path('training','perf','dayfit-'+str(t.attempt)+'.json'),dict(result=t.result,profile=profile))
        w.emit('profile_conditional',trial=t.attempt,elapsed=result['elapsed'],own=profile['own'][:6])
if __name__=='__main__':
    run()
