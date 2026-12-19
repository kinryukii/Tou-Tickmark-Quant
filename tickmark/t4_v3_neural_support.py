"""Read the frozen predictor masks to explain empty or low-coverage sequence training."""
from collections import Counter
from types import SimpleNamespace
import sys
import numpy as np
from . import (t4_v3 as v,t4_wide as w,study,storage,t4_v3_bank as bank,t4_v3_store as disk,
               t4_v3_runtime as runtime,t4_v3_classic as core,t4_v3_archived as archived,
               t4_v3_pressure as pressure,t4_wide_four as four)

def audit(label):
    phase='densesequence'
    meter=v.JobMeter()
    pressure.headroom(meter,1480)
    common=bank.Shared()
    cfg=core.optimizers()
    bk=bank.Bank(common,label)
    release=archived.reference(bk,phase,cfg)[0]
    if not bk.n:
        raise ValueError('No candidate sessions')
    spec=v.register('Frozen V3 sequence input support diagnosis',
        ['t4_v3_neural_support','t4_v3_classic','t4_v3_bank','t4_v3_archived','t4_wide_four','t4_v3_runtime'],
        cohort=label,family=phase,source=release['design'],head=release['head'],
        purpose='Count supplied 30-bar anchors and static data coverage at all decision minutes before the last permissible one. Compare with the original active layout and true historical fits. No parameters, outcomes, imputation or changes.')
    counts=Counter()
    with study.track(w.scope(),'fit',spec) as t,runtime.bound(bk,phase),core.active(bk,phase,cfg):
        rule=core.rule(bk,phase)
        engine=SimpleNamespace(rule=rule,bk=bk)
        with disk.open_release(label,phase) as chain:
            chain.validate()
            counts.update(origins=len(chain.items),trained_folds=sum(r['fits']>0 for r in chain.items),
                          committed_fits=sum(r['fits'] for r in chain.items))
        for lo in range(0,bk.n,64):
            w.guard(meter)
            pressure.headroom(meter,960)
            ids=np.arange(lo,min(bk.n,lo+64))
            a=bk.load(ids,fields=('anchor','history','live'))
            end=four.b.deadline(a['width'])
            ix=np.arange(four.b.WIDTH)[None,:]<end[:,None]
            anchors=a['anchor']>=0
            if np.any(anchors&(a['anchor']>np.arange(four.b.WIDTH)-2)):
                raise ValueError('Unreleased input')
            counts.update(days=len(ids),days_with_window=int(anchors.any(axis=1).sum()),
                candidate_minutes=int(ix[::2].sum()),windows=int((ix[::2]&anchors).sum()))
            for side in range(2):
                static=four.b.realtime(four.b.fixed(a,four.b.WIDTH,side))
                ready=np.isfinite(static).all(axis=2)&ix
                ok=ready&np.repeat(anchors,2,axis=0)
                layout=four.layout(engine,ids,side)
                left,right=np.where(ok)
                np.testing.assert_array_equal(left,layout[4])
                np.testing.assert_array_equal(right,layout[5])
                counts.update(static_orders=int(ready.sum()),admitted_orders=int(ok.sum()),
                              day_sides=int(ok.reshape(len(ids),-1).any(axis=1).sum()))
                del layout
        if counts['committed_fits']!=release['fits'] or (not counts['admitted_orders'] and release['fits']):
            raise ValueError('Unexpected fit coverage')
        t.result=dict(attempt=t.attempt,label=label,design=release['design'],new_fits=0,**counts)
        w.emit('sequence_input_audit',**t.result)
if __name__=='__main__':
    for name in sys.argv[1:]:
        audit(name)
