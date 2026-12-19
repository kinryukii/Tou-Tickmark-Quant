"""Extend the existing T3 industry controls backwards on their own unchanged forward grid."""
import json
import platform
import shutil
import time

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
from threadpoolctl import threadpool_limits

from . import (storage,study,t3_long_inputs as li,t3_sector_estimators as models,
               t3_sector_train as training,t3_sector_plan as plan)
from .layout import safe_child
from .resources import JobMeter


def grid(calendar):
    """Original boundaries preserved. Include unsupported folds as explicit unscored rows."""
    days=sorted(calendar)
    if not days or days[-1]>=li.END or not all(d==calendar[d][:10] for d in days):
        raise ValueError('Invalid development calendar')
    orig=next((i for i,d in enumerate(days) if d>=plan.OUTER),len(days))
    return list(range(orig%plan.BLOCK,len(days),plan.BLOCK))


def design(layout,b):
    folder,meta=li.verified(layout,b)
    dates=sorted(meta['calendar'])
    starts=grid(meta['calendar'])
    protocol=dict(plan.RULES,design=li.NAME+'-sector-controls',first_outer=dates[starts[0]],
            original_anchor=plan.OUTER,validations=[dates[i] for i in starts],
            reference='same-fold equal EN8/tree8 plus RS20; grade only paired eligible dates',
            scope='exploratory known development history; original parent classifications; no formal holdout')
    spec=dict(protocol=protocol,source=storage.digest(b),panel=meta['sha256'],data=meta['version'],
              code=[storage.file_hash(m) for m in (plan.__file__,models.__file__,training.__file__,__file__)],
              libraries=[platform.python_version(),np.__version__,sklearn.__version__,joblib.__version__,pa.__version__])
    key=storage.digest(dict(stage='fit',spec=spec))
    roots={r:li.path(layout,r,'baseline',key) for r in ('training','results')}
    return key,spec,folder,meta,roots


def run(layout,b,verify=False):
    key,spec,folder,meta,roots=design(layout,b)
    meter=JobMeter()
    with study.track(li.scope(layout),'fit',spec) as trial, threadpool_limits(limits=1):
        if trial.key!=key:
            raise ValueError('Wrong control design')
        li.record(trial)
        panel=models.Panel(pq.read_table(folder/'panel.parquet',use_threads=False),meta)
        panel.version=meta['version']
        starts=grid(meta['calendar'])
        order=[starts[-1],*starts[:-1],len(panel.days)]
        folds={}
        created=predicted=0
        before={r:storage.tree_bytes(p) for r,p in roots.items()}
        for i,start in enumerate(order):
            t=time.perf_counter()
            rec,n,p=training.checkpoint(panel,start,roots,key,verify=verify)
            folds[start]=rec
            created+=n
            predicted+=p
            if i==0 and n:
                snap=meter.snapshot()
                per=sum(storage.tree_bytes(safe_child(root,rec['window'])) for root in roots.values())
                free=shutil.disk_usage(roots['training']).free
                probe=dict(measure=snap,threads=1,concurrent_folds=1,window=rec['window'],
                           projected_seconds=round((time.perf_counter()-t)*len(order),2),
                           estimated_bytes=per*len(order),disk_free=free)
                storage.publish(roots['training']/'probe',lambda f:storage.write(f/'budget.json',probe))
                print('probe',json.dumps(probe),flush=True)
                if (free<2*probe['estimated_bytes'] or snap['system_available_physical_bytes']<
                        (snap['job_peak_commit_bytes'] or snap['process_peak_working_set_bytes'])):
                    raise RuntimeError('Insufficient control fit resources')
            if (i+1)%12==0 and not verify:
                print('controls',i+1,len(order),created,predicted,round(meter.snapshot()['elapsed_s'],1),flush=True)
        manifest=dict(fit=key,input=spec['source'],version=meta['version'],spec=spec,
                      folds=[folds[s] for s in sorted(folds)],rows=sum(r.get('rows',0) for r in folds.values()),
                      regressors=sum(r['regressors'] for r in folds.values()))
        def finish(dest):
            storage.write(dest/'fit.json',manifest)
            storage.write(dest/'identity.json',dict(digest=storage.digest(manifest)))
        if not verify:
            storage.publish(roots['training']/'summary',finish)
        if storage.digest(training.verified_manifest(roots,key))!=storage.digest(manifest):
            raise ValueError('Control manifest/checkpoint mismatch')
        after={r:storage.tree_bytes(p) for r,p in roots.items()}
        trial.result=dict(fit=key,manifest=storage.digest(manifest),rows=manifest['rows'],
                          outer_folds=len(starts),regressors=manifest['regressors'],new_fits=created,
                          new_oof=predicted,new_bytes=sum(after.values())-sum(before.values()),
                          bytes=after,resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
