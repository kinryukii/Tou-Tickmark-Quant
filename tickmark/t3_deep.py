"""T3 maximum-history industry controls and algorithm waves. Only reference the two existing panels."""
from collections import Counter
import gc
import json
import shutil
import time
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from . import (storage,study,t3_early_market as early,t3_long_inputs as li,t3_long_bank as bank,
               t3_long_runner as runner,t3_long_baseline as base,t3_sector_inputs as inputs,
               t3_sector_plan as plan,t3_sector_train as controls,t3_sector_estimators as models)
from .layout import safe_child
from .resources import JobMeter

NAME='extended'
CONTROL='controls'


def panels(layout,b,evidence):
    old=early.bind(layout,b,evidence)
    first=early.folder(layout,old)
    a=inputs.verified(first,old)
    last,c=li.verified(layout,b)
    if (max(a['calendar'])>=min(c['calendar']) or old['before']!=min(c['calendar']) or
           len(set(a['calendar']) & set(c['calendar']))):
        raise ValueError('Overlapping T3 panels')
    dates={**a['calendar'],**c['calendar']}
    calendar=sorted(dates)
    if list(sorted(dates.values()))!=[dates[d] for d in calendar] or calendar[-1]>=li.END:
        raise ValueError('Unordered historical extension')
    key=dict(early=a['id'],previous=c['id'],early_sha=a['sha256'],current_sha=c['sha256'],
             delivery=[a['version'],c['version']],calendar=storage.digest(dates))
    return (first,last),dict(calendar=dates,id=storage.digest(key),version=storage.digest(key['delivery']),
                 source=key,sha256=storage.digest([a['sha256'],c['sha256']]),first_native=min(c['calendar']))


class Extended(bank.Bank):
    def __init__(self,layout,b,ready,sector=None):
        self.layout,self.b=layout,b
        dirs,meta=ready
        self.meta=meta
        self.id=meta['sha256']
        condition=[('benchmark','=',sector)] if sector else None
        self.t=pa.concat_tables([pq.read_table(f/'panel.parquet',filters=condition,use_threads=False) for f in dirs])
        p=self.p=models.Panel(self.t,meta)
        p.version=meta['version']
        self.days,self.clocks=p.days,p.clocks
        self.starts=base.grid(meta['calendar'])
        self.ids=bank.strings(self.t,'sample_id')
        self.asset=bank.strings(self.t,'asset')
        self.entry=bank.strings(self.t,'available_at')
        self.end=bank.strings(self.t,'end_at')
        self.rank=np.asarray(self.t['rank'])
        self.own=self.t['own_return'].to_numpy()
        self.release=bank.strings(self.t,'own_label_available_at','z')
        self.reason=bank.strings(self.t,'missing_reason')
        self.rs=self.t['rs20'].to_numpy()
        self.index={v:i for i,v in enumerate(self.ids)}
        if len(self.index)!=len(self.t) or np.any(p.day[1:]<p.day[:-1]):
            raise ValueError('Invalid extended panel identities')
        self.date_id={d:i for i,d in enumerate(self.days)}
        self.clock_id={d:i for i,d in enumerate(self.clocks)}


def design(layout,b,evidence,module=None):
    ready=panels(layout,b,evidence)
    _,meta=ready
    wave=module.NAME if module else CONTROL
    dates=sorted(meta['calendar'])
    # Preserve exact old sample timestamps and fold anchoring even before the first qualified estimator.
    protocol=dict(module.SPEC if module else plan.RULES,design=li.NAME+'-'+NAME+'-'+wave,
        cutoff_exclusive=li.END,first_outer=dates[base.grid(meta['calendar'])[0]],days=len(dates),
        from_calendar=dates[0],through_calendar=dates[-1],first_native=meta['first_native'],
        anchors=plan.OUTER,step=plan.BLOCK,minimum=plan.MINIMUM,
        labels='mature before training origin; price histories stop at decision; completed historical bars only',
        reference='same-fold controls and prior shorter study on identical observations',
        scope='known exploratory history, no 2026, no live or account actions',versions=runner.VERSIONS,
        eligibility='only corroborated earlier members until original sector records take over',
        early_proxy=early.RULES,reason_codes=runner.CODES)
    deps=[__file__,runner.__file__,bank.__file__,base.__file__,controls.__file__,models.__file__,plan.__file__]
    if module:
        deps.extend(module.DEPENDENCIES)
    spec=dict(protocol=protocol,source=meta['source'],input=meta['id'],version=meta['version'],
              evidence=evidence,code=[storage.file_hash(f) for f in deps])
    key=storage.digest(dict(stage='fit',spec=spec))
    roots={r:li.path(layout,r,NAME,wave,key) for r in ('training','results')}
    return key,spec,roots,ready


def sizes(roots):
    return {r:storage.tree_bytes(p) for r,p in roots.items()}


def register_probe(roots,sample,elapsed,folder,name,meter,epochs,peak_rows):
    snap=meter.snapshot()
    peak=snap['job_peak_commit_bytes'] or snap['process_peak_working_set_bytes']
    free=shutil.disk_usage(roots['training']).free
    count=epochs
    size=sum(storage.tree_bytes(p/folder) for p in roots.values())
    note=dict(system=snap,elapsed_fold_s=round(elapsed,3),origin=sample,group=name,threads=1,
              estimated_bytes=count*size,disk_free=free,estimated_upper_s=round(count*elapsed),
              epochs=count,probe_rows=peak_rows)
    print('probe',json.dumps(note),flush=True)
    if free<2*count*size or snap['system_available_physical_bytes']<min(peak,900*1024**2):
        raise RuntimeError('Insufficient resources for serial replay')
    storage.publish(roots['training']/'probe',lambda f:storage.write(f/'budget.json',note))


def control_job(layout,b,ready,roots,key,meter,verify):
    d=Extended(layout,b,ready)
    stages=d.windows()
    first=d.starts[-1]
    records={}
    added=0
    warnings_by_fold={}
    for i,s in enumerate([first,*[j for j in stages if j!=first]]):
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter('once')
            v,n,_=controls.checkpoint(d.p,s,roots,key,verify=verify)
        if notices:
            warnings_by_fold[v['window']]=Counter(type(w.message).__name__+': '+str(w.message)[:90] for w in notices)
        records[s]=v
        added+=n
        if i==0 and not verify and not (roots['training']/'probe'/'budget.json').exists():
            register_probe(roots,v['window'],time.perf_counter()-t,v['window'],CONTROL,meter,
                           len(stages),int(d.p.fit_mask(s).sum()))
        if (i+1)%20==0 and not verify:
            print('extended controls',i+1,len(stages),added,round(meter.snapshot()['elapsed_s']),flush=True)
    results=[records[s] for s in stages]
    summary=dict(fit=key,input=d.meta['id'],version=d.meta['version'],folds=results,
               rows=sum(r.get('rows',0) for r in results),regressors=sum(r['regressors'] for r in results))
    return summary,added,warnings_by_fold


def algorithm_job(layout,b,ready,module,roots,key,meter,verify):
    groups={}
    added=0
    names=sorted((s for s in plan.ACTIVE if module.include(s)),key=lambda s:(s!='XLK',s))
    for sector in names:
        d=Extended(layout,b,ready,sector)
        g=d.broad(sector)
        if not verify and not (roots['training']/'probe'/'budget.json').is_file():
            pos=d.starts[-1]
            q=runner.checkpoint(d,g,module,pos,key,roots)
            added+=q['created']
            if not q['fits']:
                raise ValueError('Missing representative for '+sector)
            register_probe(roots,q['tag'],q['elapsed_s'],sector+'/'+q['tag'],sector,meter,len(names)*len(d.windows()),
                           int(np.sum(g.ok['enhanced'])))
        records=[]
        for s in d.windows():
            r=runner.checkpoint(d,g,module,s,key,roots,verify=verify)
            added+=r.pop('created')
            r.pop('elapsed_s')
            records.append(r)
        value=dict(fit=key,group=sector,target=g.target,folds=records,rows=len(g.ids),eligible=int(g.trade.sum()),
              total_fits=sum(r['fits'] for r in records),last_support=records[-1]['fits'])
        dest=roots['training']/sector/'summary'
        if not verify:
            storage.publish(dest,lambda f:storage.write(f/'fit.json',value))
        if storage.digest(storage.read(dest/'fit.json'))!=storage.digest(value):
            raise ValueError('Changed extended group')
        groups[sector]=dict(manifest=storage.digest(value),fits=value['total_fits'],terminal=value['last_support'],
                         rows=sum(r['rows'] for r in records))
        if not verify:
            print('extended',module.NAME,sector,groups[sector]['fits'],round(meter.snapshot()['elapsed_s']),flush=True)
        del d,g
        gc.collect()
    return dict(fit=key,groups=groups,rows=sum(v['rows'] for v in groups.values()),
                regressors=sum(v['fits'] for v in groups.values())),added,{}


def run(layout,b,evidence,module=None,verify=False):
    key,spec,roots,ready=design(layout,b,evidence,module)
    meter=JobMeter()
    with study.track(li.scope(layout),'fit',spec) as trial,threadpool_limits(limits=1):
        li.record(trial)
        if trial.key!=key:
            raise ValueError('Inconsistent registration')
        before=sizes(roots)
        if module is None:
            summary,new,warn=control_job(layout,b,ready,roots,key,meter,verify)
        else:
            summary,new,warn=algorithm_job(layout,b,ready,module,roots,key,meter,verify)
        def commit(tmp):
            storage.write(tmp/'fit.json',summary)
            storage.write(tmp/'identity.json',dict(digest=storage.digest(summary)))
        if not verify:
            storage.publish(roots['training']/'summary',commit)
        if storage.digest(controls.verified_manifest(roots,key))!=storage.digest(summary):
            raise ValueError('Unverified extended summary')
        after=sizes(roots)
        trial.result=dict(fit=key,new_fits=new,regressors=summary['regressors'],manifest=storage.digest(summary),
            rows=summary['rows'],bytes=after,new_bytes=sum(after.values())-sum(before.values()),
            warnings=warn,resources=meter.snapshot())
        print(json.dumps({k:v for k,v in trial.result.items() if k!='warnings'}),flush=True)
        return trial.result
