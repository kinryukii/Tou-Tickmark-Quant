"""Rerun first-level T3 methods with new ETF returns using the unchanged fold estimators."""
import json

from threadpoolctl import threadpool_limits

from . import (storage,study,t3_deep as deep,t3_continuous_market as market,t3_long_inputs as li,
               t3_long_features as features,t3_long_rank as rank,t3_long_structure as structure,
               t3_long_distribution as distribution,t3_bounded_kernel as bounded,t3_long_wide as wide)
from .resources import JobMeter

CORE={'controls':None,'features':features,'ranking':rank,'structure':structure,
      'distribution':distribution,'kernel':bounded,'full-kernels':wide.Full('sector')}


def design(layout,b,ek,module=None,*,ready=None):
    if ready is None:
        ready=market.panels(layout,b,ek)
    _,meta=ready
    _,base,_,prior=deep.design(layout,b,ek,module)
    if prior[1]['id']!=meta['source']['parent'] or prior[1]['calendar']!=meta['calendar']:
        raise ValueError('Mismatched parent calendar')
    wave=module.NAME if module else deep.CONTROL
    protocol=dict(base['protocol'],design=li.NAME+'-'+market.NAME+'-'+wave,
        benchmark=market.RULES,reference='same-fold models before ETF repair and same-fold simple controls',
        scope='exposed exploratory history, strict development cutoff; no test, account or order')
    spec=dict(protocol=protocol,source=meta['source'],input=meta['id'],version=meta['version'],evidence=ek,
         code=base['code']+[storage.file_hash(f) for f in (market.__file__,__file__)])
    key=storage.digest(dict(stage='fit',spec=spec))
    roots={r:li.path(layout,r,market.NAME,wave,key) for r in ('training','results')}
    return key,spec,roots,ready


def execute(layout,b,ek,module,*,verify=False,ready=None):
    key,spec,roots,ready=design(layout,b,ek,module,ready=ready)
    meter=JobMeter()
    with study.track(li.scope(layout),'fit',spec) as trial,threadpool_limits(limits=1):
        li.record(trial)
        if trial.key!=key:
            raise ValueError('Wrong continuous training identity')
        before=deep.sizes(roots)
        if module is None:
            summary,new,warn=deep.control_job(layout,b,ready,roots,key,meter,verify)
        else:
            summary,new,warn=deep.algorithm_job(layout,b,ready,module,roots,key,meter,verify)
        def commit(tmp):
            storage.write(tmp/'fit.json',summary)
            storage.write(tmp/'identity.json',dict(digest=storage.digest(summary)))
        if not verify:
            storage.publish(roots['training']/'summary',commit)
        if storage.digest(deep.controls.verified_manifest(roots,key))!=storage.digest(summary):
            raise ValueError('Damaged continuous fit')
        after=deep.sizes(roots)
        trial.result=dict(fit=key,new_fits=new,regressors=summary['regressors'],manifest=storage.digest(summary),
            rows=summary['rows'],bytes=after,new_bytes=sum(after.values())-sum(before.values()),
            warnings=warn,resources=meter.snapshot())
        print(json.dumps({k:v for k,v in trial.result.items() if k!='warnings'}),flush=True)
        return trial.result


def run(layout,b,ek,names,*,verify=False):
    if not names or len(set(names))!=len(names) or set(names)-CORE.keys():
        raise ValueError('Unexpected T3 sector wave')
    ready=market.panels(layout,b,ek)
    for name in names:
        execute(layout,b,ek,CORE[name],ready=ready,verify=verify)
