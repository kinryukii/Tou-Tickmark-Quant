"""Same 12 historical review clocks after reconciling sector ETF adjustments."""
import gc
import json

from threadpoolctl import threadpool_limits

from . import (storage,study,t3_continuous_market as market,t3_deep as deep,t3_long_inputs as li,
               t3_review_replay as replay)
from .resources import JobMeter
from .layout import safe_child


def design(layout,b,ek):
    prev,old,_,clock=replay.design(layout,b,ek,'sector')
    ready=market.panels(layout,b,ek)
    _,meta=ready
    if meta['source']['parent']!=old['panel']:
        raise ValueError('Orphan review roster')
    spec=dict(old,panel=meta['id'],protocol=dict(old['protocol'],
        design=li.NAME+'-'+market.NAME+'-review',market=market.RULES,
        reference='fixed stock-day identities and masks, old matched reviews before sector continuity',
        change='updated prior close inputs and benchmark component of the relative return, unchanged minute data'),
        inputs=dict(old['inputs'],original_design=prev,continuous=meta['source']),
        implementations=old['implementations']+[storage.file_hash(x) for x in (__file__,market.__file__)])
    key=storage.digest(dict(stage='fit',spec=spec))
    roots={r:li.path(layout,r,market.NAME,'review',key) for r in ('training','results')}
    return key,spec,roots,clock,ready


def run(layout,b,ek,*,verify=False):
    meter=JobMeter()
    key,spec,roots,clock,ready=design(layout,b,ek)
    names=spec['protocol']['groups']
    with study.track(li.scope(layout),'fit',spec) as trial,threadpool_limits(limits=1):
        li.record(trial)
        if key!=trial.key:
            raise ValueError('Unregistered continuous review')
        original=sum(deep.sizes(roots).values())
        flags_table=replay.ranks(clock)
        by_slot={}
        new=0
        for name in names:
            d=deep.Extended(layout,b,ready,name)
            raw=d.broad(name)
            flags=replay.select_flags(flags_table,raw)
            slots=spec['protocol']['slots']
            job=(key,roots,meter,len(names)*len(slots)*len(d.windows()))
            for slot in slots:
                site=replay.base.site(name,slot)
                n,stats=replay.group_run(d,raw,clock,flags,slot,'sector',job,verify)
                by_slot[site]=stats
                new+=n
                if not verify and (slot==30 or slot%120==0):
                    print(site,stats['complete'],new,round(meter.snapshot()['elapsed_s']),flush=True)
            del raw,d,flags
            gc.collect()
        summary=dict(fit=key,scope='sector',groups=by_slot,dependencies=spec['inputs'])
        dest=roots['training']/'summary'
        if not verify:
            storage.publish(dest,lambda f:storage.write(f/'fit.json',summary))
        if storage.digest(storage.read(safe_child(dest,'fit.json')))!=storage.digest(summary):
            raise ValueError('Changed review receipt')
        def total(field):
            return sum(r['baseline'][field]+r.get('correction',{}).get(field,0) for r in by_slot.values())
        trial.result=dict(fit=key,new_fits=new,sites=len(by_slot),manifest=storage.digest(summary),
            regressors=total('fits'),terminal=total('final'),complete=sum(r['complete'] for r in by_slot.values()),
            new_bytes=sum(deep.sizes(roots).values())-original,resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result
