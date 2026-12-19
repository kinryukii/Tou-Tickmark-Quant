"""Benchmark inputs and two-stage forecasts for the continuous ETF sector study."""
import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from . import (storage,study,t3_continuous_market as market,t3_continuous_fit as stages,t3_long_inputs as li,
               t3_long_anchors as base,t3_long_calibration as cal,t3_long_read as read,t3_deep as deep,
               t3_long_runner as runner,t3_sector_plan as plan)
from .resources import JobMeter

NAME='anchors'


def design(layout,b,ek):
    _,old,_,prior=base.design(layout,b,ek,'sector')
    _,meta=market.panels(layout,b,ek)
    if prior['calendar']!=meta['calendar'] or meta['source']['parent']!=old['panel']:
        raise ValueError('Mismatched anchor support')
    spec=dict(old,panel=meta['id'],sources=meta['source'],protocol=dict(old['protocol'],
        design=li.NAME+'-'+market.NAME+'-'+NAME,benchmark=market.RULES),
        code=old['code']+[storage.file_hash(f) for f in (__file__,market.__file__)])
    key=storage.digest(dict(stage='fit',spec=spec))
    roots={r:li.path(layout,r,market.NAME,NAME,key) for r in ('training','results')}
    return key,spec,roots,meta


def group(layout,b,ek,d):
    version=market.early.bind(layout,b,ek)
    sessions=market.early.calendar(layout,version)
    loaded,_=li.market(layout,b)
    for day,times in loaded[2].items():
        if sessions.setdefault(day,times)!=times:
            raise ValueError('Overlapping sessions do not agree')
    del loaded
    quotes={s:market.supplier.read(layout.data,s)[0] for s in plan.ACTIVE}
    prices=market.SectorHistory(market.history.PricePanel(sessions),quotes)
    spy=base.own._spy_prices(base.spy_paths(layout),sessions,li.END)
    src=({},li.END,sessions,{},prices)
    series=base.own._peer_panel(src,plan.PRIMARY,spy)
    if any(len({t for u,t,y in seq})!=len(seq) or not all(t<u<li.END and np.isfinite(y)
            for u,t,y in seq) for seq in series.values()):
        raise ValueError('Invalid benchmark date')
    return base.make_group('sector',d,series,sessions)


def run(layout,b,ek,*,verify=False):
    key,spec,roots,meta=design(layout,b,ek)
    meter=JobMeter()
    with study.track(li.scope(layout),'fit',spec) as trial,threadpool_limits(limits=1):
        li.record(trial)
        if key!=trial.key:
            raise ValueError('Wrong ETF training receipt')
        before=sum(deep.sizes(roots).values())
        d=base.Windows(meta)
        g=group(layout,b,ek,d)
        m=SimpleNamespace(fit=base.fit,HEAVY=False)
        records={}
        new=0
        for i,s in enumerate([d.starts[-1],*d.starts[:-1],len(d.days)]):
            r=runner.checkpoint(d,g,m,s,key,roots,verify=verify)
            new+=r.pop('created')
            seconds=r.pop('elapsed_s')
            if not i and not verify and not (roots['training']/'probe'/'budget.json').exists():
                if not r['fits']:
                    raise ValueError('Unsupported benchmark fit')
                deep.register_probe(roots,r['tag'],seconds,g.name+'/'+r['tag'],g.name,meter,len(d.windows()),len(g.ids))
            records[s]=r
        folds=[records[s] for s in d.windows()]
        result=dict(fit=key,group=g.name,target=g.target,folds=folds,assets=g.keys,
                    observations={k:len(v) for k,v in g.history.items()},history_hash=storage.digest(g.history),
                    rows=len(g.ids),eligible=int(g.trade.sum()),total_fits=sum(r['fits'] for r in folds),
                    last_support=folds[-1]['fits'])
        if not verify:
            storage.publish(roots['training']/g.name/'summary',lambda tmp:storage.write(tmp/'fit.json',result))
        read.checked_group(roots,key,g.name,expected=storage.digest(result))
        trial.result=dict(fit=key,new_fits=new,regressors=result['total_fits'],terminal=result['last_support'],
               summary=storage.digest(result),new_bytes=sum(deep.sizes(roots).values())-before,
               observations=result['observations'],resources=meter.snapshot())
        print(json.dumps(trial.result),flush=True)
        return trial.result


class Calibration:
    HEAVY=False
    NAME='calibration'
    DEPENDENCIES=(__file__,base.__file__,cal.__file__,cal.emos.__file__,cal.interval.__file__,read.__file__)

    def __init__(self,layout,b,ek):
        self.source=(layout,b,ek)
        k,_,roots,meta=design(layout,b,ek)
        self.d=base.Windows(meta)
        self.anchor=k,roots,read.checked_group(roots,k,'sector')
        q,_,prev,_=stages.design(layout,b,ek)
        self.control=q,prev,deep.controls.verified_manifest(prev,q)
        self.SPEC=dict(cal.SPEC,groups=plan.PRIMARY,anchor=k,anchor_hash=storage.digest(self.anchor[2]),
                       upstream=q,upstream_hash=storage.digest(self.control[2]))
        self.ref=None

    @staticmethod
    def include(name):
        return name in plan.PRIMARY

    def attach(self,g):
        if self.ref is None:
            k,roots,doc=self.anchor
            bench=group(*self.source,self.d)
            if storage.digest(bench.history)!=doc['history_hash']:
                raise ValueError('Changed sector anchor history')
            stage=read.stage(self.d,bench,k,roots,expected=storage.digest(doc),weights=True)
            self.lookup={(bench.asset[i],bench.decision[i]):(bench.entry[i],bench.end[i],
                       [stage.values[a][i] for a in cal.ROUNDS])
                       for i in np.flatnonzero(bench.day>=self.d.starts[0])}
            self.ref=read.reference(*self.control[:2],weights=True)
            if storage.digest(self.ref.manifest)!=self.SPEC['upstream_hash']:
                raise ValueError('Wrong sector control')
        cal.attach(g,read.aligned(self.d,g,self.ref),self.lookup)

    def fit(self,g,start,origin,test,terminal):
        if not hasattr(g,'oof'):
            self.attach(g)
        return cal.fit(g,start,origin,test,terminal)
