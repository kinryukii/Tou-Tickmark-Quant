"""Bind a fresh T4 roster at the earlier decision instead of carrying later disclosures backwards."""
from argparse import ArgumentParser
from datetime import timedelta
from . import storage,study,t4_tech_clock as clock,t4_tech_inputs as tech,t4_wide as w,t4_wide_daily as daily
from .t4_research_ten_hooks import temporary
from .t4_sector import single_writer
from .resources import JobMeter


def at_first(*,minutes):
    """The frozen daily projector has a single local offset, the first execution decision."""
    if minutes!=clock.OLD_DECISION:
        raise ValueError('Unexpected additional offset in daily projection')
    return timedelta(minutes=clock.FIRST)


def binding_spec(binding):
    m,old=tech.verify(binding)
    base,info=daily.source()
    if old['input']['daily']!=base.name or max(info['calendar'])>=w.END:
        raise ValueError('Wrong historical roster')
    spec=w.register('regenerate ordinary T4 roster and prior at open+29',
          dict(binding=binding,source=base.name,tape=m['tape'],original=daily.spec()),
          ('t4_tech_prior','t4_tech_clock',*daily.CODE),
          treatment='only the first decision offset changes. Re-resolve every effective holding and prior before projection.',
          evidence_status='Revised exposed historical development only. Simulated orders only.')
    spec['protocol']=clock.protocol(spec['protocol'])
    return spec,info


def source(binding):
    spec,prior=binding_spec(binding)
    key=storage.digest(spec)
    folder=w.path('training','daily',key)
    meta=w.verify(folder,key)
    if prior['calendar']!=meta['calendar'] or prior['deliveries']!=meta['deliveries']:
        raise ValueError('Revised roster lost the original calendar or source')
    return folder,meta


def execute(binding):
    spec,old=binding_spec(binding)
    key=storage.digest(spec)
    folder=w.path('training','daily',key)
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial,single_writer(folder.parent/('lock-'+key)):
        w.emit('roster_registered',attempt=trial.attempt,identity=key)
        def build(tmp):
            with temporary(daily,'timedelta',at_first):
                daily.build(tmp,key,meter)
            info=w.verify(tmp,key)
            if info['calendar']!=old['calendar'] or info['deliveries']!=old['deliveries']:
                raise ValueError('Mismatched T4 delivery')
        added=storage.tree_bytes(folder) if storage.publish(folder,build) else 0
        _,m=source(binding)
        trial.result=dict(fit=trial.key,prior=key,new_fits=0,new_bytes=added,resources=w.guard(meter),
                          parent_rows=m['counts'][tech.PARENT]['plans'],old_rows=old['counts'][tech.PARENT]['plans'],
                          same_payload=old['files']==m['files'])
        w.emit('roster_complete',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('binding')
    execute(p.parse_args().binding)
