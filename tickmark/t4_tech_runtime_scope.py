"""Use the measured T4 kernels only in complete, previously untouched industry/holding series."""
from contextlib import contextmanager,closing
import json,sqlite3
from . import (storage,t4_tech_train as train,t4_tech_views as view,t4_tech_runtime as ops,
               t4_tech_runtime_perf as bench,t4_wide as w)
from .t4_research_ten_hooks import temporary

CODE=('t4_tech_runtime','t4_tech_runtime_perf','t4_tech_runtime_scope')
ORDER='Pre-existing whole subjects retain their original implementation and catalog. New subjects use certified kernels only.'


def roster(index,profile,serial,receipt):
    spec=storage.read(view.index_location(index)/'spec.json')
    if (storage.digest(spec)!=index or spec['protocol'].get('instrument')=='ETF'
        or spec['protocol']['cutoff_exclusive']!=w.END or spec['protocol']['opening']!=bench.opened.clock.POLICY):
        raise ValueError('Expected the committed opening stock index')
    evidence=bench.verify(receipt,spec['input']['binding'],profile)
    if evidence['configuration']['input']['projection']!=spec['input']['parent'] or not evidence['choices']:
        raise ValueError('Different pre-training evidence')
    boundary=min(evidence['attempts'])
    key=dict(key=index,profile=profile,serial=serial)
    # Reconstruct past registration by immutable attempt order. No score, fit count or economic result.
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True,timeout=45)) as db:
        row=db.execute("""SELECT a.id,d.id,d.spec FROM designs d JOIN attempts a ON a.design_id=d.id
           WHERE d.stage='fit' AND a.id<? AND json_extract(d.spec,'$.protocol.target')='T4'
           AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(d.spec,'$.protocol.mode')='stocks'
           AND json_extract(d.spec,'$.protocol.verify')=0 AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
           AND json_extract(d.spec,'$.input.key')=? AND json_extract(d.spec,'$.input.profile')=?
           AND json_extract(d.spec,'$.input.serial')=? ORDER BY a.id LIMIT 1""",
           (boundary,w.END,index,profile,serial)).fetchone()
        if row is None:
            raise ValueError('No matching primary stock registration')
        origin,design,raw=row
        saved=json.loads(raw)
        if storage.digest(dict(stage='fit',spec=saved))!=design or saved['input']!=key:
            raise ValueError('Damaged primary registration')
        names={x.split('/')[0] for x in saved['protocol']['items']}-{view.ALL}
        permitted=(set(view.SECTORS)-{view.P})|{view.HOLD+x for x in spec['input']['symbols']}
        if names!=permitted:
            raise ValueError('Different subject universe')
        known=db.execute("""SELECT DISTINCT json_extract(d.spec,'$.input.projection.name')
           FROM designs d JOIN attempts a ON a.design_id=d.id WHERE d.stage='fit' AND a.id<?
           AND json_extract(d.spec,'$.protocol.target')='T4' AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
           AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
           AND json_extract(d.spec,'$.input.scope')='full' AND json_extract(d.spec,'$.input.projection.index')=?""",
           (boundary,w.END,index))
        touched={v for v, in known}
    return dict(implementation=receipt,choices=evidence['choices'],origin=origin,first_measurement=boundary,
                subjects=sorted(names-touched),policy=ORDER)


@contextmanager
def resource(index,profile,serial,receipt,subject,phase):
    policy=roster(index,profile,serial,receipt)
    if subject not in policy['subjects']:
        raise ValueError('Retain the original profile for '+subject)
    original=view.provider
    previous=train.sampled.apply
    @contextmanager
    def scoped(base,support,key,name,optimizer,extra_code=()):
        if index!=key or name!=subject or name not in support['coverage']:
            raise ValueError('Unexpected profile or subject')
        with original(base,support,key,name,dict(optimizer,efficiency=policy),extra_code=(*extra_code,*CODE)) as target:
            yield target
    @contextmanager
    def activate(conf,task):
        if task!=phase or conf['profile']!=profile:
            raise ValueError('Wrong stage or parent profile')
        with previous(conf,task),ops.enabled(policy['choices'],task) as active:
            w.emit('efficiency',subject=subject,phase=task,setting=receipt,active=active)
            yield
    with temporary(view,'provider',scoped),temporary(train.sampled,'apply',activate):
        yield policy


def run(index,profile,serial,receipt,name,phase):
    with resource(index,profile,serial,receipt,name,phase):
        if phase=='cards':
            from . import t4_tech_cards as cards
            return cards.execute(index,name,'intraday',profile,serial)
        if phase in ('context_fills','intraday_fills'):
            from . import t4_tech_fills as fills
            return fills.execute(index,name,phase.split('_')[0],profile,serial)
        if phase not in train.PHASES:
            raise ValueError('Unexpected method')
        return train.execute(index,profile,serial,name,phase)
