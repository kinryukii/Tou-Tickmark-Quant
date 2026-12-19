"""Apply the registered individual-versus-group comparison to outstanding equity groups.
The existing XLK, theme and group receipts retain their historical code identity.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
from . import (t4_tech_relative as rel,t4_tech_digest as digest,t4_tech_dispatch as dispatch,
               t4_tech_equity_report as equities,t4_tech_runtime_scope as scope,t4_tech_views as view,
               t4_tech_clock as clock,t4_wide as w,storage)
from .resources import JobMeter
from .t4_research_ten_hooks import temporary

MODULE='t4_tech_equity_pairs'
CODE=(*rel.CODE,MODULE,'t4_tech_equity_report',*scope.CODE)
MIB=1024**2


def complete_fit(db,fit,group):
    return bool(db.execute("""SELECT 1 FROM attempts a JOIN designs d ON a.design_id=d.id
        WHERE d.id=? AND d.stage='fit' AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
        AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
        AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(d.spec,'$.input.scope')='full'
        AND json_extract(d.spec,'$.protocol.family')=? LIMIT 1""",(fit,w.END,group)).fetchone())


def links(db,keys,coverage):
    previous={}
    current={}
    sql="""SELECT a.id,d.id,d.spec,json_extract(a.result,'$.subject'),json_extract(a.result,'$.new_fits'),
           json_extract(a.result,'$.new_bytes'),json_extract(a.result,'$.report')
           FROM attempts a JOIN designs d ON d.id=a.design_id WHERE d.stage='evaluation' AND a.status='completed'
           AND json_extract(d.spec,'$.protocol.target')='T4' AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
           AND json_extract(d.spec,'$.protocol.clock.first_decision')=29 AND json_extract(d.spec,'$.protocol.stage')=?
           AND json_extract(d.spec,'$.input.index')=? AND json_extract(a.result,'$.coverage.focal')='per_security'
           ORDER BY a.id"""
    for n,key,raw,name,fits,size,report in db.execute(sql,(w.END,rel.POLICY['stage'],keys[0])):
        doc=json.loads(raw)
        if (storage.digest(dict(stage='evaluation',spec=doc))!=key or doc['protocol_id']!=storage.digest(rel.POLICY)
            or fits!=0 or key!=report or set(doc['fit_identity'])!={name,view.ALL}
            or not complete_fit(db,doc['fit_identity'][name],'context')
            or not complete_fit(db,doc['fit_identity'][view.ALL],'individual')):
            raise ValueError('Unrecognized individual-versus-group comparison')
        is_new=MODULE in doc['code']
        if is_new and doc['code']!=w.pipeline._implementation(*CODE):
            raise ValueError('Recheck the code before adding comparisons')
        dest=current if is_new else previous
        if name in dest:
            if dest[name][1]!=key or size:
                raise ValueError('Different decisions for the same group')
            continue
        verified=w.verify(w.path('results','cards',key),key)
        info=verified['coverage']
        if (verified['clock']!=clock.POLICY or info['reference']!=name or info['focal']!=view.ALL or
            info['unmatched_in_cohort']!=0 or info['cohort']!=name or info['plans']!=4*info['stock_days'] or
            name in coverage and info['plans']!=coverage[name]['plans']):
            raise ValueError('Changed original orders or calendar for '+name)
        dest[name]=n,key
    return previous,current


def outstanding(names,previous,current):
    if (set(current)-set(names) or set(previous)&set(current) or
        set(previous)-set(names)!={view.P,*rel.themes.THEMES}):
        raise ValueError('Unexpected or repeated equity group')
    return sorted(set(names)-set(previous)-set(current))


@contextmanager
def matching(keys,policy):
    provider=rel.provider
    @contextmanager
    def routed(cfg,name):
        if (cfg.key,cfg.profile,cfg.serial)!=tuple(keys[:3]):
            raise ValueError('Unexpected projection')
        if name in policy['subjects']:
            with scope.resource(*keys,name,'context'),provider(cfg,name) as result:
                yield result
        else:
            with provider(cfg,name) as result:
                yield result
    original=rel.linkage
    def checked(cfg,name):
        obj=original(cfg,name)
        with dispatch._read() as db:
            if not complete_fit(db,obj.fit,obj.group):
                raise ValueError('Context fit has not finished for '+name)
        return obj
    with temporary(rel,'provider',routed),temporary(rel,'linkage',checked),temporary(rel,'CODE',CODE):
        yield


def execute(keys,mode,requested):
    _,names,policy,coverage=equities.checkpoint(keys,ready=False)
    with dispatch._read() as db:
        earlier,current=links(db,keys,coverage)
    needed=outstanding(names,earlier,current)
    if len(earlier)+len(current)+len(needed)!=47:
        raise ValueError('No complete group inventory')
    w.emit('equity_pair_status',archived=len(earlier),current=len(current),remaining=needed,
           additions=[v[0] for v in current.values()])
    if mode=='report':
        if needed or requested or not current:
            raise ValueError('Wait for the full remaining cohort')
        digest.execute([v[0] for v in current.values()])
        return
    if requested and (len(set(requested))!=len(requested) or set(requested)-set(needed)):
        raise ValueError('Unscheduled or repeated evaluations')
    selected=requested or needed
    if mode=='inspect':
        if requested:
            _,_,binding=view.stock_reference(keys[0])
            cfg=rel.SimpleNamespace(key=keys[0],profile=keys[1],serial=keys[2],binding=binding)
            with matching(keys,policy):
                for subject in [view.ALL,*requested]:
                    ref=rel.linkage(cfg,subject)
                    w.emit('pair_input',subject=subject,fit=ref.fit,group=ref.group)
        return
    if not selected:
        raise ValueError('All comparisons already recorded')
    if JobMeter().snapshot()['system_available_physical_bytes']<1800*MIB:
        raise MemoryError('Insufficient headroom to evaluate the shared baseline')
    with matching(keys,policy):
        rel.execute(*keys[:3],selected,view.ALL)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('keys',nargs=4)
    parser.add_argument('mode',choices=('inspect','compare','report'))
    parser.add_argument('requested',nargs='*')
    args=parser.parse_args()
    execute(args.keys,args.mode,args.requested)
