"""New 30-minute T4 training for broad industries, holdings, individual stocks and single ETF instruments."""
from argparse import ArgumentParser
from contextlib import contextmanager
from . import (storage,t4_tech_universe as group,t4_tech_views as views,t4_tech_sampled as sampled,
               t4_tech_binary as binary,t4_tech_speed as speed,t4_tech_scores as summary,t4_tech_stock as individual,
               t4_wide as w,t4_wide_run as run,t4_wide_final as final,t4_wide_book as book,t4_wide_stats as stats)
from tools.t4_wide_batch import TABLE

PHASES=(*group.FAMILIES,'terminal','ledger','score')
CODE=('t4_tech_train','t4_tech_fast','t4_tech_perf','t4_tech_sampled','t4_tech_binary','t4_tech_store','t4_tech_bins','t4_tech_speed')


def source(key):
    spec=storage.read(views.index_location(key)/'spec.json')
    if storage.digest(spec)!=key:
        raise ValueError('Invalid order reference')
    if spec['protocol'].get('instrument')=='ETF':
        from . import t4_tech_etf_path as etf
        return etf.reference(key)
    return views.stock_reference(key)


@contextmanager
def model_scope(key,profile,serial,name):
    base,support,binding=source(key)
    m,conf=sampled.certify(binding,profile)
    io=speed.verify(binding,profile,serial)
    if name==group.P or name in views.inputs.THEMES:
        raise ValueError('The core technology cohort has its own frozen entry')
    extra=CODE
    if name.startswith(views.ETF):
        extra+=('t4_tech_etf_history','t4_tech_etf_path')
    if name==views.ALL:
        extra+=('t4_tech_stock',)
    with views.provider(base,support,key,name,dict(compute=conf,storage=io),extra_code=extra) as (tape,ref):
        if ref.first_minute!=29 or max(ref.days)>=w.END or (not name.startswith(views.ETF) and tape!=m['tape']):
            raise ValueError('Wrong tape or opening root')
        yield tape,ref,conf,io


def catalog(tape):
    cat=book.catalog(tape,False,groups=group.FAMILIES)
    if len(cat.arms)!=122 or len(set(cat.fits.values()))!=len(group.FAMILIES):
        raise ValueError('New T4 must cover the complete registered family set')
    return cat


def execute(key,profile,serial,name,phase):
    if (name==views.ALL)!=(phase==individual.GROUP):
        raise ValueError('Per-stock and pooled scopes cannot be mixed')
    with model_scope(key,profile,serial,name) as (tape,ref,conf,io):
        w.emit('opening_group',subject=name,phase=phase,index=key,optimizer=profile,choices=conf['opening'],
               serial=serial,storage='fast' if phase in io['fast'] else 'compact' if phase in io['storage'] else 'original')
        if phase in ('ledger','score'):
            cat=catalog(tape)
            if phase=='ledger':
                return book.execute(cat,[name])
            with summary.enabled():
                return stats.execute(cat,[name])
        with (sampled.apply(conf,phase),binary.enable(io,phase),
              speed.bins.activate(io['use_bins'] and phase=='context')):
            if phase==individual.GROUP:
                return individual.execute(tape)
            if phase=='terminal':
                return final.execute(tape,[name],False)
            if phase not in group.FAMILIES:
                raise ValueError('Unregistered family')
            return run.execute(tape,TABLE[phase][0],phase,[name],False)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('index')
    p.add_argument('profile')
    p.add_argument('serial')
    p.add_argument('name')
    p.add_argument('phase',choices=(*PHASES,individual.GROUP))
    a=p.parse_args()
    execute(a.index,a.profile,a.serial,a.name,a.phase)
