"""Reinstate all three sampled T4 experiments at the new clock, without doubling existing research fits."""
from argparse import ArgumentParser
from contextlib import contextmanager
from . import (storage,t4_tech_inputs as inputs,t4_tech_fast as fast,t4_tech_perf as perf,
               t4_tech_open_bank as opened,t4_tech_universe as groups,t4_wide as w,t4_wide_run as run,
               t4_wide_accel as accel,t4_wide_five as five,t4_wide_book as book,t4_wide_stats as stats)
from tools.t4_wide_batch import TABLE

SUPPLEMENT=tuple(k for k in groups.FAMILIES if k not in book.GROUPS)


def certify(key,profile):
    m,spec=inputs.verify(key)
    if spec['protocol'].get('opening')!=opened.clock.POLICY:
        raise ValueError('No pre-opening version admitted')
    new=perf.verify(profile)
    _,known=five.verify(m['tape'],m['profile'])
    if set(known)!={1,2,3,4,5} or set(new)!={1,2,3,4,6}:
        raise ValueError('Remeasure the T4 optimization profile before changing application')
    return m,dict(profile=profile,opening=new,prior=m['profile'],certified=known)


@contextmanager
def apply(conf,phase):
    use=[1] if phase=='terminal' else ([2,3,4,5] if phase in ('forest','denseforest') else [])
    if not set(use).issubset(conf['certified']):
        raise ValueError('Uncertified accelerator')
    with fast.enabled(conf['opening']),accel.enabled(use):
        yield


def launch(key,profile,name,phase):
    m,conf=certify(key,profile)
    with opened.provider(key,name) as (tape,ref,shared),apply(conf,phase):
        if tape!=m['tape'] or ref.first_minute!=29:
            raise ValueError('Wrong projection')
        w.emit('reinstate',theme=name,phase=phase,**conf)
        if phase in SUPPLEMENT:
            return run.execute(tape,TABLE[phase][0],phase,[groups.P],False)
        if phase not in ('ledger','score'):
            raise ValueError('Duplicate family')
        cat=book.catalog(tape,False,groups=groups.FAMILIES)
        if len(cat.arms)!=122 or set(cat.fits.values()) & set(shared['parent_fits'].values()):
            raise ValueError('Alternate timing scope collided with earlier fits')
        return (book if phase=='ledger' else stats).execute(cat,[groups.P])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('binding')
    p.add_argument('profile')
    p.add_argument('theme',choices=opened.UNIVERSES)
    p.add_argument('phase',choices=(*SUPPLEMENT,'ledger','score'))
    a=p.parse_args()
    launch(a.binding,a.profile,a.theme,a.phase)
