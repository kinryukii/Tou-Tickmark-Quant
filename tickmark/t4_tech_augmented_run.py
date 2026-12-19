"""A separate, single-worker T4 branch for the four physically supplemented instruments."""
from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
from . import (storage,t4_wide as w,t4_tech_augmented as extra,t4_tech_fund_run as original,
               t4_tech_views as view,t4_tech_cache as cache,t4_tech_train as train)
from .t4_research_ten_hooks import temporary
from tools import t4_tech_full as queue

MODULE='tickmark.t4_tech_augmented_run'
MODE='supplement'
SUBJECTS=tuple(view.ETF+s for s in extra.SYMBOLS)


def validate(key,profile,receipt):
    tag=extra.validate(key)
    serial=cache.verify(receipt,key,profile)
    meta=w.verify(view.index_location(key),key)
    if (meta['symbols']!=list(extra.SYMBOLS) or set(meta['coverage'])!=set(SUBJECTS) or
        any(meta['months'].get(m)!=v for m,v in cache.source(key).items())):
        raise ValueError('Uncertified supplemented instrument history')
    return tag,serial


@contextmanager
def resource(key,profile,receipt,phase):
    tag,serial=validate(key,profile,receipt)
    provider=view.provider
    policy=dict(receipt=receipt,limit=cache.LIMIT,phases=cache.PHASES,default=view.BUDGET)
    @contextmanager
    def bound(ref,support,index,name,optimizer,extra_code=()):
        if index!=key or name not in SUBJECTS or set(support['coverage'])!=set(SUBJECTS):
            raise ValueError('Refuse another fund or pooled scope')
        config=dict(optimizer,grid_cache=policy,augmentation=tag)
        records=(*extra_code,'t4_tech_augmented','t4_tech_augmented_run','t4_tech_cache','t4_tech_fund_run')
        with provider(ref,support,index,name,config,extra_code=records) as result:
            yield result
    reader=partial(view.read_grid,budget=cache.LIMIT) if phase in cache.PHASES else view.read_grid
    with extra.enabled(tag['survey']) as current:
        if current['new']!=tag['delivery'] or current['old']!=tag['original']:
            raise ValueError('Mismatched original or supplemental source')
        with temporary(view,'provider',bound),temporary(view,'read_grid',reader):
            yield serial


def execute(args):
    if args.subject=='batch':
        if args.phase or args.reserve<1152:
            raise ValueError('Supplement accepts one resource-bounded worker only')
        validate(args.key,args.profile,args.serial)
        args.attach=[]
        args.mode=MODE
        args.workers=1
        args.slots=16
        if MODE in queue.TASKS or queue.path(MODE) in {queue.path(k) for k in queue.TASKS}:
            raise ValueError('Supplement must not reuse the running queue')
        tasks,counts,empty=queue.queue(args)
        if empty or set(counts)!=set(SUBJECTS) or len(tasks)!=len(SUBJECTS)*len(train.PHASES):
            raise ValueError('Incomplete supplementary subjects or phases')
        # The new name keeps all three primary queues in the existing cross-queue slot calculation.
        with temporary(original,'MODULE',MODULE),temporary(queue,'subprocess',original.FundProcess(args)):
            queue.main_run(args)
    else:
        if args.subject not in SUBJECTS or args.phase not in (*train.PHASES,*original.OUTPUTS):
            raise ValueError('Missing augmented fund or phase')
        with temporary(original,'MODULE',MODULE),temporary(original,'resource',resource):
            return original.run(args.key,args.profile,args.serial,args.subject,args.phase)


if __name__=='__main__':
    p=ArgumentParser()
    for k in ('key','profile','serial','subject'):
        p.add_argument(k)
    p.add_argument('phase',nargs='?',choices=(*train.PHASES,*original.OUTPUTS))
    p.add_argument('--reserve',type=int,default=1408)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--check',action='store_true')
    execute(p.parse_args())
