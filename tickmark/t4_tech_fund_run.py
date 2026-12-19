"""One-instrument T4 worker and queue entry. Use the certified smaller cache only for bounded lookbacks."""
from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
import subprocess
from . import (t4_tech_train as train,t4_tech_cache as cache,t4_tech_views as view,
               t4_tech_fills as fills,t4_tech_cards as cards,t4_wide as w)
from .t4_research_ten_hooks import temporary
from tools import t4_tech_full as queue

MODULE='tickmark.t4_tech_fund_run'
OUTPUTS=('cards','context_fills','intraday_fills')


def validate(key,profile,receipt):
    serial=cache.verify(receipt,key,profile)
    meta=w.verify(view.index_location(key),key)
    if (any(meta['months'].get(m)!=x for m,x in cache.source(key).items()) or
            set(meta['coverage'])!={view.ETF+s for s in meta['symbols']} or len(meta['symbols'])!=27):
        raise ValueError('ETF cost tests and full grid differ')
    return serial


@contextmanager
def resource(key,profile,receipt,phase):
    serial=validate(key,profile,receipt)
    original=view.provider
    # All stages refer to the same plan. Only bounded-history stages use the small LRU.
    policy=dict(receipt=receipt,limit=cache.LIMIT,phases=cache.PHASES,default=view.BUDGET)
    @contextmanager
    def scoped(base,support,index,name,optimizer,extra_code=()):
        if key!=index or name not in support['coverage'] or not name.startswith(view.ETF):
            raise ValueError('ETF-only cache employed on another sector')
        extra=(*extra_code,'t4_tech_cache','t4_tech_fund_run')
        with original(base,support,index,name,dict(optimizer,grid_cache=policy),extra_code=extra) as target:
            yield target
    load=view.read_grid
    if phase in cache.PHASES:
        load=partial(load,budget=cache.LIMIT)
    with temporary(view,'provider',scoped),temporary(view,'read_grid',load):
        yield serial


def run(key,profile,receipt,name,phase):
    if phase not in (*train.PHASES,*OUTPUTS) or not name.startswith(view.ETF):
        raise ValueError('Wrong ETF task')
    with resource(key,profile,receipt,phase) as serial:
        if phase=='cards':
            return cards.execute(key,name,'intraday',profile,serial)
        if phase in ('context_fills','intraday_fills'):
            return fills.execute(key,name,phase.split('_')[0],profile,serial)
        w.emit('fund_cache',module=MODULE,profile=receipt,phase=phase,
               bytes=cache.LIMIT if phase in cache.PHASES else view.BUDGET)
        return train.execute(key,profile,serial,name,phase)


class FundProcess:
    """Change only the worker module, retaining the existing scheduler, arguments and receipts."""
    def __init__(self,args):
        self.args=args

    def __getattr__(self,k):
        return getattr(subprocess,k)

    def Popen(self,argv,**kw):
        if (len(argv)!=10 or argv[4:8]!=['tickmark.t4_tech_train',self.args.key,self.args.profile,self.args.serial]
            or not argv[8].startswith(view.ETF) or argv[9] not in train.PHASES):
            raise ValueError('Unexpected ETF worker or profile')
        return subprocess.Popen([*argv[:4],MODULE,*argv[5:]],**kw)


def batch(args):
    if args.subject!='batch' or args.phase or args.reserve<768:
        raise ValueError('Unexpected batch mode or RAM reserve')
    validate(args.key,args.profile,args.serial)
    args.mode='instruments'
    args.attach=[]
    with temporary(queue,'subprocess',FundProcess(args)):
        queue.main_run(args)


if __name__=='__main__':
    p=ArgumentParser()
    for name in ('key','profile','serial','subject'):
        p.add_argument(name)
    p.add_argument('phase',nargs='?',choices=(*train.PHASES,*OUTPUTS))
    p.add_argument('--workers',type=int,choices=range(1,17),default=4)
    p.add_argument('--slots',type=int,choices=range(1,17),default=15)
    p.add_argument('--reserve',type=int,default=1152)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if args.subject=='batch':
        batch(args)
    else:
        run(args.key,args.profile,args.serial,args.subject,args.phase)
