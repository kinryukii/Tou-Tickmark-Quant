"""Opening T4 finite dispatch. Preserve the source cohort until every existing worker hands over."""
from argparse import ArgumentParser
from types import SimpleNamespace
from datetime import datetime,timezone
import subprocess
from . import t4_tech_runtime_scope as scope,t4_tech_train as train,t4_wide as w
from .t4_research_ten_hooks import temporary
from tools import t4_tech_full as queue

MODULE='tickmark.t4_tech_runtime_run'
EXTRA=('cards','context_fills','intraday_fills')
EARLY=(('hold_SRVR','forest'),('hold_SRVR','backward'),('hold_SRVR','sequence'),
       ('XLP','forest'),('hold_SOXX','forest'))


class Workers:
    """Use the same worker entry, prefix, environment and logs for previously registered groups."""
    def __init__(self,args):
        self.args=args

    def __getattr__(self,name):
        return getattr(subprocess,name)

    def command(self,argv):
        args=self.args
        if (len(argv)!=10 or argv[4:8]!=['tickmark.t4_tech_train',args.key,args.profile,args.serial]
            or argv[-1] not in (*train.PHASES,queue.ONE)):
            raise ValueError('Unexpected worker request')
        if argv[8] in args.efficiency['subjects']:
            return [*argv[:4],MODULE,*argv[5:8],args.receipt,*argv[8:]]
        if args.mode=='advance':
            raise ValueError('Existing group cannot change implementation mid-flight')
        return argv

    def Popen(self,argv,**kwargs):
        return subprocess.Popen(self.command(argv),**kwargs)


def subset(items,policy,original):
    """Front-load a bounded subset from a stationary queue. Never take a live work item."""
    if (original['trial']!=policy['origin'] or original['check'] or original['failed'] or
            original['items']!=list(map(queue.batch.slug,items))):
        raise ValueError('Unexpected main stock checkpoint')
    pending=set(original['queued'])
    ordered=[*EARLY,*(job for job in items if job[0] in policy['subjects'] and job[1] in ('intraday','context'))]
    if (not ordered or len(ordered)!=len(set(ordered)) or any(
            name not in policy['subjects'] or queue.batch.slug((name,phase)) not in pending
            or (name,phase) not in items or queue.depends((name,phase)) for name,phase in ordered)):
        raise ValueError('Only pending, independent, new subjects may run during handover')
    return ordered


def batch(args):
    if args.reserve<768 or args.phase or args.subject not in ('advance','batch'):
        raise ValueError('Wrong stock batch')
    args.mode='advance' if args.subject=='advance' else 'stocks'
    args.attach=[]
    args.resource_launcher=__file__
    args.efficiency=scope.roster(args.key,args.profile,args.serial,args.receipt)
    stock=queue.path('stocks')
    original=queue.batch.read_status(stock)
    if original['input']!=dict(key=args.key,profile=args.profile,serial=args.serial):
        raise ValueError('Main inputs changed')
    items,counts,empty=queue.queue(SimpleNamespace(mode='stocks',key=args.key))
    if args.mode=='advance':
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(original['updated'])).total_seconds()
        if age<450 or original['phase']!='running' or args.check:
            raise ValueError('The main queue is active')
        items=subset(items,args.efficiency,original)
        empty={}
    else:
        pending=queue.path('advance')
        if pending.exists():
            aux=queue.batch.read_status(pending)
            if (aux.get('efficiency')!=args.efficiency or aux['input']!=original['input'] or
                    aux['live'] or aux['phase'] not in ('partial','completed')):
                raise ValueError('Active or incompatible handover')
        if not args.check and not args.resume:
            raise ValueError('Resume the existing main queue')
    w.emit('runtime_dispatch',mode=args.mode,receipt=args.receipt,choices=args.efficiency['choices'],
           groups=len(args.efficiency['subjects']),jobs=len(items),phase='preflight' if args.inspect else 'run')
    if args.inspect:
        return
    with temporary(queue,'queue',lambda _: (items,counts,empty)),temporary(queue,'subprocess',Workers(args)):
        queue.main_run(args)


if __name__=='__main__':
    p=ArgumentParser()
    for name in ('key','profile','serial','receipt','subject'):
        p.add_argument(name)
    p.add_argument('phase',nargs='?',choices=(*train.PHASES,*EXTRA))
    p.add_argument('--workers',type=int,choices=range(1,17),default=5)
    p.add_argument('--slots',type=int,choices=range(1,17),default=13)
    p.add_argument('--reserve',type=int,default=1216)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',action='store_true')
    a=p.parse_args()
    if a.subject in ('advance','batch'):
        batch(a)
    elif a.phase and not (a.check or a.resume or a.inspect):
        scope.run(a.key,a.profile,a.serial,a.receipt,a.subject,a.phase)
    else:
        p.error('Expected a registered subject and phase or batch options')
