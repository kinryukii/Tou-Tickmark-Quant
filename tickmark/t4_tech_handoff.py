"""Resume one stock queue without racing direct full fits already writing the same folds."""
from argparse import ArgumentParser
from time import monotonic
from . import t4_tech_pending as pending,t4_tech_dispatch as dispatch,t4_wide as w
from .t4_research_ten_hooks import temporary

queue=pending.rt.queue
RULE='Count existing active stock fits toward the slot limit and wait for the matching closed trial before reopening. No inferred successes.'
CODE=('t4_tech_handoff',*pending.CODE)


def running(db,key):
    items={}
    sql="""SELECT a.id,json_extract(d.spec,'$.input.projection.name'),json_extract(d.spec,'$.protocol.family')
           FROM attempts a JOIN designs d ON d.id=a.design_id
           WHERE a.status='started' AND d.stage='fit' AND json_extract(d.spec,'$.protocol.target')='T4'
           AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
           AND json_extract(d.spec,'$.protocol.opening.first_decision')=29
           AND json_extract(d.spec,'$.protocol.stage')=?
           AND json_extract(d.spec,'$.input.projection.index')=? AND json_extract(d.spec,'$.input.scope')='full'"""
    for number,subject,method in db.execute(sql,(w.END,dispatch.FIT_STAGE,key)):
        item=subject,method
        if item in items:
            raise ValueError('More than one writer for the same stock method')
        items[item]=number
    return items


class WaitFor:
    def __init__(self,key,items):
        self.key=key
        self.active=dict(items)
        self.last=monotonic()
        self.original=queue.depends
        self.observed=queue.observed_workers

    def refresh(self):
        if not self.active or monotonic()-self.last<20:
            return
        with dispatch._read() as db:
            current=running(db,self.key)
            for item,num in list(self.active.items()):
                if current.get(item)==num:
                    continue
                status=db.execute('SELECT status FROM attempts WHERE id=?',(num,)).fetchone()
                if item in current or not status or status[0] not in ('completed','failed'):
                    raise ValueError('Changed or missing stock worker')
                del self.active[item]
                w.emit('writer_closed',item=queue.batch.slug(item),attempt=num,state=status[0])
        self.last=monotonic()

    def dependencies(self,job):
        # A blocked item cannot satisfy its own completion until the writer has exited.
        # It stays in the original todo list, which retains its full ordering and count.
        self.refresh()
        base=self.original(job)
        return [*base,job] if job in self.active else base

    def slots(self,args):
        self.refresh()
        return (*self.observed(args),*(('direct',queue.batch.slug(job),None) for job in self.active))


def launch(args):
    if args.subject!='batch' or not args.resume or args.check:
        raise ValueError('Use only for continuing the original full stock queue')
    old=queue.batch.read_status(queue.path('stocks'))
    if old['input']!=dict(key=args.key,profile=args.profile,serial=args.serial):
        raise ValueError('Different stock projection')
    with dispatch._read() as db:
        active=running(db,args.key)
    pending_items=set(old['items'])-set(old['completed'])
    if not all(queue.batch.slug(job) in pending_items for job in active):
        raise ValueError('An existing writer is not a pending stock task')
    w.emit('stock_handoff',prior=old['trial'],waiting={queue.batch.slug(k):n for k,n in active.items()})
    if not args.inspect and queue.process_running(old.get('pid')):
        raise ValueError('Previous stock controller has not exited')
    guard=WaitFor(args.key,active)
    original=queue.main_run
    def start(a):
        a.resource_launcher=__file__
        a.efficiency=dict(a.efficiency,handoff=RULE,handoff_code=w.pipeline._implementation(*CODE))
        return original(a)
    with (temporary(queue,'main_run',start),temporary(queue,'depends',guard.dependencies),
          temporary(queue,'observed_workers',guard.slots)):
        pending.launch(args)


if __name__=='__main__':
    p=ArgumentParser()
    for name in ('key','profile','serial','receipt','subject'):
        p.add_argument(name)
    p.add_argument('--workers',type=int,choices=range(1,17),default=12)
    p.add_argument('--slots',type=int,choices=range(1,17),default=14)
    p.add_argument('--reserve',type=int,default=1280)
    p.add_argument('--resume',action='store_true',required=True)
    p.add_argument('--inspect',action='store_true')
    p.set_defaults(phase=None,check=False)
    launch(p.parse_args())
