"""Finite, restartable worker pool for the extended opening study. No scheduling or recurring task."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timezone
import os,shutil,subprocess
from time import monotonic,sleep
from tickmark import (storage,study,t4_tech_universe as plan,t4_tech_inputs as inputs,
    t4_tech_clock as clock,t4_wide as w)
from tickmark.resources import JobMeter
from tickmark.t4_sector import single_writer
from tickmark.t4_research_ten_hooks import temporary
from tools import t4_tech_batch as batch
from tickmark import t4_tech_rounds as rounds

# The finite stock controller, child workers and downstream readers share this registry.
# Previously started fits still select only their first recorded operations.
rounds.register()

EXTRA=('forest','sequence','pairedseq')
STAGES=(*plan.FAMILIES,'terminal','ledger','score')
TASKS=('sample','stocks','instruments')
ALL='per_security'
ONE='individual'
MIB=2**20
GIB=2**30


def folder():
    return w.path('training','progress',plan.NAME)


def path(mode,check=False):
    return folder()/(mode+('-check' if check else '')+'.json')


class Launcher:
    def __init__(self,cfg):
        self.cfg=cfg

    def __getattr__(self,name):
        return getattr(subprocess,name)

    def Popen(self,argv,**kwargs):
        if argv[4]!='tickmark.t4_tech_open' or argv[5]!=self.cfg.key or len(argv)!=8:
            raise ValueError('Unexpected job identity')
        if self.cfg.mode=='sample':
            module=['tickmark.t4_tech_sampled',self.cfg.key,self.cfg.profile]
        else:
            module=['tickmark.t4_tech_train',self.cfg.key,self.cfg.profile,self.cfg.serial]
        if self.cfg.mode=='supplement' and os.name=='nt':
            kwargs['creationflags']=kwargs.get('creationflags',0)|subprocess.BELOW_NORMAL_PRIORITY_CLASS
        return subprocess.Popen([*argv[:4],*module,*argv[6:]],**kwargs)


def queue(args):
    if args.mode=='sample':
        receipt,spec=inputs.verify(args.key)
        if spec['protocol'].get('opening')!=clock.POLICY:
            raise ValueError('Earlier-only study')
        counts={k:receipt['coverage']['parent' if k==plan.P else k]['train_stock_days']
                for k in (plan.P,*inputs.THEMES)}
        items=[(k,g) for g in EXTRA for k in sorted(counts,key=counts.get,reverse=True)]
        return items,counts,{}
    f=plan.root(args.key,'index')
    support=w.verify(f,args.key)
    universe=support['coverage']
    if args.mode=='stocks':
        order=[s for s in w.SECTORS if s!=plan.P]+['hold_'+s for s in support['symbols']]
        if set(universe)!={*order,plan.P,ALL}:
            raise ValueError('Wrong stock index')
    else:
        order=['etf_'+s for s in support['symbols']]
        if set(universe)!=set(order):
            raise ValueError('Wrong ETF instrument index')
    empty={s:universe[s] for s in order if not universe[s]['days']}
    counts={s:o['days'] for s,o in universe.items()}
    large=sorted((k for k in order if counts[k]),key=counts.get,reverse=True)
    if args.mode=='stocks':
        # Start the longest large-sector chains and obtain decision coverage for both levels early.
        major=[k for k in large if not k.startswith('hold_')]
        minor=[k for k in large if k.startswith('hold_')]
        def interleave(a,b):
            return [lst[i] for i in range(max(len(a),len(b))) for lst in (a,b) if i<len(lst)]
        names=interleave(major,minor)
        first=[(ALL,ONE)]+[(k,g) for k in major[:4] for g in ('backward','denseforest')]
        initial=[(k,g) for k in names for g in ('intraday','context')]
        actions=interleave(first,initial)
    else:
        names=large
        actions=[(k,g) for k in names for g in ('intraday','context')]
    phases=('backward','denseforest','forest','densesequence','densepairedseq','sequence','pairedseq',
            'candidates','smooth','paired','window','legacy','pilot15','terminal','ledger','score')
    actions.extend((k,g) for g in phases for k in large if g not in ('ledger','score') or universe[k]['score'])
    actions=list(dict.fromkeys(actions))
    if any(set(g for s,g in actions if s==k)!=(set(STAGES) if universe[k]['score'] else set(STAGES)-{'ledger','score'}) for k in names):
        raise ValueError('Missing historical arm')
    return actions,counts,empty


def depends(job):
    k,phase=job
    if phase=='ledger':
        return [(k,p) for p in plan.FAMILIES]
    return batch.prerequisites(job)


SEQUENTIAL=('sequence','pairedseq','densesequence','densepairedseq')
SEQUENCE_MIB=960


def sequence_growth(info):
    return max(0,max(SEQUENCE_MIB,info.get('need',0))-int(info.get('peak',0)))


def sequence_extra(phase,live,others):
    # A just-launched sequence worker has not yet allocated its large runtime.
    # Budget its remaining working set until the first measured high-water mark.
    loading=sum(sequence_growth(info) for (_,group),info in live.items() if group in SEQUENTIAL)
    if phase in SEQUENTIAL:
        active=sum(group in SEQUENTIAL for _,group in live)
        active+=sum(name.rsplit('/',1)[-1] in SEQUENTIAL for _,name,_ in others)
        if active>=2:
            # Retain an additional working set for a third concurrent sequence.
            loading+=SEQUENCE_MIB
    return loading


def estimate(job,counts,check=False):
    k,g=job
    n=counts[k]
    if check:
        return 565
    if g==ONE:
        return 1010
    if g in ('sequence','pairedseq','densesequence','densepairedseq','candidates'):
        return min(1520,max(SEQUENCE_MIB if g in SEQUENTIAL else 0,790+int(.011*n)))
    if g in ('denseforest','forest'):
        return min(1050,530+int(.008*n))
    if g=='terminal':
        return 600+int(n*.064)
    if g=='backward':
        return 440+int(n*.019)
    return 100+batch.estimate(job,counts,False)


# The separate four-fund branch uses the same ledger of active workers and its own resumable file.
ACTIVE=(*TASKS,'supplement','advance')
GRACE=90


def process_running(pid):
    if not isinstance(pid,int) or pid<=0:
        return False
    if os.name!='nt':
        from pathlib import Path
        proc=Path('/proc')
        return not proc.is_dir() or (proc/str(pid)).exists()
    # This read-only Windows query requests a synchronization handle.
    from _winapi import OpenProcess,CloseHandle,WaitForSingleObject,SYNCHRONIZE,WAIT_TIMEOUT
    try:
        handle=OpenProcess(SYNCHRONIZE,False,pid)
    except OSError as exc:
        return getattr(exc,'winerror',0)!=87
    try:
        return WaitForSingleObject(handle,0)==WAIT_TIMEOUT
    finally:
        CloseHandle(handle)


def measured_slots(paths,now,*,ramps=None):
    active=[]
    seen=set()
    for f in paths:
        if not f.is_file():
            continue
        r=batch.read_status(f)
        if r['phase']!='running':
            continue
        stale=(now-datetime.fromisoformat(r['updated'])).total_seconds()>=210
        finished=batch.finished_workers(r['live']) if stale else set()
        for k,v in sorted(r['live'].items()):
            if v.get('attempt') in finished:
                continue
            pid=v.get('pid')
            if pid and pid in seen:
                continue
            if stale and not process_running(pid):
                continue
            if pid:
                seen.add(pid)
            active.append((f.stem,k,pid))
            # Count both the slot and the unallocated part of its peak once,
            # even for duplicate or stale hand-off records.
            if ramps is not None:
                phase=k.rsplit('/',1)[-1]
                if phase=='terminal':
                    ramps.append(batch.terminal_growth(v.get('need'),technology=f.stem in ('resume','ahead')))
                elif phase in SEQUENTIAL:
                    ramps.append(sequence_growth(v))
    return tuple(active)


def observed_workers(args,*,ramps=None):
    others=[batch.directory(True)/(x+'.json') for x in ('resume','ahead') if x!=args.mode]
    others+=[path(k) for k in ACTIVE if k!=args.mode]
    return measured_slots(others,datetime.now(timezone.utc),ramps=ramps)


def other_active(args):
    return len(observed_workers(args))


class Capacity:
    """Do not mistake the interval between a completed primary worker and its replacement for a free slot."""
    def __init__(self):
        self.cohort=None
        self.since=None
        self.observed=()
        self.pending_mib=0

    def available(self,args,live,now):
        ramps=[]
        active=observed_workers(args,ramps=ramps)
        self.pending_mib=sum(ramps)
        self.observed=active
        if live+len(active)>=args.slots:
            self.cohort=self.since=None
            return False
        if args.mode!='supplement':
            return True
        if active!=self.cohort:
            self.cohort,self.since=active,now
            return False
        return now-self.since>=GRACE


def child(args,item,live):
    status=batch.child(args.key,item,args.check,live,opening=True)
    if status=='failed' and 'MemoryError' in live.get('why',''):
        return 'pressure'
    return status


def main_run(args):
    items,counts,empty=queue(args)
    as_name=batch.slug
    target=path(args.mode,args.check)
    spec=dict(protocol=dict(plan.PLAN,stage='bounded independent opening jobs and proof of coverage',
            mode=args.mode,verify=args.check,items=list(map(as_name,items)),threads=1,weight=.5,
            reserve=args.reserve,workers=args.workers,slots=args.slots,attached=args.attach,
            sequence_mib=SEQUENCE_MIB,shared=ACTIVE,vacancy_grace_seconds=GRACE if args.mode=='supplement' else 0),
            input=dict(key=args.key,profile=args.profile,serial=args.serial),
            code=dict(controller=storage.file_hash(__file__),runner=storage.file_hash(batch.__file__)))
    routing=getattr(args,'efficiency',None)
    if routing:
        spec['efficiency']=routing
        spec['code']['resource_launcher']=storage.file_hash(args.resource_launcher)
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial,single_writer(folder()/('lock-'+target.stem)):
        old={}
        if target.exists():
            if not args.resume:
                raise ValueError('Existing queue requires explicit re-attach')
            old=batch.read_status(target)
            if old['input']!=spec['input'] or old['items']!=spec['protocol']['items'] or old['check']!=args.check:
                raise ValueError('Unrecognized checkpoint')
            if old.get('efficiency') and old['efficiency']!=routing:
                raise ValueError('This queue needs its registered resource profile')
        elif args.resume:
            raise ValueError('No such queue')
        completed=dict(old.get('completed',{}))
        previous=old.get('previous',[])+([dict(attempt=old['trial'],failed=old.get('failed',{}))] if old else [])
        todo=[i for i in items if as_name(i) not in completed]
        start=old.get('started',datetime.now(timezone.utc).isoformat())
        pending={}
        live={}
        failed={}
        attached={}
        delays={}
        retries=Counter()
        for n in args.attach:
            job,key,status,data=batch.entry(n)
            if args.mode!='sample' or args.check or key!=args.key or job not in todo:
                raise ValueError('Invalid running T4 attachment')
            attached[job]=n
            live[job]=data
            todo.remove(job)
        def snapshot(status):
            r=meter.snapshot()
            status_info=dict(input=spec['input'],trial=trial.attempt,items=spec['protocol']['items'],check=args.check,
                    started=start,updated=datetime.now(timezone.utc).isoformat(),mode=args.mode,phase=status,
                    pid=os.getpid(),completed=completed,empty=empty,failed=failed,previous=previous,
                    queued=list(map(as_name,todo)),live={as_name(k):dict(v) for k,v in live.items()},
                    retries={as_name(k):v for k,v in retries.items()},workers=args.workers,slots=args.slots,
                    free_gib=shutil.disk_usage(folder()).free//GIB,available_mib=r['system_available_physical_bytes']//MIB,
                    reserve_mib=args.reserve)
            if routing:
                status_info['efficiency']=routing
            batch.status_write(target,status_info)
            return status_info
        def finish(job,status,data):
            key=as_name(job)
            if status=='completed':
                completed[key]=data
            elif status=='pressure' and retries[job]<4:
                retries[job]+=1
                previous.append(dict(item=key,pressure=data))
                delays[job]=monotonic()+retries[job]*90
                todo.append(job)
            else:
                failed[key]=data
            w.emit(status,item=key,attempt=data.get('attempt'),completed=len(completed),
                  total=len(items),failed=len(failed),why=data.get('why','')[-300:])
        capacity=Capacity()
        last=0
        last_update=0
        last_status=0
        last_attach=0
        w.emit('launch',attempt=trial.attempt,mode=args.mode,total=len(items),attached=len(attached),
               skipped=list(empty),pid=os.getpid())
        with temporary(batch,'subprocess',Launcher(args)),ThreadPoolExecutor(max_workers=args.workers) as pool:
            while todo or pending or attached:
                now=monotonic()
                if now-last_attach>=25:
                    for job,n in list(attached.items()):
                        item,key,state,r=batch.entry(n)
                        if item!=job or key!=args.key:
                            raise ValueError('Changed attached fit')
                        if state!='started':
                            del attached[job]
                            del live[job]
                            r['attached']=True
                            finish(job,state,r)
                            continue
                        p=w.path('training','progress',str(n)+'.json')
                        if p.is_file():
                            info=batch.read_status(p)
                            live[job].update({k:info[k] for k in ('fold','of','current') if k in info})
                    last_attach=now
                for f in [f for f in pending if f.done()]:
                    job=pending.pop(f)
                    result=live.pop(job)
                    try:
                        status=f.result()
                    except Exception as exc:
                        result['why']=str(exc)[:420]
                        status='failed'
                    finish(job,status,result)
                    last_update=0
                for job in list(todo):
                    if any(as_name(dep) in failed for dep in depends(job)):
                        todo.remove(job)
                        failed[as_name(job)]=dict(why='missing upstream')
                if now-last_update>=25:
                    snapshot('running')
                    last_update=now
                if now-last_status>=600:
                    w.emit('workers',active=len(live),completed=len(completed),todo=len(todo),
                           available=meter.snapshot()['system_available_physical_bytes']//MIB)
                    last_status=now
                free=shutil.disk_usage(folder()).free
                if free<21*GIB and not live:
                    snapshot('reserve')
                    raise OSError('D: reserve reached')
                if (todo and now-last>=(3 if args.check else 11) and len(live)<args.workers and free>=21*GIB
                      and capacity.available(args,len(live),now)):
                    phases=[g for _,g in live]
                    available=meter.snapshot()['system_available_physical_bytes']//MIB
                    ramp=0
                    if not args.check:
                        ramp=capacity.pending_mib+sum(batch.terminal_growth(estimate(x,counts),technology=False)
                                                      for x in live if x[1]=='terminal')
                    for job in todo:
                        k,g=job
                        if delays.get(job,0)>now or any(as_name(dep) not in completed for dep in depends(job)):
                            continue
                        if not args.check:
                            if g=='terminal' and g in phases:
                                continue
                            if g in ('backward','denseforest') and phases.count(g)>=4:
                                continue
                            if ('seq' in g or g=='candidates') and sum('seq' in v or v=='candidates' for v in phases)>=4:
                                continue
                        need=estimate(job,counts,args.check)
                        loading=0 if args.check else sequence_extra(g,live,capacity.observed)
                        if available<args.reserve+need+ramp+loading:
                            continue
                        todo.remove(job)
                        live[job]=dict(started=datetime.now(timezone.utc).isoformat(),need=need)
                        pending[pool.submit(child,args,job,live[job])]=job
                        capacity=Capacity()
                        snapshot('running')
                        last=now
                        last_update=0
                        break
                if pending:
                    wait(pending,timeout=9,return_when=FIRST_COMPLETED)
                elif todo or attached:
                    sleep(11)
        snapshot('completed' if not failed else 'partial')
        trial.result=dict(queue=trial.key,total=len(items),completed=len(completed),failed=failed,
              skipped=empty,new_fits=sum(v.get('new_fits',0) for k,v in completed.items() if k not in old.get('completed',{}) and not v.get('attached')),
              new_bytes=sum(v.get('new_bytes',0) for k,v in completed.items() if k not in old.get('completed',{}) and not v.get('attached')),
              progress=storage.file_hash(target),resources=meter.snapshot())
        w.emit('queue_end',attempt=trial.attempt,total=len(items),complete=len(completed),failed=len(failed),mode=args.mode)
        if failed:
            raise RuntimeError('Unfinished independent opening jobs')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=TASKS)
    p.add_argument('key')
    p.add_argument('profile')
    p.add_argument('--serial')
    p.add_argument('--workers',type=int,choices=range(1,17),required=True)
    p.add_argument('--slots',type=int,choices=range(1,17),default=14)
    p.add_argument('--reserve',type=int,default=1152)
    p.add_argument('--attach',type=int,nargs='*',default=[])
    p.add_argument('--resume',action='store_true')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if (args.mode!='sample')!=bool(args.serial) or args.reserve<768:
        raise ValueError('Unverified resource or optimizer choices')
    main_run(args)
