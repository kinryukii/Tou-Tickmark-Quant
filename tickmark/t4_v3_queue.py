"""Single-controller T4 research queue. Finite, resource-bounded, with independently restartable work."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from multiprocessing import get_context
from multiprocessing.connection import wait
import gc,json,os,sys,sqlite3,traceback,shutil
from time import perf_counter, time
from . import t4_v3 as v,t4_wide as w,storage,study,t4_v3_store as disk
from .t4_sector import single_writer
from .resources import JobMeter
from . import t4_v3_safeio as safeio

MIB=2**20
LARGE={'denseforest','backward'}
NEURAL={'candidates','densesequence','densepairedseq','sequence','pairedseq'}
PRIORITY=('denseforest','backward','intraday','context','individual','paired','smooth','sequence',
          'forest','window','pilot15','legacy','candidates','densesequence','densepairedseq','pairedseq','terminal')
COST=dict(denseforest=115,backward=116,context=31,candidates=22,densesequence=21,smooth=17,
          paired=16,window=14,forest=13,intraday=11,densepairedseq=8,sequence=7,pairedseq=4,
          pilot15=4,legacy=1,individual=1,terminal=10)
def budget(k,n):
    if k=='terminal':
        return 450+min(4000,int(.055*n))
    if k in NEURAL:
        return 900+min(530,int(n*.008))
    if k=='individual':
        return 860
    if k=='backward':
        return 360+min(640,int(n*.008))
    return 315+min(350,int(n*.005))

def worker(slot,pipe):
    meter=JobMeter()
    try:
        from . import t4_v3_bank as bank,t4_v3_classic as classic
        config=classic.optimizers()
        common=bank.Shared()
        assert set(classic.PHASES)==set(PRIORITY)
        pipe.send(dict(ready=True,pid=os.getpid(),resources=meter.snapshot()))
        while True:
            command=pipe.recv()
            if command is None:
                return
            label,k=command
            try:
                bk=bank.Bank(common,label)
                from . import t4_v3_pressure
                with safeio.progress(),t4_v3_pressure.applying(bk,k,slot):
                    result=classic.execute(bk,k,config,meter,worker=str(slot))
                del bk
                common.maps.clear()
                gc.collect()
                pipe.send(dict(ok=True,task=command,result=result,resources=meter.snapshot()))
            except Exception as err:
                pipe.send(dict(ok=False,task=command,error=type(err).__name__,trace=traceback.format_exc()[-3000:],
                               resources=meter.snapshot()))
                return
    except (BrokenPipeError,EOFError):
        return
    except BaseException as err:
        pipe.send(dict(ok=False,error=type(err).__name__,trace=traceback.format_exc()[-2500:]))
    finally:
        pipe.close()

def tasklist():
    from . import t4_v3_bank as bank
    src=bank.Shared()
    sizes={label:sum(len(x) for x in src.select(k,s)) for label,(k,s) in src.names.items()}
    units=[(label,k) for label in sizes for k in PRIORITY if (label=='per_security')==(k=='individual')]
    return src.key,sizes,units

def priorities(item,sizes):
    label,k=item
    n=sizes[label]
    return (COST[k]*(n+500)**.82, -PRIORITY.index(k),label)

def registry(label,k):
    x=disk.complete(label,k)
    if not x:
        return None
    if x['label']!=label or x['group']!=k or x['cutoff']!=w.END:
        raise ValueError('Conflicting released payload')
    if x.get('origins'):
        with disk.open_release(label,k) as store:
            store.validate()
    return x

def interrupted(attempt):
    """Use an interrupted controller receipt, never assume that the CPU workers also died."""
    old=storage.read(v.path('training','progress','queue.json'))
    if old['trial']!=attempt or old['complete']:
        raise ValueError('Not the requested interrupted queue')
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        prev=db.execute("""select a.status from attempts a join designs d on d.id=a.design_id where a.id=?
               and json_extract(d.spec,'$.protocol.design')=? and json_extract(d.spec,'$.protocol.target')='T4'
               and json_extract(d.spec,'$.protocol.cutoff_exclusive')=? and
               json_extract(d.spec,'$.protocol.stage')='finite V3 compatibility queue'""",(attempt,v.NAME,w.END)).fetchone()
        if not prev or prev[0]!='failed':
            raise ValueError('A running queue cannot be attached twice')
    prior={tuple(task):pid for pid,task,_ in old['workers'].values() if task}
    for label,k,pid in old.get('inherited',[]):
        prior[label,k]=pid
    return prior

def running_pid(pid):
    if os.name!='nt':
        try:
            os.kill(pid,0)
            return True
        except ProcessLookupError:
            return False
    import ctypes as ct
    lib=ct.WinDLL('kernel32',use_last_error=True)
    lib.OpenProcess.restype=ct.c_void_p
    h=lib.OpenProcess(0x1000,False,pid)
    if not h:
        if ct.get_last_error()==87:
            return False
        raise ct.WinError(ct.get_last_error())
    try:
        code=ct.c_ulong()
        if not lib.GetExitCodeProcess(ct.c_void_p(h),ct.byref(code)):
            raise ct.WinError(ct.get_last_error())
        return code.value==259
    finally:
        lib.CloseHandle(ct.c_void_p(h))

def run(max_workers,external,attach=0):
    meter=JobMeter()
    key,sizes,units=tasklist()
    inherited=interrupted(attach) if attach else {}
    if set(inherited)-set(units):
        raise ValueError('Outside queue')
    external=list(dict.fromkeys([*external,*inherited]))
    cfg=v.register('finite V3 compatibility queue',['t4_v3_queue','t4_v3_classic','t4_v3_store','t4_v3_bank'],
         grid=key,phases=PRIORITY,cohorts=sizes,workers=max_workers,external=external,attach=attach,in_flight=[[*key,pid] for key,pid in inherited.items()],
         eligible='all original 15 phase families and 108 terminal, per-CUSIP. No economic decisions.',
         resource='one BLAS thread each, adaptive dispatch from recent available memory, no nested parallel model fitting')
    ctx=get_context('spawn')
    status=v.path('training','progress','queue.json')
    with safeio.progress() as retry,single_writer(v.path('training','locks','controller')),study.track(w.scope(),'fit',cfg) as trial:
        done={}
        running={}
        pool={}
        blocked=set()
        counts=Counter()
        resuming=set()
        errors=[]
        failed=Counter()
        launch=perf_counter()
        started=0
        for unit in units:
            proof=registry(*unit)
            if not proof and (disk.base('training',*unit)/'fits.db').is_file():
                resuming.add(unit)
            if proof:
                done[unit]=proof
                counts.update(reused=1,fits=proof.get('fits',0))
        def current():
            nonlocal external
            for unit in list(external):
                if unit not in done:
                    x=registry(*unit)
                    if x:
                        done[unit]=x
                        counts.update(external=1,fits=x['fits'])
                if unit in done:
                    external.remove(unit)
                elif unit in inherited and not running_pid(inherited[unit]):
                    # Reopen only after the original writer exits. Recheck the receipt before resuming.
                    x=registry(*unit)
                    if x:
                        done[unit]=x
                        counts.update(external=1,fits=x['fits'])
                    else:
                        resuming.add(unit)
                    external.remove(unit)
            return [u for u in units if u not in done and u not in running and u not in external and u not in blocked
                    and (u[1] not in ('candidates','terminal') or (u[0],'intraday') in done)]
        def progress():
            info=dict(trial=trial.attempt,controller=os.getpid(),total=len(units),finished=len(done),counts=dict(counts),
                      workers={str(i):[x['p'].pid,x.get('task'),x.get('peak')] for i,x in pool.items()},
                      active=len(running)+len(external),external=list(external),retry=retry,
                      inherited=[[*u,inherited[u]] for u in external if u in inherited],failures=len(errors),blocked=sorted(blocked),
                      complete=len(done)==len(units),elapsed=round(perf_counter()-launch,2),resources=meter.snapshot(),
                      free_disk=shutil.disk_usage(w.scope()).free)
            storage.atomic_write(status,info)
            return info
        def spawn():
            nonlocal started
            started+=1
            parent,child=ctx.Pipe()
            slot=started+int(attach)*1000
            p=ctx.Process(target=worker,args=(slot,child))
            p.start()
            child.close()
            pool[slot]=dict(p=p,pipe=parent,loading=True,peak=230,age=0,neural=False)
        def close_slot(i):
            x=pool.pop(i)
            try:
                if x['p'].is_alive():
                    x['pipe'].send(None)
            except (OSError,EOFError):
                pass
            x['p'].join(timeout=15)
            x['pipe'].close()
        def problem(recv):
            task=recv.get('task')
            if task:
                failed[task]+=1
                if recv['error'] not in ('MemoryError','OSError','PermissionError') or failed[task]>1:
                    blocked.add(task)
            errors.append(recv)
            storage.atomic_write(v.path('training','progress','failures-'+str(trial.attempt)+'.json'),errors)
            w.emit('worker_error',task=task,error=recv.get('error'),reason=recv.get('trace','')[-440:])
        def pending_load():
            total=0
            for x in pool.values():
                if x['loading']:
                    total+=255
                elif x.get('task'):
                    label,k=x['task']
                    total+=max(0,budget(k,sizes[label])-x['peak'])
            return total
        def resources():
            return int(meter.snapshot()['system_available_physical_bytes']/MIB)-pending_load()
        def choose(worker,available):
            free=resources()-800
            active=Counter(k for _,k in (*running,*external))
            cand=[]
            for label,k in available:
                if budget(k,sizes[label])-worker['peak']>free:
                    continue
                if k in NEURAL and not worker['neural'] and sum(x['neural'] for x in pool.values())>=min(2,max_workers):
                    continue
                if k=='terminal' and (active[k] or len(running)>3):
                    continue
                if k=='backward' and active[k]>=3:
                    continue
                if k=='denseforest' and active[k]>=3:
                    continue
                if failed[label,k] and len(running)>2:
                    continue
                if k=='individual' and active[k]:
                    continue
                value=priorities((label,k),sizes)[0]/(active[k]+1)**1.25
                # Start useful independent paths while the two longest families run.
                if k in ('context','intraday','paired') and not active[k]:
                    value*=2.65
                if k=='individual':
                    value*=15
                if worker['neural']:
                    value*=30 if k in NEURAL else .3
                if k=='intraday' and label.startswith('etf_'):
                    value*=1.4
                if k==worker.get('previous'):
                    value*=1.12
                if (label,k) in resuming and not failed[label,k]:
                    value*=1000.
                cand.append((value,label,k))
            return max(cand)[1:] if cand else None
        w.emit('queue',attempt=trial.attempt,tasks=len(units),reused=len(done),external=external)
        try:
            while True:
                remaining=current()
                if not remaining and not running and not external:
                    break
                if shutil.disk_usage(w.scope()).free<w.RESERVE+3*2**30:
                    raise OSError('V3 shared disk reserve')
                if len(pool)+len(external)<max_workers and remaining and resources()>1440 and len(running)+len(remaining)>len(pool):
                    if sum(1 for x in pool.values() if x['loading'])<2:
                        spawn()
                idle=[]
                for i,x in list(pool.items()):
                    if not x['loading'] and not x.get('task'):
                        remaining=current()
                        unit=choose(x,remaining)
                        if unit:
                            running[unit]=i
                            x.update(task=unit,neural=x['neural'] or unit[1] in NEURAL)
                            x['pipe'].send(unit)
                        else:
                            idle.append(i)
                if len(idle)>1 or idle and (resources()<950 or not running and not remaining):
                    for i in idle[1 if resources()>950 and remaining else 0:]:
                        close_slot(i)
                state=progress()
                if not pool and not remaining and not external:
                    break
                if started>max_workers+len(done)+20:
                    raise RuntimeError('Repeated worker startup failures')
                if not pool and (resources()<1440 or len(external)>=max_workers or not remaining):
                    from threading import Event
                    Event().wait(20)
                    continue
                for channel in wait([x['pipe'] for x in pool.values()],timeout=4):
                    i=next(i for i,x in pool.items() if x['pipe']==channel)
                    x=pool[i]
                    try:
                        msg=x['pipe'].recv()
                    except (OSError,EOFError):
                        msg=dict(ok=False,task=x.get('task'),error='UnexpectedExit',trace='No completed worker response')
                    if msg.get('ready'):
                        x.update(loading=False,peak=max(200,int(msg['resources']['job_peak_commit_bytes']/MIB)))
                        continue
                    unit=x.get('task')
                    if unit:
                        running.pop(unit)
                    if not msg.get('ok'):
                        problem(msg)
                        close_slot(i)
                        if len(errors)>=8 and len(done)<8:
                            raise RuntimeError('Investigate compatibility worker failures')
                        continue
                    if msg['task']!=unit or not (msg['result'].get('complete') or msg['result'].get('reason')):
                        raise ValueError('Uncommitted completion')
                    result=msg['result']
                    done[unit]=result
                    counts.update(completed=1,fits=result.get('fits',0),new_fits=result.get('new_fits',0),
                                  bytes=result.get('new_bytes',0))
                    x.update(task=None,previous=unit[1],peak=int(msg['resources']['job_peak_commit_bytes']/MIB),age=x['age']+1)
                    if len(done)%10==0 or len(done)<=6:
                        w.emit('unit',done=len(done),task=unit,seconds=result.get('elapsed_s'),new=result.get('new_fits'),
                               resources=meter.snapshot())
                    if x['age']>=35 or x['peak']>1650:
                        close_slot(i)
        finally:
            for i in list(pool):
                if not pool[i].get('task'):
                    close_slot(i)
        trial.result=progress()
        w.emit('queue_end',**trial.result)
        if blocked or len(done)!=len(units):
            raise RuntimeError('Unfinished compatibility units')
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--workers',type=int,choices=range(1,13),default=8)
    p.add_argument('--external-xlk',action='store_true')
    p.add_argument('--attach-interrupted',type=int,default=0)
    args=p.parse_args()
    run(args.workers,[('XLK','intraday')] if args.external_xlk else [],args.attach_interrupted)
