"""Back-pressure for the V3 queue. Do not weaken the project high-water or disk checks."""
from contextlib import contextmanager
from time import monotonic
from threading import Event
import gc,os,shutil
from . import t4_wide as w,t4_v3 as v,study
from .t4_research_ten_hooks import temporary

MIB=2**20
def headroom(meter,minimum):
    while True:
        state=meter.snapshot()
        if shutil.disk_usage(w.scope()).free<w.RESERVE:
            raise OSError('T4 disk reserve')
        if state['system_available_physical_bytes']>=minimum*MIB:
            return
        Event().wait(7)

@contextmanager
def throttle(common,slot=0):
    guard=w.guard
    events=dict(pauses=0,seconds=0.)
    def checked(meter,limit=3*1024**3):
        state=meter.snapshot()
        if state.get('job_peak_commit_bytes',limit+1)>limit:
            return guard(meter,limit)
        free=state['system_available_physical_bytes']
        if free<960*MIB:
            begin=monotonic()
            common.maps.clear()
            gc.collect()
            events['pauses']+=1
            while True:
                delay=monotonic()-begin
                floor=1200+(int(slot)%5)*65 if delay<12 else 890+(int(slot)%5)*40 if delay<75 else 680+(int(slot)%5)*23
                if meter.snapshot()['system_available_physical_bytes']>=floor*MIB:
                    break
                if shutil.disk_usage(w.scope()).free<w.RESERVE:
                    raise OSError('Development disk reserve')
                Event().wait(2.1+.13*(int(slot)%5))
            events['seconds']+=monotonic()-begin
        return guard(meter,limit)
    with temporary(w,'guard',checked):
        yield events

@contextmanager
def empty_parent(bk,k):
    # Compatibility groups with no eligible securities have a signed design and 0 rows,
    # but no database of fits. The chain head in this case is the initial null head.
    if bk.n or k not in ('candidates','terminal'):
        yield
        return
    from . import t4_v3_store as disk,storage
    complete=disk.complete
    def checked(label,group):
        x=complete(label,group)
        if label==bk.label and group=='intraday' and x:
            matches=dict(source=storage.digest(bk.commits),label=label,group=group,cutoff=w.END,
                         origins=0,fits=0,rows=0,reason='no eligible data')
            if (not x.get('design') or x.get('head') is not None or any(x.get(a)!=z for a,z in matches.items())):
                raise ValueError('Incompatible empty intraday release')
            return {**x,'head':None}
        return x
    with temporary(disk,'complete',checked):
        yield

@contextmanager
def applying(bk,k,slot=0):
    from . import t4_v3_moments as moments,t4_v3_runtime as runtime,t4_v3_rollout as rollout,t4_v3_terminal as terminal
    with throttle(bk.common,slot) as waits, runtime.bound(bk,k), moments.restoring(k),terminal.bind(bk,k),rollout.applying(bk,k),empty_parent(bk,k):
        yield waits

def resume(tasks):
    meter=v.JobMeter()
    headroom(meter,1450)
    from . import t4_v3_bank as bank,t4_v3_classic as classic
    from . import t4_v3_store as disk
    config=classic.optimizers()
    common=bank.Shared()
    for label,k in tasks:
        if disk.complete(label,k):
            continue
        headroom(meter,1210 if k!='individual' else 1350)
        bk=bank.Bank(common,label)
        with applying(bk,k) as waits:
            result=classic.execute(bk,k,config,meter,worker='retry-'+label+'-'+k)
            w.emit('recovered',**result,pressure=waits)
        del bk
        common.maps.clear()
        gc.collect()

if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('task',nargs='+')
    args=p.parse_args()
    if len(args.task)%2:
        raise ValueError('Expected cohort and phase pairs')
    resume(list(zip(args.task[::2],args.task[1::2])))
