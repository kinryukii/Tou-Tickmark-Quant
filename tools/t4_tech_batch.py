"""Finite technology queue. Reuse the registered T4 CLIs and their fold-level checkpoints."""
from argparse import ArgumentParser
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from contextlib import closing
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from time import monotonic,sleep

from tickmark import storage,study,t4_tech_inputs as groups,t4_wide as w,t4_tech_clock as clock
from tickmark.t4_sector import single_writer
from tickmark.resources import JobMeter
from tools.t4_wide_batch import emit,MIB,TABLE

FAMILIES=groups.book.GROUPS
PHASES=(*FAMILIES,'terminal','ledger','score')
PRIORITY=('backward','denseforest','intraday','context','densesequence','densepairedseq',
          'candidates','smooth','paired','legacy','pilot15','window')
assert set(PRIORITY)==set(FAMILIES)
FINISH={'done':('fits','added'),'all_history_done':('new_fits','added'),
        'settlement_end':(None,'bytes'),'scores_end':(None,'bytes')}


def directory(opening=False):
    return w.path('training','progress',clock.NAME if opening else groups.NAME)


def slug(item):
    return '/'.join(item)


def entry(attempt):
    path=w.scope()/'research_trials.sqlite3'
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=30)) as db:
        result=db.execute("""SELECT a.status, a.result, a.design_id, json_extract(d.spec,'$.protocol.family'),
                     json_extract(d.spec,'$.input.projection.binding'), json_extract(d.spec,'$.input.projection.theme')
                     FROM attempts a JOIN designs d ON d.id=a.design_id WHERE a.id=?""",(attempt,)).fetchone()
    if result is None:
        raise ValueError('Missing attached T4 attempt')
    status,answer,design,phase,key,name=result
    if status=='completed':
        data=json.loads(answer)
        if data.get('phase') or 'by_sector' not in data or set(data['by_sector'])!={groups.PARENT}:
            raise ValueError('Prefix alone cannot count as a full fit')
        detail=dict(attempt=attempt,design=design,new_fits=data['new_fits'],new_bytes=data['new_bytes'],resources=data['resources'])
    else:
        detail=dict(attempt=attempt,design=design,why=answer)
    return (name,phase),key,status,detail


def terminal_receipt(attempt,design,binding,theme):
    """The final console event has counts, while the committed study has the job meter."""
    path=w.scope()/'research_trials.sqlite3'
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=30)) as db:
        rec=db.execute("""SELECT a.result,json_extract(d.spec,'$.input.projection'),
                      json_extract(d.spec,'$.input.parent') FROM attempts a JOIN designs d ON d.id=a.design_id
                      WHERE a.id=? AND a.design_id=? AND a.status='completed' AND d.stage='fit'
                      AND json_extract(d.spec,'$.protocol.target')='T4'
                      AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
                      AND json_extract(d.spec,'$.protocol.opening.first_decision')=?
                      AND json_extract(d.spec,'$.protocol.stage')='108 end-of-history fit only'""",
                      (attempt,design,w.END,clock.FIRST)).fetchone()
    if not rec:
        raise ValueError('Missing signed opening terminal receipt')
    result,source,parent=json.loads(rec[0]),json.loads(rec[1]),rec[2]
    source_key=source.get('index',source.get('binding'))
    name=source.get('name',source.get('theme'))
    sector=theme if 'index' in source else groups.PARENT
    if (name!=theme or source_key!=binding or result['fit']!=design or
        set(result['by_sector'])!={sector} or not result.get('resources')):
        raise ValueError('Mismatched terminal owner')
    state=result['by_sector'][sector]
    root=w.path('training','fits',design,sector)
    receipt=root/'complete.json'
    if storage.file_hash(receipt)!=state['receipt']:
        raise ValueError('Changed terminal receipt')
    proof=storage.read(receipt)
    if (proof['fit']!=design or proof['sector']!=sector or proof['original']!=parent or
        proof['parameters']!=state['parameters'] or set(proof['parts'])!={'r1_buy','r1_sell','r2_buy','r2_sell'}):
        raise ValueError('Incomplete terminal proof')
    total=0
    for part,item in proof['parts'].items():
        folder=root/part
        if storage.file_hash(folder/'manifest.json')!=item['sha256']:
            raise ValueError('Changed terminal part')
        seal=w.verify(folder,storage.digest([design,sector,part,proof['parent']]))
        total+=seal['models']
    if total!=proof['parameters']:
        raise ValueError('Terminal parameter count changed')
    return dict(attempt=attempt,design=design,new_fits=result['new_fits'],new_bytes=result['new_bytes'],
                resources=result['resources'],parameters=total,receipt=state['receipt'])


def child(binding,item,check,live,opening=False):
    theme,phase=item
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',BLIS_NUM_THREADS='1')
    tail=deque(maxlen=12)
    complete=False
    command='tickmark.t4_tech_open' if opening else 'tickmark.t4_tech'
    with subprocess.Popen([sys.executable,'-B','-u','-m',command,binding,theme,phase],
            env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',
            errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
        live['pid']=proc.pid
        for line in proc.stdout:
            tail.append(line.strip()[-600:])
            if not line.startswith('{'):
                continue
            try:
                record=json.loads(line)
            except ValueError:
                continue
            event=record.get('event')
            if event in ('registered','all_history','evaluation','scores'):
                live.update(attempt=record['attempt'],design=record.get('design',record.get('key',record.get('identity'))))
            if event=='sector_progress':
                live.update(fold=record['fold'],of=record['total'],current=record['origin'],
                            peak=record['peak']//MIB,elapsed=record['elapsed'])
            if event in FINISH:
                left,right=FINISH[event]
                live.update(new_fits=record[left] if left else 0,new_bytes=record[right])
                if event!='all_history_done' or 'resources' in record:
                    live['resources']=record['resources']
                complete=True
        code=proc.wait()
    if code or not complete:
        why='\n'.join(tail)[-1600:]
        live['why']=why
        if 'MemoryError' in why and 'system_available_physical_bytes' in why:
            return 'pressure'
        return 'failed'
    if phase=='terminal' and opening:
        receipt=terminal_receipt(live['attempt'],live['design'],binding,theme)
        if any(receipt[k]!=live[k] for k in ('new_fits','new_bytes')):
            raise ValueError('Terminal event differs from committed result')
        live.update(receipt)
    if check and (live['new_bytes'] or live['new_fits']):
        live['why']='Increment in identical-version verification'
        return 'failed'
    return 'completed'


def estimate(item,counts,check):
    if check:
        return 375
    t,g=item
    n=counts[t]
    if g=='terminal':
        return 480+int(n*.061)
    if g=='ledger':
        return 380+int(n*.007)
    if g=='score':
        return 480+int(n*.011)
    if g=='backward':
        return 340+int(n*.016)
    if g in ('candidates','densepairedseq','densesequence'):
        return 585+int(n*.012)
    return max(315,min(TABLE[g][1],315+int(n*.011)))


def terminal_growth(need,*,technology):
    # Prior workers may have no estimate. Keep the full-history peak isolated in
    # that case until the next heartbeat releases it. No running job is stopped.
    if need is None:
        return float('inf')
    return max(0,need-(240 if technology else 300))


def prerequisites(item):
    t,g=item
    if g in ('candidates','terminal'):
        return [(t,'intraday')]
    if g=='ledger':
        return [(t,f) for f in FAMILIES]
    if g=='score':
        return [(t,'ledger')]
    return []


def read_status(path):
    """Allow atomic replacement while another Windows queue reads the previous file."""
    if os.name!='nt':
        return storage.read(path)
    import _winapi,msvcrt
    share_read,share_write,share_delete=1,2,4
    handle=_winapi.CreateFile(str(path),_winapi.GENERIC_READ,share_read|share_write|share_delete,
                              0,_winapi.OPEN_EXISTING,0,0)
    try:
        fd=msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise
    with os.fdopen(fd,'rb') as file:
        return json.load(file)


def finished_workers(live):
    """A reused PID does not keep a completed or failed T4 attempt in the slot count."""
    pairs={(v['attempt'],v['design']) for v in live.values() if v.get('attempt') and v.get('design')}
    if not pairs:
        return set()
    uri=(w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro'
    with closing(sqlite3.connect(uri,uri=True,timeout=20)) as db:
        return {i for i,key in pairs if db.execute("""SELECT 1 FROM attempts a JOIN designs d ON a.design_id=d.id
          WHERE a.id=? AND a.design_id=? AND a.status IN ('completed','failed')
          AND json_extract(d.spec,'$.protocol.target')='T4'
          AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?""",(i,key,w.END)).fetchone()}


def status_write(path,state):
    # A reader can briefly block atomic replacement on Windows. The worker pool must
    # keep draining its own pipes and retry the same checkpoint, not lose its heartbeat.
    for i in range(8):
        try:
            return storage.atomic_write(path,state)
        except PermissionError as exc:
            if i==7 or getattr(exc,'winerror',None) not in (None,5,32,33):
                raise
            sleep(min(.05*2**i,1.0))


def linked_jobs(main,binding,numbers,now):
    """Only observe the exact already running assignments of an unresponsive primary."""
    live=main['live']
    if (main['binding']!=binding or main['phase']!='running' or main['check'] or
        (now-datetime.fromisoformat(main['updated'])).total_seconds()<210 or
        not numbers or len(set(numbers))!=len(numbers) or len(numbers)!=len(live) or
        set(numbers)!={v.get('attempt') for v in live.values()}):
        raise ValueError('Expected exact unrefreshed primary assignments')
    selected=[]
    for n in numbers:
        it,key,status,data=entry(n)
        saved=live.get(slug(it))
        if (key!=binding or not saved or saved['attempt']!=n or not saved.get('pid') or
            saved.get('design')!=data['design'] or it[1] not in FAMILIES or status not in ('started','completed')):
            raise ValueError('Linked job identity changed')
        selected.append(it)
    return selected


def follow_restore(previous,base_items,all_items):
    names=list(map(slug,base_items))
    if (previous['phase']=='complete' and previous['items']==names and not previous['live']
        and not previous['failed'] and not previous['queued'] and set(previous['completed'])==set(names)):
        return
    if (previous.get('observe_only') and previous['items']==list(map(slug,all_items)) and
        set(names)<=set(previous['completed']) and not previous['failed'] and not previous['queued']):
        return
    raise ValueError('Only a completed ahead queue can be extended by monitoring')


def run(args):
    meter=JobMeter()
    m,details=groups.verify(args.binding)
    opening=details['protocol'].get('opening')==clock.POLICY
    if not opening and 'opening' in details['protocol']:
        raise ValueError('Clock mismatch')
    counts={t:m['coverage'][t]['train_stock_days'] for t in groups.THEMES}
    if opening:
        counts[groups.PARENT]=m['coverage']['parent']['train_stock_days']
    if min(counts.values())<=0:
        raise ValueError('Record missing themes before running the queue')
    themes=sorted(counts,key=counts.get,reverse=True)
    if args.only:
        themes=[t for t in themes if t in args.only]
        if set(themes)!=set(args.only):
            raise ValueError('Invalid cohort selection')
    priority=PRIORITY
    if opening:
        priority=('denseforest','backward','intraday','context','densesequence','densepairedseq',
                  'candidates','smooth','paired','legacy','pilot15','window')
    items=[(t,g) for g in (*priority,'terminal','ledger','score') for t in themes]
    if opening and groups.PARENT in themes:
        pinned=[(groups.PARENT,g) for g in ('backward','denseforest')]
        items=pinned+[it for it in items if it not in pinned]
    base=directory(opening)
    follow=bool(args.ahead and args.attach)
    if args.ahead:
        # A finite partial run of the same keyed fits. The full queue validates and reuses them.
        if not opening or args.check or args.only or (follow and not args.resume):
            raise ValueError('Ahead applies to new independent opening fits only')
        early=[(t,g) for g in ('intraday','context') for t in themes]
        primary=(groups.PARENT,'context')
        items=[primary]+[it for it in early if it!=primary]
        supervisor=read_status(base/'resume.json')
        if (supervisor['phase']!='running' or supervisor['binding']!=args.binding
            or any(slug(it) not in supervisor['queued'] for it in items if not args.resume)):
            raise ValueError('Expected these new fits to be pending in the primary queue')
        if follow:
            base_items=items
            items=items+linked_jobs(supervisor,args.binding,args.attach,datetime.now(timezone.utc))
            if len(items)!=len(set(items)):
                raise ValueError('Duplicate link to a completed ahead item')
    spec=dict(protocol=dict(target='T4',design=clock.NAME if opening else groups.NAME,stage='bounded execution and evidence verification',
                cutoff_exclusive=w.END,check=args.check,threads=1,workers=args.workers,reserve_mib=args.reserve,
                attached=args.attach,items=items,profile=m['profile'],parent=details['input']['parent_fits'],
                primary='existing T4 thresholds, no outcome-based scheduling or parameter changes'),
              input=dict(binding=args.binding),code=dict(w.pipeline._implementation('t4_tech','t4_tech_scope'),
                                                    controller=storage.file_hash(__file__)))
    if opening:
        spec['code'].update(w.pipeline._implementation('t4_tech_open','t4_tech_open_bank','t4_tech_time_rules','t4_tech_clock'))
        spec['protocol']['opening']=clock.POLICY
    if args.ahead:
        spec['protocol']['early_dispatch_for']=supervisor['trial']
        if follow:
            spec['protocol'].update(observe_only=True,stage='observe verified active fits while primary heartbeat is stale',
                                     previous_heartbeat=supervisor['updated'])
    shared=opening and not args.check and not follow
    if shared:
        from types import SimpleNamespace
        from tools import t4_tech_full as dispatch
        mode=SimpleNamespace(mode='ahead' if args.ahead else 'resume',slots=16)
        capacity=dispatch.Capacity()
        spec['protocol'].update(slots=mode.slots,shared=dispatch.ACTIVE)
        spec['code']['capacity']=storage.file_hash(dispatch.__file__)
    lock='ahead-lock' if args.ahead else 'verify-lock' if args.check else 'fit-lock'
    with single_writer(base/lock),study.track(w.scope(),'fit',spec) as trial:
        statefile=base/('ahead.json' if args.ahead else 'verify.json' if args.check else 'resume.json')
        started=monotonic()
        old={}
        if args.resume:
            old=read_status(statefile)
            if old['binding']!=args.binding or old['check']!=args.check:
                raise ValueError('Resume binding changed')
            if follow:
                follow_restore(old,base_items,items)
            elif old['items']!=list(map(slug,items)):
                raise ValueError('Resume scope changed')
        done={k:v for k,v in old.get('completed',{}).items()}
        failed={}
        prior=old.get('previous',[])+([dict(attempt=old['trial'],failed=old.get('failed',{}))] if old else [])
        live={}
        attached={}
        futures={}
        delays={}
        retries=Counter()
        for n in args.attach:
            it,binding,status,d=entry(n)
            if follow and slug(it) in done and done[slug(it)].get('attempt')==n and status=='completed':
                continue
            if binding!=args.binding or it not in items or slug(it) in done or it in attached:
                raise ValueError('Unexpected attached attempt')
            attached[it]=n
        pending=[s for s in items if s not in attached and slug(s) not in done]
        if follow and pending:
            raise ValueError('Observation cannot start workers')
        last=0
        last_new=0
        def snapshot(phase):
            resources=meter.snapshot()
            state=dict(binding=args.binding,trial=trial.attempt,check=args.check,phase=phase,pid=os.getpid(),
               updated=datetime.now(timezone.utc).isoformat(),started=old.get('started',starttime),
               parent=m['parent'],profile=m['profile'],items=list(map(slug,items)),previous=prior,
               completed=done,failed=failed,
               live={slug(k):dict(v,need=estimate(k,counts,False)) if shared else dict(v) for k,v in live.items()},
               queued=list(map(slug,pending)),retries={slug(k):v for k,v in retries.items()},resources=resources,
               reserve_mib=args.reserve,workers=args.workers,available_mib=resources['system_available_physical_bytes']//MIB,
               free_gib=shutil.disk_usage(base).free//1024**3,
               scope='T4 XLK themes. Development only <2026-01-01. Held-out data and accounts excluded.',
               resume='tools.t4_tech_batch '+args.binding+(' --ahead' if args.ahead else ' --check' if args.check else '')+' --resume')
            if follow:
                state.update(observe_only=True,primary=supervisor['trial'],linked=list(args.attach))
                if phase=='running':
                    current=read_status(base/'resume.json')
                    age=(datetime.now(timezone.utc)-datetime.fromisoformat(current['updated'])).total_seconds()
                    if current['trial']!=supervisor['trial'] or age<210:
                        state['phase']='observing'
                state['resume']+=' --attach '+' '.join(map(str,args.attach))
            status_write(statefile,state)
            return state
        def finish(key,status,d):
            if status=='completed':
                done[slug(key)]=d
            elif status=='pressure' and retries[key]<4:
                retries[key]+=1
                prior.append(dict(item=slug(key),pressure=d))
                delays[key]=monotonic()+retries[key]*90
                pending.append(key)
            else:
                failed[slug(key)]=d
            emit(status,item=slug(key),attempt=d.get('attempt'),finished=len(done),failed=len(failed),
                 seconds=round(d.get('resources',{}).get('elapsed_s',0)),why=d.get('why','')[-260:] if d.get('why') else '')
        starttime=datetime.now(timezone.utc).isoformat()
        emit('batch',attempt=trial.attempt,items=len(items),checking=args.check,pid=os.getpid())
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            while pending or attached or futures:
                for it,n in list(attached.items()):
                    _,_,status,d=entry(n)
                    if status=='started':
                        p=w.path('training','progress',str(n)+'.json')
                        if p.is_file():
                            saved=read_status(p)
                            d.update({k:saved[k] for k in ('fold','of','current') if k in saved})
                        if follow:
                            d.update(pid=supervisor['live'][slug(it)]['pid'],owner=supervisor['trial'])
                        live[it]=d
                    else:
                        del attached[it]
                        live.pop(it,None)
                        finish(it,status,d)
                for f in [v for v in futures if v.done()]:
                    it=futures.pop(f)
                    d=live.pop(it)
                    try:
                        status=f.result()
                    except Exception as exc:
                        status='failed'
                        d['why']=str(exc)[:400]
                    finish(it,status,d)
                for it in list(pending):
                    if any(slug(x) in failed for x in prerequisites(it)):
                        pending.remove(it)
                        failed[slug(it)]=dict(why='unavailable upstream')
                state=snapshot('running')
                now=monotonic()
                if now-last>600:
                    emit('resources',done=len(done),open=len(live),pending=len(pending),available_mib=state['available_mib'],
                         free_gib=state['free_gib'])
                    last=now
                if state['free_gib']<21 and not live:
                    raise OSError('Insufficient D volume')
                candidate=None
                if (state['free_gib']>=21 and len(live)<args.workers and now-last_new>=(4 if args.check else 11)
                        and (not shared or capacity.available(mode,len(live),now))):
                    names=[g for _,g in live]
                    if not args.check:
                        # Reserve headroom for pending increases in full-history memory use.
                        ramp=sum(terminal_growth(estimate(j,counts,False),technology=True)
                                 for j in live if j[1]=='terminal')
                        if shared:
                            ramp+=capacity.pending_mib
                        if opening:
                            ramp+=sum(max(0,estimate(j,counts,False)-int(v.get('peak',180))) for j,v in live.items() if j[0]==groups.PARENT and j[1]=='backward')
                    else:
                        ramp=0
                    for key in pending:
                        theme,g=key
                        if delays.get(key,0)>now or any(slug(j) not in done for j in prerequisites(key)):
                            continue
                        if not args.check:
                            if 'terminal' in names and g=='terminal':
                                continue
                            if g=='backward' and names.count(g)>=(3 if opening else 2):
                                continue
                            if ('seq' in g or g=='candidates') and sum(('seq' in h or h=='candidates') for h in names)>=2:
                                continue
                            if g=='denseforest' and names.count(g)>=(3 if opening else 2):
                                continue
                        if args.ahead:
                            # If the main queue catches up, its single-writer task is responsible for that item.
                            current=read_status(base/'resume.json')
                            if current['binding']!=args.binding or current['trial']!=supervisor['trial']:
                                raise ValueError('Main queue was replaced')
                            if slug(key) not in current['queued']:
                                if slug(key) in current['completed']:
                                    done[slug(key)]=dict(current['completed'][slug(key)],new_fits=0,new_bytes=0)
                                    pending.remove(key)
                                    break
                                if slug(key) in current['failed']:
                                    raise ValueError('Failed main queue item')
                                continue
                        need=estimate(key,counts,args.check)
                        if state['available_mib']>=args.reserve+need+ramp:
                            candidate=key
                            break
                if candidate:
                    if follow:
                        raise RuntimeError('Observation must not launch workers')
                    pending.remove(candidate)
                    live[candidate]={}
                    f=pool.submit(child,args.binding,candidate,args.check,live[candidate],opening)
                    futures[f]=candidate
                    last_new=monotonic()
                    continue
                pause=11 if len(live)<args.workers and pending else 28
                if futures:
                    wait(list(futures),timeout=pause,return_when=FIRST_COMPLETED)
                elif pending or attached:
                    sleep(pause)
        if len(done)+len(failed)!=len(items):
            raise ValueError('Unaccounted work')
        closing_state=snapshot('needs_recovery' if failed else 'complete')
        trial.result=dict(state=statefile,children={k:v.get('attempt') for k,v in done.items()},failed=failed,
             new_fits=0,new_bytes=0,child_fits=sum(v['new_fits'] for v in done.values()),
             child_bytes=sum(v['new_bytes'] for v in done.values()),resources=closing_state['resources'])
        if follow:
            trial.result.update(primary=supervisor['trial'],observed=list(args.attach),
                                child_fits=0,child_bytes=0,dispatched=0)
        emit('batch_end',completed=len(done),failed=list(failed),seconds=round(monotonic()-started))
    return int(bool(failed))


def main():
    p=ArgumentParser()
    p.add_argument('binding')
    p.add_argument('--attach',nargs='*',type=int,default=[])
    p.add_argument('--workers',type=int,default=7,choices=range(1,10))
    p.add_argument('--reserve',type=int,default=850)
    p.add_argument('--only',nargs='+',choices=(*groups.THEMES,groups.PARENT))
    p.add_argument('--ahead',action='store_true',help='start opening intraday and feature-selection fits early while the full run is busy')
    p.add_argument('--check',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.reserve<680 or (a.attach and a.check):
        raise ValueError('Invalid resource request')
    raise SystemExit(run(a))


if __name__=='__main__':
    main()
