"""Run a finite set of the registered T4 fits with bounded Windows process concurrency."""
from argparse import ArgumentParser
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from time import monotonic, sleep
import json
import os
import re
import shutil
import subprocess
import sys

from tickmark.resources import JobMeter

# Memory headroom in MiB, based on representative sector folds and larger stock counts.
TABLE={
 'context':('context',415), 'intraday':('two',520),'pilot15':('two',325),
 'candidates':('candidates',765),'smooth':('four',525),'forest':('four',405),
 'denseforest':('four',580),'sequence':('four',710),'densesequence':('four',800),
 'pairedseq':('four',735),'densepairedseq':('four',850),'legacy':('classic',325),
 'paired':('classic',585),'window':('classic',440),
 'backward':('backward',725),'backward2y':('backward',725),'backward3y':('backward',725)}
ORDER=('XLK','XLV','XLF','XLY','XLI','XLC','XLE','XLP','XLB','XLRE','XLU')
MIB=1024**2


def emit(event,**values):
    print(json.dumps(dict(event=event,**values),ensure_ascii=True),flush=True)


def worker(tape,group,sector,verify):
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',
             MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    args=[sys.executable,'-B','-u','-m','tickmark.t4_wide_run',tape,TABLE[group][0],group,sector]
    tail=deque(maxlen=14)
    start=monotonic()
    final=None
    attempt=None
    with subprocess.Popen(args,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,encoding='utf-8',errors='replace',
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as p:
        for line in p.stdout:
            tail.append(line.rstrip())
            if not line.startswith('{'):
                continue
            try:
                record=json.loads(line)
            except ValueError:
                continue
            if record.get('event')=='registered':
                attempt=record['attempt']
                emit('registered',group=group,sector=sector,pid=p.pid,attempt=attempt,design=record['design'])
            if record.get('event')=='done':
                final=record
        status=p.wait()
    if status or not final:
        why='\n'.join(tail)[-1500:]
        # Only requeue a run interrupted specifically by low available physical memory.
        found=re.search(r"MemoryError: .*?'system_available_physical_bytes': (\d+)",why)
        if found and int(found.group(1))<512*MIB:
            return 'pressure',attempt,why
        return 'failed',attempt,why
    if verify and (final['fits']!=0 or final['added']!=0):
        return 'failed',attempt,'Unexpected new fit or output in verification'
    return 'ok',attempt,dict(fits=final['fits'],bytes=final['added'],
            peak_mib=final['resources']['job_peak_commit_bytes']//MIB,seconds=round(monotonic()-start,1))


def estimate(key):
    group,sector=key
    mb=TABLE[group][1]
    if group.startswith('backward'):
        if sector in ('XLK','XLV'):
            return 1280
        if sector in ('XLF','XLI','XLY'):
            return 1030
    if sector in ('XLRE','XLB','XLU','XLP','XLC','XLE'):
        return max(320,int(mb*.83))
    return mb


def main():
    p=ArgumentParser()
    p.add_argument('tape')
    p.add_argument('groups',nargs='+',choices=tuple(TABLE))
    p.add_argument('--sectors',nargs='+',choices=ORDER,default=ORDER)
    p.add_argument('--workers',type=int,default=5,choices=range(1,10))
    p.add_argument('--check',action='store_true')
    p.add_argument('--reserve',type=int,default=760)
    args=p.parse_args()
    if (not re.fullmatch('[a-f0-9]{64}',args.tape) or len(args.groups)!=len(set(args.groups))
        or len(args.sectors)!=len(set(args.sectors)) or args.reserve<640):
        raise ValueError('Invalid T4 batch')
    meter=JobMeter()
    tasks=[(g,s) for s in args.sectors for g in args.groups]
    started=monotonic()
    ok,failed={},{}
    active={}
    delay={}
    retries={}
    pool=ThreadPoolExecutor(max_workers=args.workers)
    last_status=0
    emit('batch',pid=os.getpid(),tasks=len(tasks),max_workers=args.workers,groups=args.groups,sectors=args.sectors)
    while tasks or active:
        finished=[f for f in active if f.done()]
        for f in finished:
            key=active.pop(f)
            state,attempt,why=f.result()
            if state=='pressure' and retries.get(key,0)<3:
                retries[key]=retries.get(key,0)+1
                delay[key]=monotonic()+90*retries[key]
                tasks.append(key)
            elif state=='ok':
                ok[key]=attempt
            else:
                failed[key]=attempt
            emit(state,group=key[0],sector=key[1],attempt=attempt,detail=why,remaining=len(tasks)+len(active))
        available=meter.snapshot()['system_available_physical_bytes']//MIB
        space=shutil.disk_usage(Path.cwd()).free//1024**3
        busy=list(active.values())
        candidate=None
        if space<21:
            if not active:
                raise OSError('Insufficient development storage')
        elif len(busy)<args.workers:
            for key in list(tasks):
                g,s=key
                if delay.get(key,0)>monotonic():
                    continue
                if g=='candidates' and 'intraday' in args.groups:
                    if ('intraday',s) in failed:
                        failed[key]='missing upstream'
                        tasks.remove(key)
                        continue
                    if ('intraday',s) not in ok:
                        continue
                if not args.check:
                    if g.startswith('backward') and sum(h.startswith('backward') for h,t in busy)>=3:
                        continue
                    if ('seq' in g or g=='candidates') and sum(('seq' in h or h=='candidates') for h,t in busy)>=2:
                        continue
                expected=250 if args.check else estimate(key)
                if available>=args.reserve+expected:
                    candidate=key
                    break
        if candidate is not None:
            tasks.remove(candidate)
            f=pool.submit(worker,args.tape,*candidate,args.check)
            active[f]=candidate
            sleep(2 if args.check else 7)
            continue
        if monotonic()-last_status>600 and tasks:
            last_status=monotonic()
            emit('resource',available_mib=available,free_gib=space,active=busy,queued=len(tasks))
        if active:
            wait(active,timeout=45,return_when=FIRST_COMPLETED)
        elif tasks:
            sleep(45)
    pool.shutdown()
    emit('batch_end',completed=len(ok),failed=[(*k,v) for k,v in failed.items()],
         retries=sum(retries.values()),seconds=round(monotonic()-started,1))
    if failed:
        raise SystemExit(1)


if __name__=='__main__':
    main()
