"""Fill previously absent regular sessions when a UTC file also contains next-month extended-hours records."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import date,timedelta
from tickmark import storage,study,t4_wide as w
from tickmark.resources import JobMeter
from tickmark.t4_sector import single_writer
from tickmark.t4_research_ten_hooks import temporary
from tools import t4_tech_market as market

LAST='2025-12'
NEXT=market.blocks.month_end
ORIGINAL=market.bounded


def contract():
    base,source=market.contract()
    spec=dict(protocol=dict(market.RULE,stage='strict calendar month from physically pre-cutoff archive plus one UTC day',
            physical='the original Remote whitelist and full row-group bounds must pass. Never admit a mixed cutoff group.',
            logical='exact requested UTC calendar month only. Discard after-hours next-month records. No original replacement.'),
            input=dict(source=source),code=storage.file_hash(__file__))
    return base,source,spec,storage.digest(spec)


def allowed_upper(month):
    upper=NEXT(month)
    if upper>=w.END:
        raise ValueError('Will not extend through the development cutoff')
    return (date.fromisoformat(upper)+timedelta(days=1)).isoformat()


def select(r,i,names,spans,start,stop):
    actual=NEXT(start[:7])
    if (i not in r.admit or r.excluded or not r.admit[i][1]<stop<=w.END or
            actual>=w.END or stop!=allowed_upper(start[:7])):
        raise ValueError('Excluded ETF row group')
    return ORIGINAL(r,i,names,spans,start,actual)


def verified(base,key,month,names,full=True):
    m=market.verify(base,key,'months',month,names,full)
    end=NEXT(month)
    if m['high']!=allowed_upper(month) or any(x['last']>=end for x in m['observed'].values()):
        raise ValueError('Observed a record outside the requested month')
    if m['source'].get('excluded'):
        raise ValueError('Mixed-boundary packet')
    return m


def deliver(binding,only,workers):
    base,original,spec,key=contract()
    meter=JobMeter()
    with study.track(w.scope(),'fit',dict(spec,selection=only,calendar=binding,workers=workers)) as trial:
        tasks=market.jobs(base,original,'months',binding)
        if not set(only)<=set(tasks) or any(m>=LAST for m in only) or len(set(only))!=len(only):
            raise ValueError('Ineligible supplemental months')
        w.emit('utc_fill',attempt=trial.attempt,market=key,requested=len(only))
        def fetch(m):
            names=tasks[m]
            p=market.destination(key,'months',m)
            if market.destination(original,'months',m).exists():
                return dict(original=1)
            with single_writer(w.path('training','locks',key,'months',m)):
                w.guard(meter)
                created=storage.publish(p,lambda tmp:market.fetch(tmp,base,key,'months',m,names))
                v=verified(base,key,m,names)
                return dict(rows=sum(d['rows'] for d in v['observed'].values()),
                            added=storage.tree_bytes(p) if created else 0,received=v['source'].get('received',0) if created else 0,
                            receipt=storage.file_hash(p/'manifest.json'))
        valid={}
        fails={}
        with (temporary(market.blocks,'month_end',allowed_upper),temporary(market,'bounded',select),
              ThreadPoolExecutor(max_workers=workers) as pool):
            jobs={pool.submit(fetch,m):m for m in only}
            for handle in as_completed(jobs):
                name=jobs[handle]
                try:
                    valid[name]=handle.result()
                except Exception as ex:
                    fails[name]=[type(ex).__name__,str(ex)[:144]]
                w.emit('utc_progress',month=name,done=len(valid),failed=fails.get(name))
        totals=Counter()
        for item in valid.values():
            totals.update({k:v for k,v in item.items() if k!='receipt'})
        trial.result=dict(market=key,new_fits=0,new_bytes=totals['added'],completed=valid,failed=fails,
                          counts=totals,resources=meter.snapshot())
        w.emit('utc_end',attempt=trial.attempt,failed=fails,**totals)
        if fails:
            raise RuntimeError('One or more public deliveries need a bounded retry')


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('binding')
    cli.add_argument('--only',nargs='+',required=True)
    cli.add_argument('--workers',type=int,choices=range(1,5),default=2)
    args=cli.parse_args()
    deliver(args.binding,args.only,args.workers)
