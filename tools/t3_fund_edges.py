"""Recover missing ETF archive days around UTC month boundaries, preserving the requested delivery identity."""
from collections import Counter
from datetime import date,timedelta
from time import perf_counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from tickmark import storage,study,t3_long_inputs as li
from tickmark.resources import JobMeter
from tools import t3_fund_blocks as blocks,t3_fund_minutes as funds

RULES=dict(blocks.RULE,stage='edge recovery only at missing requested monthly destinations',
    boundary='UTC row group bounded inside development, max one midnight spill each side; exclude every mixed cutoff group',
    receipt='keep original request, record new delivery engine separately, never replace a delivered archive')


def eligible(month,lo,hi):
    if not '2013-08'<=month<li.END[:7] or not '2013-08-01'<=lo<=hi<li.END:
        return False
    first=month+'-01'
    last=blocks.month_end(month)
    bound=(date.fromisoformat(first)-timedelta(days=1)).isoformat()
    return bound<=lo<=hi<=last and hi>=first and lo<last


def download(tmp,spec,engine):
    request=spec['month']
    remote=funds.Remote(spec['url'])
    raw=[]
    accepted=[]
    try:
        for i,(lo,hi) in sorted(remote.admit.items()):
            if not eligible(request,lo,hi):
                if hi<request+'-01' or lo>=blocks.month_end(request):
                    continue
                raise ValueError('Unexpected UTC spill')
            accepted.append(i)
            t=blocks.get_group(remote,i,spec['symbols'])
            if t is not None:
                raw.append(funds.normalize(t,'timestamp','ticker','finnhub_archive',
                              max(request+'-01',funds.EARLY),blocks.month_end(request)))
    finally:
        remote.session.close()
    if not accepted or set(accepted)!={r['group'] for r in remote.hashes}:
        raise ValueError('No certified physical observation group')
    counts={}
    if raw:
        combined=pa.concat_tables(raw)
        for s in spec['symbols']:
            t=combined.filter(pc.equal(combined['asset'],s))
            if not len(t):
                continue
            f=tmp/(s+'.parquet')
            pq.write_table(t,f,compression='zstd')
            counts[s]=dict(sha256=storage.file_hash(f),rows=len(t),
                         first=pc.min(t['session']).as_py(),last=pc.max(t['session']).as_py())
    proof=remote.proof()
    if any(not eligible(request,*proof['valid'][str(i)]) for i in accepted):
        raise ValueError('Outside admitted UTC range')
    storage.write(tmp/'manifest.json',dict(key=storage.digest(spec),spec=spec,observed=counts,
        source=proof,recovery=dict(engine=engine,groups=accepted,rule=RULES),strict_admission=False))


def run(layout,which,*,through=None,verify=False):
    if which not in ('sector','themes'):
        raise ValueError('Unknown fund group')
    jobs=blocks.early_plan() if which=='sector' else blocks.gap_plan(layout)
    jobs={k:blocks.spec(layout,k,v) for k,v in jobs.items() if not through or k<=through}
    meter=JobMeter()
    engine=storage.file_hash(__file__)
    design=dict(protocol=RULES,engine=engine,deliveries={k:storage.digest(v) for k,v in jobs.items()})
    with study.track(li.scope(layout),'fit',design) as trial:
        li.record(trial)
        n=added=transferred=0
        errors={}
        count=Counter()
        for month,spec in sorted(jobs.items()):
            dest=blocks.destination(layout,spec)
            t=perf_counter()
            try:
                new=not verify and storage.publish(dest,lambda tmp:download(tmp,spec,engine))
                m=blocks.verified(dest,spec)
                if 'recovery' in m:
                    a=m['recovery']
                    proof=m['source']
                    if (a['engine']!=engine or storage.digest(a['rule'])!=storage.digest(RULES)
                     or set(a['groups'])!={r['group'] for r in proof['observed']}
                     or any(not eligible(month,*proof['valid'][str(i)]) for i in a['groups'])):
                        raise ValueError('Unverified historical recovery')
                count.update({k:v['rows'] for k,v in m['observed'].items()})
                if new:
                    n+=1
                    transferred+=m['source']['received']
                    added+=storage.tree_bytes(dest)
                    print(month,len(m['observed']),sum(v['rows'] for v in m['observed'].values()),
                              m['source']['excluded'],round(perf_counter()-t),flush=True)
            except (OSError,ValueError,pa.ArrowInvalid) as exc:
                if verify:
                    raise
                errors[month]=type(exc).__name__+' '+str(exc).split('?')[0][:100]
                print(month,errors[month],flush=True)
        trial.result=dict(id=trial.key,new_fits=0,new_bytes=added,new_months=n,months=len(jobs),
                      received=transferred,counts=count,errors=errors,resources=meter.snapshot())
        print('recovery',which,len(jobs),n,transferred,added,errors,flush=True)
        return trial.result
