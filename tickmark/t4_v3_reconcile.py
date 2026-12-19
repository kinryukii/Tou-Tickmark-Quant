"""Reconcile interrupted V3 group jobs without replaying model selection or forecasts."""
from time import perf_counter
from . import (t4_v3 as v,study,storage,t4_wide as w,t4_v3_bank as bank,t4_v3_review as review,
    t4_v3_store as disk,t4_v3_size as size,t4_v3_preapproval as pre,t4_v3_released as release,t4_v3_pressure as pressure)
GROUPS=(size.GROUP,release.GROUP,pre.GROUP)
REPAIRED=('hold_XSW','XLY')

def verify_counts(items,ref):
    if (len(items)!=ref['origins'] or sum(r['fits'] for r in items)!=ref['fits']
        or sum(r['forward'] for r in items)!=ref['rows'] or not items or not items[-1]['terminal']
        or any(x['terminal'] for x in items[:-1])):
        raise ValueError('Different fold totals or missing final fit')

def run():
    meter=v.JobMeter()
    pressure.headroom(meter,1450)
    common=bank.Shared()
    labels=sorted(k for k in common.names if k!='per_security')
    if len(labels)!=83 or not set(REPAIRED)<=set(labels):
        raise ValueError('Unexpected V3 roster')
    refs={k:{g:disk.complete(k,g) for g in GROUPS} for k in labels}
    if any(not r for line in refs.values() for r in line.values()):
        raise ValueError('Waiting for sealed chains')
    code=list(dict.fromkeys(['t4_v3_reconcile',*review.CODE]))
    spec=v.register('T4 V3 reconcile completed development training receipts',code,
        roster=labels,groups=GROUPS,repairs=REPAIRED,seal_identity=storage.digest(refs),
        scope='Match the sealed sources to completed registered fit receipts and fold ledger sums. Verify repaired payloads. No policy or return evaluation.')
    with study.track(w.scope(),'fit',spec) as trial:
        started=perf_counter()
        counts={g:dict(seals=0,rows=0,origins=0,fits=0,empty=[]) for g in GROUPS}
        repaired={}
        for label in labels:
            bk=bank.Bank(common,label)
            for g in GROUPS:
                ref,design,result=review.reference(bk,g)
                if ref!=refs[label][g]:
                    raise ValueError('Changed seal')
                if g==pre.GROUP:
                    parent=refs[label][release.GROUP]
                    if (ref['teacher']!=parent['head'] or
                        design['protocol']['teacher']!=[parent['design'],parent['head']]):
                        raise ValueError('Changed teacher')
                with disk.open_release(label,g) as chain:
                    if chain.check_head()!=ref:
                        raise ValueError('Wrong chain head')
                    verify_counts(chain.items,ref)
                    if g==size.GROUP and label in REPAIRED:
                        size.check(bk,chain)
                        repaired[label]=dict(trial=result['attempt'],sealed=ref['design'],fits=ref['fits'],origins=ref['origins'])
                if not ref['rows']:
                    counts[g]['empty'].append(label)
                counts[g]['seals']+=1
                for key in ('origins','rows','fits'):
                    counts[g][key]+=ref[key]
            if len({r['rows'] for r in refs[label].values()})!=1:
                raise ValueError('Different cohort coverage between groups')
            common.maps.clear()
            del bk
            w.guard(meter)
        trial.result=dict(new_fits=0,attempt=trial.attempt,coverage=counts,repaired=repaired,
            seconds=round(perf_counter()-started,2),peak=meter.snapshot()['job_peak_commit_bytes'])
        w.emit('v3_reconciliation',**trial.result)
if __name__=='__main__':
    run()
