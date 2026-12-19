"""Recover a failed conditional worker using the sealed numerical checks. No controller restart."""
from contextlib import closing
import sqlite3,sys
from threadpoolctl import threadpool_limits
from . import (t4_v3 as v,storage,t4_wide as w,study,t4_v3_size as size,t4_v3_bank as bank,t4_v3_safeio as safe,
               t4_v3_store as disk,t4_v3_pressure as pressure,t4_v3_compare as compare,t4_v3_fast21 as pct,
               t4_v3_fast24 as trees,t4_v3_bincheck as bins)
from .t4_sector import single_writer

def failed(attempt):
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        row=db.execute("""select json_extract(d.spec,'$.protocol.cohort'),d.id from attempts a
            join designs d on d.id=a.design_id where a.id=? and a.status='failed'
            and json_extract(d.spec,'$.protocol.target')='T4' and json_extract(d.spec,'$.protocol.design')=?
            and json_extract(d.spec,'$.protocol.family')=? and json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
            and json_extract(d.spec,'$.protocol.stage')='V3 conditional multi-size development training'""",
            (attempt,v.NAME,size.GROUP,w.END)).fetchone()
    if not row:
        raise ValueError('Only a failed V3 conditional trial is eligible')
    return row

def recover(attempt):
    label,key=failed(attempt)
    meter=v.JobMeter()
    pressure.headroom(meter,1910)
    proof={name:compare.verify(name) for name in ('percentcheck','weightcheck')}
    if not all(e['accepted'] for e in proof.values()):
        raise ValueError('Unverified speed change')
    cfg=size.settings()
    common=bank.Shared()
    if label not in common.names or label=='per_security':
        raise ValueError('Unrecognized conditional group')
    bk=bank.Bank(common,label)
    if storage.digest(dict(stage='fit',spec=size.protocol(label,bk,cfg)))!=key:
        raise ValueError('Different original conditional design')
    spec=v.register('Recovery of an interrupted V3 conditional chain',
        ['t4_v3_handoff','t4_v3_size','t4_v3_safeio','t4_v3_fast21','t4_v3_fast24','t4_v3_compare','t4_v3_store'],
        original=attempt,design_id=key,proof=proof,cohort=label,
        mode='Rebuild sufficient statistics only. Continue after all verified committed folds, including the last database commit even if its advisory JSON was not written. No duplicate fits.')
    with (single_writer(v.path('training','locks','recover-'+label)),study.track(w.scope(),'fit',spec) as trial,
            safe.progress() as stats,threadpool_limits(limits=1),pct.enable('conditional') as quantile,
            trees.enable() as weighted,bins.sharing(cfg['proof']['19']['accepted']) as cache):
        if disk.complete(label,size.GROUP):
            raise ValueError('Already sealed')
        with disk.Chain(label,size.GROUP,key) as old:
            size.check(bk,old)
            heads=[r['model'] for r in old.items]
            committed=sum(r['fits'] for r in old.items)
        w.emit('recover_conditional',label=label,attempt=trial.attempt,accepted=len(heads),fits=committed)
        out=size.fit_group(common,label,cfg,meter)
        with disk.open_release(label,size.GROUP) as result:
            size.check(bk,result)
            if (not out.get('complete') or out.get('key')!=key or out.get('fits')!=committed+out.get('new_fits')
                    or [r['model'] for r in result.items[:len(heads)]]!=heads):
                raise ValueError('Recovery did not preserve earlier folds')
        trial.result=dict(label=label,new_fits=0,restored_origins=len(heads),reused_fits=committed,subtrial=out,
                          retries=stats,quantile=quantile,trees=weighted,cache=cache)
        w.emit('recovered_conditional',restored=len(heads),retries=stats,**out)
if __name__=='__main__':
    recover(int(sys.argv[1]))
