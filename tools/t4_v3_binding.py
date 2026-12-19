"""One-time, recorded compatibility transition for pre-existing in-memory workers."""
from contextlib import closing
import json,sqlite3
from tickmark import t4_v3_rollout as registry,t4_v3 as v,t4_wide as w,storage,study
from tickmark.t4_sector import single_writer

def verify(phase,entries):
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        for num,ref in entries.items():
            record=storage.read(v.path('training','perf','decision-'+str(ref['trial'])+'.json'))
            mod=registry.module(num)
            row=db.execute("""select a.result from attempts a join designs d on d.id=a.design_id
                where a.id=? and a.status='completed' and json_extract(d.spec,'$.protocol.target')='T4'
                and json_extract(d.spec,'$.protocol.design')=? and json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
                and json_extract(d.spec,'$.protocol.stage')='performance-only paired check and release'""",
                (ref['trial'],v.NAME,w.END)).fetchone()
            if (not row or json.loads(row[0])!=record or storage.digest(record)!=ref['hash']
                or not record['accepted'] or record['phase']!=phase or record['method']!=int(num)
                or storage.file_hash(mod.__file__)!=record['code'] or registry.binary(mod)!=record['binary']):
                raise ValueError('Unconfirmed decision')

def migrate():
    spec=v.register('Migrate live accelerator bindings to nested teardown', ['t4_v3_rollout'],
        previous='5874481e1953651a575ee808299493894d70e78f9894e0147fedd38e3cac0225',changes=registry.SCOPED,
        reason='Legacy RAM-resident workers may use only noncolliding methods on later tasks. New workers unwind inside base scope. No fitted weights, tuning, folds or acceptance decisions change.')
    with study.track(w.scope(),'fit',spec) as task:
        migrated={}
        for k,conflicts in registry.SCOPED.items():
            with single_writer(v.path('training','locks','acceleration-'+k)):
                old=v.path('training','perf','accepted-'+k+'.json')
                target=registry.published(k)
                installed=storage.read(old)
                actual=storage.read(target) if target.exists() else installed
                if old==target or not all(str(n) in actual for n in conflicts):
                    raise ValueError('Unexpected transfer')
                verify(k,actual)
                safe={a:b for a,b in actual.items() if int(a) not in conflicts}
                if installed!=safe and installed!=actual:
                    raise ValueError('Unrecognized previous deployment')
                if not target.exists():
                    storage.atomic_write(target,actual)
                if installed!=safe:
                    storage.atomic_write(old,safe)
                if storage.read(old)!=safe or storage.read(target)!=actual:
                    raise ValueError('Cannot confirm pointers')
                migrated[k]=dict(legacy=safe,current=actual)
        task.result=dict(attempt=task.attempt,new_fits=0,migrated=migrated)
        w.emit('scope_fixed',attempt=task.attempt,phases=list(migrated))
if __name__=='__main__':
    migrate()
