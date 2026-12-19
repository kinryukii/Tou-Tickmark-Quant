"""Full comparison at training priority. Keep shared CPU load in both sides."""
from contextlib import closing
import sqlite3,sys,subprocess
from tickmark import t4_v3 as v, t4_v3_pressure as pressure

def check_input(db,phase,label,fold):
    if fold<0 or phase in ('window','context') and fold!=0:
        raise ValueError('Use an available committed development origin')
    row=db.execute("""select json_extract(item,'$.key'),json_extract(item,'$.fits'),
        json_extract(item,'$.forward') from fit where i=? and json_extract(item,'$.label')=?
        and json_extract(item,'$.terminal')=0 and json_extract(item,'$.oof') is not null""",
        (fold,label)).fetchone()
    if not row or not row[0] or not row[1] or not row[2] or min(row[1:])<1:
        raise ValueError('No completed fold with real fits and forward observations')
    return row

def startup_mib(rows):
    # In addition to the largest observed RSS or committed peak, keep a full
    # GiB available and 128 MiB for a candidate, interpreter or load change.
    if len(rows)<4 or any(min(peak or 0,rss or 0)<=0 for peak,rss in rows):
        return 1760
    peak=max(max(record) for record in rows)
    return max(1450,1152+((peak+(1<<20)-1)>>20))

def headroom_for(key,phase,label,fold):
    from tickmark import t4_wide as w
    if phase in ('candidates','sequence','pairedseq','densesequence','densepairedseq'):
        return 1840
    path=w.scope()/'research_trials.sqlite3'
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        rows=db.execute("""select json_extract(a.result,'$.peak'),json_extract(a.result,'$.rss')
            from attempts a join designs d on d.id=a.design_id
            where a.status='completed' and json_extract(d.spec,'$.protocol.target')='T4'
            and json_extract(d.spec,'$.protocol.cutoff_exclusive')=? and json_extract(d.spec,'$.protocol.design')=?
            and json_extract(d.spec,'$.protocol.stage')='concurrent speed test on committed V3 fold'
            and json_extract(d.spec,'$.protocol.registered_fit')=? and json_extract(d.spec,'$.protocol.cohort')=?
            and json_extract(d.spec,'$.protocol.phase')=? and json_extract(d.spec,'$.protocol.origin_index')=?
            and json_extract(a.result,'$.agree')=1 and json_extract(a.result,'$.profiled')=0
            and json_extract(a.result,'$.measured_fits')>0 and json_extract(a.result,'$.rows')>0
            order by a.id desc limit 16""",(w.END,v.NAME,key,label,phase,int(fold))).fetchall()
    return startup_mib(rows)

def run(n,phase,label,fold):
    from tickmark import t4_v3_store as disk
    path=disk.base('training',label,phase)/'fits.db'
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        key,_,_=check_input(db,phase,label,int(fold))
    minimum=headroom_for(key,phase,label,fold)
    meter=v.JobMeter()
    for mode in (0,1,1,0):
        pressure.headroom(meter,minimum)
        subprocess.run([sys.executable,'-B','-u','-m','tools.t4_v3_aligned_probe',
            n,phase,label,fold,str(mode)],check=True)

if __name__=='__main__':
    run(*sys.argv[1:])
