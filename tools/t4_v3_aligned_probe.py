"""Time one candidate against the exact accelerations already in production for that phase."""
import sys,subprocess,os
from contextlib import contextmanager,ExitStack
from tickmark import t4_v3 as v,t4_v3_pressure as pressure,t4_v3_rollout as registry,storage
from tickmark.t4_research_ten_hooks import temporary
def run(n,phase,label,fold):
    meter=v.JobMeter()
    for mode in (0,1,1,0):
        pressure.headroom(meter,1540)
        subprocess.run([sys.executable,'-B','-u','-m','tools.t4_v3_aligned_probe',
            n,phase,label,fold,str(mode)],check=True,
            creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 0)
def worker(n,phase,label,fold,mode):
    from tickmark import t4_v3_probe as probe,t4_v3_classic as classic
    if phase in ('context','window') and int(fold)!=0:
        raise ValueError('Use the first fold for a rolling-model comparison')
    path=registry.published(phase)
    # A new family starts at the frozen implementation. Keep verification for every existing release.
    seq=storage.read(path) if path.is_file() else {}
    original=classic.active
    @contextmanager
    def active(bk,k,cfg):
        with ExitStack() as s:
            s.enter_context(original(bk,k,cfg))
            for num,ref in seq.items():
                record=storage.read(v.path('training','perf','decision-'+str(ref['trial'])+'.json'))
                mod=registry.module(num)
                if (not record['accepted'] or record['phase']!=k or storage.digest(record)!=ref['hash']
                     or storage.file_hash(mod.__file__)!=record['code'] or registry.binary(mod)!=record['binary']):
                    raise ValueError('Unverified production baseline')
                s.enter_context(mod.enable(k))
            yield
    exp=registry.module(n)
    with temporary(classic,'active',active),temporary(exp,'GOAL',exp.GOAL+' Production baseline '+storage.digest(seq)):
        probe.probe(label,phase,int(fold),int(n),int(mode),False)
if __name__=='__main__':
    (worker if len(sys.argv)==6 else run)(*sys.argv[1:])
