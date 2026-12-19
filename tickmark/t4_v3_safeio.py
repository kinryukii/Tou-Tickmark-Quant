"""Bounded retry for Windows sharing conflicts on advisory progress only."""
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from . import storage,t4_v3 as v
from .t4_research_ten_hooks import temporary

@contextmanager
def progress():
    write=storage.atomic_write
    folder=v.path('training','progress')
    log=dict(retries=0)
    def guarded(path,data):
        if Path(path).parent!=folder:
            return write(path,data)
        for delay in (.025,.05,.1,.2,.4,.8,1.6,0.):
            try:
                return write(path,data)
            except PermissionError as exc:
                if not delay or getattr(exc,'winerror',None) not in (5,32,33):
                    raise
                log['retries']+=1
                Event().wait(delay)
    with temporary(storage,'atomic_write',guarded):
        yield log

if __name__=='__main__':
    import sys
    from . import t4_v3_released as releases
    with progress() as stats:
        releases.run(sys.argv[1:])
    print(stats)
