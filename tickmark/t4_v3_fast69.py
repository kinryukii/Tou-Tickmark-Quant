"""Allow the second Torch thread to bridge short gaps without spinning through other work."""
from contextlib import contextmanager
from pathlib import Path
from . import t4_v3_fast65 as base,storage

PHASES=base.PHASES
GOAL='After the 1 ms test yielded too early, retain the exact two workers during a short burst and let the helper sleep after 12 ms. This changes no training operator, layer, thread count or arithmetic.'
BURST=12

def runtime():
    files=[x['filepath'] for x in base.threadpool_info() if Path(x['filepath']).name.lower()=='libiomp5md.dll']
    if len(files)!=1:
        raise ValueError('Expected one OpenMP pool')
    lib=base.ct.CDLL(files[0])
    get=lib.kmp_get_blocktime
    get.argtypes=[]
    get.restype=base.ct.c_int
    set_ms=lib.kmp_set_blocktime
    set_ms.argtypes=[base.ct.c_int]
    set_ms.restype=None
    return get,set_ms

@contextmanager
def enable(phase):
    import torch
    if (phase not in PHASES or torch.__version__.split('+')[0]!='2.13.0' or
        storage.file_hash(base.__file__)!='a5586f44951016a97a10a50684780484a553f204e2a0e812f1ae791bc0c68da1'):
        raise ValueError('Check current backend')
    get,apply=runtime()
    old=get()
    if old<0:
        raise ValueError('Cannot restore the host wait interval')
    try:
        if old>BURST:
            apply(BURST)
            if get()!=BURST:
                raise ValueError('Spin interval did not change')
        yield dict(shortened=int(old>BURST))
    finally:
        if old>BURST:
            apply(old)
        if get()!=old:
            raise ValueError('Failed to restore the worker wait interval')
