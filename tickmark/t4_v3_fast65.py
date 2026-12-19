"""Constrain Intel OpenMP spin after CPU work, without changing the thread count or any operator."""
import ctypes as ct
from contextlib import contextmanager
from pathlib import Path
from threadpoolctl import threadpool_info

GOAL='Let the idle second CPU thread yield after 1 ms instead of 200 ms between kernels. Preserve both registered training threads, scalar arithmetic and optimizer.'
PHASES=('sequence','densesequence','pairedseq','densepairedseq')

@contextmanager
def enable(phase):
    import torch
    if phase not in PHASES or torch.__version__.split('+')[0]!='2.13.0':
        raise ValueError('Unrecognized PyTorch execution mode')
    paths=[x['filepath'] for x in threadpool_info() if Path(x['filepath']).name.lower()=='libiomp5md.dll']
    if len(paths)!=1:
        raise ValueError('Expected the loaded Intel OpenMP runtime')
    lib=ct.CDLL(paths[0])
    get=lib.kmp_get_blocktime
    get.argtypes=[]
    get.restype=ct.c_int
    set_ms=lib.kmp_set_blocktime
    set_ms.argtypes=[ct.c_int]
    set_ms.restype=None
    old=get()
    if old<0:
        raise ValueError('Cannot restore this block interval')
    try:
        set_ms(1)
        if get()!=1:
            raise ValueError('Spin limit ignored')
        yield dict(changed=int(old!=1))
    finally:
        set_ms(old)
        if get()!=old:
            raise ValueError('Failed to restore idle wait')
