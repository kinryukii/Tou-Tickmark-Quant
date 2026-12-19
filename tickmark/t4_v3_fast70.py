"""Shorten excess CPU spinning between paired minibatches with the same two training threads."""
from contextlib import contextmanager
from . import t4_v3_fast69 as previous,storage
from .t4_research_ten_hooks import temporary

PHASES=('densepairedseq',)
GOAL='Evaluate a 4 ms idle threshold on the paired linear and convolution steps, between the 1 ms wakeup penalty and 12 ms busy waits. Retain the exact two CPU workers, network and all optimizer operations.'
BURST=4
runtime=previous.runtime

@contextmanager
def enable(phase):
    if phase not in PHASES or storage.file_hash(previous.__file__)!='e335426c9748e8a18be49d7da574d71dc5db95e5c49c686f16581965e0f48bc1':
        raise ValueError('Recheck OpenMP and CPU thread settings')
    with temporary(previous,'BURST',BURST),previous.enable(phase) as counts:
        yield counts
