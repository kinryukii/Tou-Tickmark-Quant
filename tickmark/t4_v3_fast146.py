"""Check the released numeric transform separately for the ordinary forest."""
from contextlib import contextmanager
from . import t4_v3_fast144 as ranks,storage

PHASES=('forest',)
GOAL='Apply the existing vectorized numeric transform to ordinary forest threshold lookups only. Preserve thresholds, NaNs, all splits and random seeds. Validate and certify independently from intraday.'

def binary(compile=False):
    if storage.file_hash(ranks.__file__)!='2cee074d1878c58a1961a90a416158506079f88e2bb8d2e5587427534d96cf38':
        raise ValueError('Recheck numeric transform')
    return ranks.binary(compile)

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Expected ordinary forest')
    binary()
    with ranks.enable('intraday') as counts:
        yield counts
