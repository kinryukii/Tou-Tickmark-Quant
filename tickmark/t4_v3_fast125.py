"""Reuse existing numerical operations inside the released window model only."""
from contextlib import contextmanager
from pathlib import Path
from hashlib import sha256
from . import t4_v3_fast88 as step88

PHASES=('window',)
GOAL='Apply the verified pair rotation and gain kernel to the existing window hinge selector. Keep maturity, order, masks and all independent fits unchanged.'
SOURCES=((step88,'132921ee4355feebbc3231b8ce14881c2a71c91631a9dae972935b89043cee25'),)
def binary(compile=False):
    for mod,expected in SOURCES:
        if sha256(Path(mod.__file__).read_bytes()).hexdigest()!=expected:
            raise ValueError('Changed numerical operation')
    return step88.binary(compile)

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Unexpected model')
    binary()
    with step88.enable('backward') as counts:
        yield counts
