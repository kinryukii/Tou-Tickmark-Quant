"""Reuse existing numerical operations inside the released window model only."""
from contextlib import contextmanager
from pathlib import Path
from hashlib import sha256
from . import t4_v3_fast87 as step87

PHASES=('window',)
GOAL='Apply the tested ordered two-row projection to window hinge selection. Reuse the checked kernel and the same NumPy projection.'
SOURCES=((step87,'45c60aadd28d757c7d3a5da87a9a52300ba84037a4759d455e918cc6530d3718'),)
def binary(compile=False):
    for mod,expected in SOURCES:
        if sha256(Path(mod.__file__).read_bytes()).hexdigest()!=expected:
            raise ValueError('Changed numerical operation')
    return step87.binary(compile)

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Unexpected model')
    binary()
    with step87.enable('backward') as counts:
        yield counts
