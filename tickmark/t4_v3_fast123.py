"""Reuse existing numerical operations inside the released window model only."""
from contextlib import contextmanager
from pathlib import Path
from hashlib import sha256
from . import t4_v3_fast25 as step25,t4_v3_fast85 as step85

PHASES=('window',)
GOAL='Apply the previously checked spectral screening and vectorized ambiguity solver to the window model. Use the exact ordered subsets and preserve all signed and tied solves.'
SOURCES=((step25,'c64e4d1308dff6c54070c5036b5c80ea03612e75f25c4a6da973a621507a770b'),(step85,'dc90baecd9b1b29da499094795cfc6e3a228ad44040a4aa4c43cfb71c7cfafb5'),)
def binary(compile=False):
    for mod,expected in SOURCES:
        if sha256(Path(mod.__file__).read_bytes()).hexdigest()!=expected:
            raise ValueError('Changed numerical operation')
    return step85.binary(compile)

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Unexpected model')
    binary()
    with step25.enable('backward') as counts, step85.enable('backward') as batched:
        yield counts
