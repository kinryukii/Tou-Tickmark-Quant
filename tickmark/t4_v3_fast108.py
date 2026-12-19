"""Use the tested ordered child histogram on eligible R2 candidate regressors."""
from contextlib import contextmanager
from . import storage,t4_v3_fast94 as child

PHASES=('candidates',)
GOAL='Accelerate only numeric, unweighted, constant-Hessian child partitions of the R2 regressors. Reuse the exact child kernel and retain ordered indices, histogram subtraction, random state and all noneligible fallback paths.'

def binary(compile=False):
    if (storage.file_hash(child.__file__)!='7c967cd857ed5b0459e54f0c185deefb9eda5edab459c665399e1c4b732b91be'
        or storage.file_hash(child.root.__file__)!='8007a2f2ae000845a95f433035702db5cade131e96bd1818aba5b73e1eba664f'):
        raise ValueError('Review ordered gradient and histogram implementations')
    return child.binary(compile)

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('R2 only')
    binary()
    with child.enable('forest') as count:
        yield count
