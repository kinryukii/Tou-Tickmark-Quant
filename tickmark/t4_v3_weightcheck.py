"""Full day-residual tree parity for a fixed weighted random-split kernel."""
from contextlib import nullcontext
from . import (t4_v3_fast24 as tree,t4_v3_percentcheck as pct,t4_v3_bincheck as base,t4_v3_fast21 as opt)
ROUND=24
MODULES=['t4_v3_fast24','t4_v3_fast23','t4_v3_fast7','t4_tech_r20','t4_v3_percentcheck',*pct.MODULES]
FREE=base.FREE
def design():
    return dict(parent=pct.design(),hypothesis=tree.GOAL,binary=tree.binary()[1]['files'])

def worker(fast):
    with opt.enable('conditional'),(tree.enable() if fast else nullcontext({})) as counts:
        row=base.worker(True)
    if fast and (counts['trees']!=64 or counts['fallback']):
        raise ValueError('Did not run exactly the registered pair of weighted forests')
    return dict(row,fast=fast,counters=counts)
