"""Extension 21: weighted percentile sweep on the approved shared histogram fit."""
from contextlib import nullcontext
from . import t4_v3_bincheck as base,t4_v3_fast21 as opt

ROUND=21
MODULES=['t4_v3_fast21','t4_v3_bincheck',*base.MODULES]
FREE=base.FREE

def design():
    return dict(parent=base.design(),hypothesis=opt.GOAL,shared=True)

def worker(fast):
    with (opt.enable('conditional') if fast else nullcontext({})) as counts:
        row=base.worker(True)
    if fast and counts['columns']==0:
        raise ValueError('No measured numeric thresholds')
    return dict(row,fast=fast,counters=counts)
