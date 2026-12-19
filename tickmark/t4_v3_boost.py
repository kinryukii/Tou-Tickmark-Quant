"""Enable the registered exact vector of weighted thresholds only around conditional training."""
from argparse import ArgumentParser
from . import (t4_v3 as v,study,t4_wide as w,t4_v3_fast21 as fast,t4_v3_compare as compare,t4_v3_size as size)

def run(labels,cap=None,limit=0):
    proof=compare.verify('percentcheck')
    if not proof['accepted']:
        raise ValueError('Missing weighted bin equivalence')
    spec=v.register('Conditional queue weighted thresholds after ABBA',
          ['t4_v3_boost','t4_v3_size','t4_v3_fast21','t4_v3_percentcheck','t4_v3_compare'],
          cohorts=labels or 'all nonindividual',rule=fast.GOAL,proof=proof,cap=cap,limit=limit,
          scope='Numerical context only, no model selection or duplicate model weights.')
    with study.track(w.scope(),'fit',spec) as t,fast.enable('conditional') as counts:
        w.emit('conditional_acceleration',attempt=t.attempt,proof=proof)
        size.run(labels,limit=limit,cap=cap)
        t.result=dict(optimization=proof,new_fits=0,counters=counts)
        w.emit('conditional_acceleration_end',**t.result)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('labels',nargs='*')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--workers',type=int,default=None)
    a=p.parse_args()
    run(a.labels,a.workers,a.limit)
