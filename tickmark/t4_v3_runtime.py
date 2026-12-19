"""Provide a stable global study identity inside a localized legacy family context."""
from contextlib import contextmanager
from . import t4_v3 as v,t4_wide as w
from .t4_research_ten_hooks import temporary

@contextmanager
def bound(bk,k):
    # Local sector codes only scope the estimators. The sealed input manifest always lists all sectors.
    original=v.inputs
    def global_inputs():
        with temporary(w,'SECTORS',tuple(bk.common.m.plan['input']['sectors'])):
            return original()
    with temporary(v,'inputs',global_inputs):
        yield

def run(label,phase):
    from . import t4_v3_bank as bank,t4_v3_classic as classic
    meter=v.JobMeter()
    common=bank.Shared()
    config=classic.optimizers()
    bk=bank.Bank(common,label)
    with bound(bk,phase):
        r=classic.execute(bk,phase,config,meter,worker='retry-'+label+'-'+phase)
        w.emit('retry_release',**r)

if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('label')
    p.add_argument('phase')
    args=p.parse_args()
    run(args.label,args.phase)
