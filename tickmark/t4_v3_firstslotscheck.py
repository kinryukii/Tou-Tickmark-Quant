"""Paired development check of the eight reference launch slots on full-length and short days."""
from hashlib import sha256
from time import process_time,perf_counter
from . import (t4_v3_childcheck as base,t4_v3_firstslots as initial,t4_v3_evidence as evidence,
               t4_v3_compact as compact,t4_v3 as v)

ROUND=71
FREE=1510
MODULES=['t4_v3_firstslots','t4_v3_evidence','t4_v3_compact','t4_v3_childcheck',*base.MODULES]
def design():
    return dict(phase='OOF memory and replay',group='XLK',origins=[100,101,102,103,104,105],
        kernel=compact.binary()[1]['files'],sizes=v.SHARES,
        hypothesis='Avoid all log feature transformations and redundant raw reads when only initial capacity launches are needed. Compare the full first schedule for the eight released sizes.')
def worker(fast):
    meter=v.JobMeter()
    h=sha256()
    n=0
    common=base.bank.Shared()
    bk=base.bank.Bank(common,'XLK')
    cuts=bk.folds()
    ids=bk.dates(cuts[100],cuts[106])
    src=evidence.Windows(common)
    compact.kernel()
    p,t=process_time(),perf_counter()
    if fast:
        src=initial.Initial(src)
    for j in range(0,len(ids),64):
        i=ids[j:j+64]
        slots=src.block(bk,i).schedule[:,:len(v.SHARES),0]
        n+=slots.size
        base.bench.fingerprint(h,bk.meta['row'][i],slots)
    return base.result(meter,fast,n,h,p,t)
