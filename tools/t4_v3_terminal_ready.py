"""Wait after materializing a V3 terminal sample, preserving all four original checks."""
from contextlib import contextmanager
from functools import wraps
from time import monotonic
import sys
from tickmark import (storage,t4_v3 as v,t4_wide as w,t4_v3_pressure as pressure,
                      t4_v3_store as disk,t4_v3_safeio as safe,t4_wide_final as final)
from tickmark.t4_research_ten_hooks import temporary

# Same per-row admission as measure_fit, with a separate 192 MiB scheduling
# cushion. measure_fit still performs its own checks on actual, unaltered RAM.
def minimum(rows):
    if not isinstance(rows,int) or rows<0:
        raise ValueError('Invalid row count')
    return (w.MIN_FREE+60*rows+pressure.MIB-1)//pressure.MIB+192

def drain(source,wait):
    count=0
    for batch in source:
        count+=len(batch[0])
        yield batch
    if count:
        wait(count)

@contextmanager
def admission():
    if (storage.file_hash(final.__file__)!='94abfbcc2ae13f8e5c28a5b4f462027a73c3ed21bba00299ad690fd169c06d76'
        or final.WIDTH!=14):
        raise ValueError('Review original full-minute admission logic')
    active=pressure.applying
    @contextmanager
    def applying(bk,k,slot=0):
        if k!='terminal':
            raise ValueError('Full refits only')
        with active(bk,k,slot) as stats:
            # The verified V3 sample reader has already been bound to its OOF chain.
            source=final.sample
            @wraps(source)
            def bounded(current,result,series,stage,side,guard):
                def ready(count):
                    need=minimum(count)
                    before=guard()['system_available_physical_bytes']//pressure.MIB
                    if before<need:
                        start=monotonic()
                        w.emit('terminal_wait',cohort=bk.label,stage=stage,side=side,
                               rows=count,available_mib=before,requested_mib=need)
                        pressure.headroom(v.JobMeter(),need)
                        stats['admission_count']=stats.get('admission_count',0)+1
                        stats['admission_seconds']=stats.get('admission_seconds',0.)+monotonic()-start
                yield from drain(source(current,result,series,stage,side,guard),ready)
            with temporary(final,'sample',bounded):
                yield stats
    with temporary(pressure,'applying',applying):
        yield

def run(labels):
    if len(set(labels))!=len(labels) or not labels:
        raise ValueError('Need distinct registered groups')
    for label in labels:
        h=disk.complete(label,'intraday')
        if not h or (h['label'],h['group'],h['cutoff'])!=(label,'intraday',w.END):
            raise ValueError('Missing committed intraday '+label)
    with safe.progress(),admission():
        pressure.headroom(v.JobMeter(),2150)
        pressure.resume([(label,'terminal') for label in labels])

if __name__=='__main__':
    run(sys.argv[1:])
