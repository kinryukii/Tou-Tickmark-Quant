"""Alternate fresh, warmed CPU workers on the committed sequence fold. No changes to model settings."""
import os
import subprocess
import sys
from tickmark import t4_v3 as v, t4_v3_pressure as pressure, t4_v3_rollout as registry, storage
from tickmark.t4_research_ten_hooks import temporary

def run(n,phase,label,fold):
    meter=v.JobMeter()
    for mode in (0,1,1,0):
        pressure.headroom(meter,1840)
        subprocess.run([sys.executable,'-B','-u','-m','tools.t4_v3_warm_probe',
                        n,phase,label,fold,str(mode)],check=True)

def warm(phase):
    if phase not in ('densesequence','sequence','pairedseq','densepairedseq'):
        raise ValueError('Sequence folds only')
    from tickmark import t4_research_sequence as seq
    import torch
    # Worker imports and private random warmup are excluded from both sides.
    threads=torch.get_num_threads()
    if threads!=1:
        raise ValueError('Mismatch in baseline CPU pool')
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seq.SEED)
            torch.set_num_threads(seq.THREADS)
            net=seq._network('tcn',len(seq.STATIC_SCALE))
            x=torch.ones((seq.MINIBATCH,len(seq.STATIC_SCALE)))
            y=torch.ones((seq.MINIBATCH,seq.WINDOW,len(seq.CHANNELS)))
            net(x,y).sum().backward()
            del net,x,y
    finally:
        torch.set_num_threads(threads)

def worker(n,phase,label,fold,mode):
    from tickmark import t4_v3_probe as probe
    warm(phase)
    exp=registry.module(n)
    digest=storage.file_hash(__file__)
    with temporary(exp,'GOAL',exp.GOAL+' Warm paired worker '+digest):
        if registry.published(phase).is_file():
            from tools.t4_v3_aligned_probe import worker as aligned
            aligned(n,phase,label,fold,mode)
        else:
            probe.probe(label,phase,int(fold),int(n),int(mode),False)

if __name__=='__main__':
    (worker if len(sys.argv)==6 else run)(*sys.argv[1:])
