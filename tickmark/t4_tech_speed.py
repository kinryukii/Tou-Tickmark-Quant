"""Bind measured throughput improvements to the expanded T4 clock and check receipts on every run."""
from argparse import ArgumentParser
from . import (storage,study,t4_wide as w,t4_tech_binary as serial,t4_tech_bins as bins,
               t4_tech_sampled as sample,t4_tech_store as store)
from .t4_sector import single_writer

CODE=('t4_tech_speed','t4_tech_binary','t4_tech_bins','t4_tech_store','t4_tech_fast','t4_tech_sampled')


def plan(binding,profile,previous,receipts):
    io=serial.verify(previous)
    behavior=bins.decision(binding,profile,receipts)
    if not behavior['identical'] or not behavior['bins']:
        raise ValueError('Optimization failed its resource or equality gate')
    return dict(protocol=dict(target='T4',stage='certified opening study fast implementations',cutoff_exclusive=w.END,
                  usage='identical estimators only, single fold-local bin maps. No cross-fund cache.',
                  late='core parent and theme runs in flight retain their original implementation and identities.'),
            input=dict(binding=binding,profile=profile,previous=previous,receipts=receipts),
            results=dict(serial=io,bins=behavior),code=w.pipeline._implementation(*CODE))


def verify(binding,profile,key):
    folder=store.location(key)
    w.verify(folder,key)
    proof=storage.read(folder/'profile.json')
    cfg=proof['input']
    if (storage.digest(proof)!=key or cfg['binding']!=binding or cfg['profile']!=profile
        or storage.digest(plan(**cfg))!=key):
        raise ValueError('Wrong opening optimizer bundle')
    return dict(proof['results']['serial'],bin_profile=key,use_bins=proof['results']['bins']['bins'])


def certify(binding,profile,previous,receipts):
    sample.certify(binding,profile)
    spec=plan(binding,profile,previous,receipts)
    key=storage.digest(spec)
    folder=store.location(key)
    with study.track(w.scope(),'fit',spec) as trial,single_writer(w.path('training','locks',key,'profile')):
        def write(stage):
            storage.write(stage/'profile.json',spec)
            w.seal(stage,key,attempt=trial.attempt)
        created=storage.publish(folder,write)
        verify(binding,profile,key)
        trial.result=dict(key=key,new_fits=0,new_bytes=storage.tree_bytes(folder) if created else 0,
                          timing=spec['results']['bins'])
        w.emit('optimizer',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('binding')
    p.add_argument('profile')
    p.add_argument('previous')
    p.add_argument('receipts',type=int,nargs=2)
    args=p.parse_args()
    certify(**vars(args))
