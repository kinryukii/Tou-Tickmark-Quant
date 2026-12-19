"""Rebuild only the four instruments with a physical supplemental source; preserve original T4 evidence."""
from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
from . import storage,t4_wide as w,t4_wide_bars as bars,t4_tech_etf_path as etf,t4_tech_views as views
from .t4_research_ten_hooks import temporary
from tools import t4_tech_alpaca as extra

ALTERNATE='alpaca_archive'
SYMBOLS=tuple(sorted(extra.NAMES))
RULE=dict(etf.POLICY,stage='opening grid for physically supplemented ETF histories, four names only',
          symbols=SYMBOLS,priority='Select one timeline by visible minute count then existing vendor order at +29. No filling gaps with another vendor, forward fills, or intraday source switches.',
          comparison='Additional development input. Never replace or combine existing 27-instrument reports or forecasts.')


def archive(number):
    spec=extra.contract(number)
    key=storage.digest(spec)
    original=spec['input']['origin']
    prev=original['index']
    folder=views.index_location(prev)
    before=w.verify(folder,prev)
    inputs=storage.read(folder/'spec.json')['input']
    source={}
    for symbol in SYMBOLS:
        proof=extra.verify(key,symbol,original)
        path=extra.root(key,symbol)
        source[symbol]=dict(file=path/(symbol+'.parquet'),sha=proof['files'][symbol+'.parquet'],
            months=sorted({d[:7] for d in proof['days']}),manifest=storage.file_hash(path/'manifest.json'))
    if (ALTERNATE not in bars.VENDORS or len(before['symbols'])!=27 or not set(SYMBOLS)<=set(before['symbols'])
        or inputs['base']!=spec['input']['market'] or before['clock']!=etf.clock.POLICY):
        raise ValueError('Supplement does not match the original 27 fund study')
    return dict(new=key,old=prev,number=number,base=inputs,files=source)


def attach(config,base,daily,attempt,only=None):
    old=config['base']
    if daily!=old['daily'] or attempt!=old['excluded']['inspection']:
        raise ValueError('Different daily inputs or evidence for the excluded monthly groups')
    spec,original,folder,m,entries=base(daily,attempt,only)
    if not only and original!=config['old']:
        raise ValueError('Source changed while building separate ETF projections')
    restricted=dict(m,symbols=list(SYMBOLS),counts={s:m['counts'][s] for s in SYMBOLS})
    proof=dict(survey=config['number'],original=config['old'],delivery=config['new'],
               commitments={s:a['manifest'] for s,a in config['files'].items()})
    for month in spec['input']['months']:
        values=[v for v in entries[month] if v[0] in SYMBOLS]
        for sym,f in config['files'].items():
            if month in f['months']:
                values.append((sym,f['file'],f['sha'],bars.VENDORS.index(ALTERNATE)))
        entries[month]=values
    bound=dict(spec,protocol=dict(RULE,pilot=only),input=dict(spec['input'],augmentation=proof),
               code=w.pipeline._implementation('t4_tech_augmented',*etf.CODE))
    return bound,storage.digest(bound),folder,restricted,entries


def subset(raw,directory,months):
    for month,rows in raw(directory,months):
        yield month,{i:v for i,v in rows.items() if v['asset'] in SYMBOLS}


@contextmanager
def enabled(number):
    config=archive(number)
    with temporary(etf,'prepare',partial(attach,config,etf.prepare)),temporary(etf,'requests',partial(subset,etf.requests)):
        yield config


def project(number,only=None):
    with enabled(number) as config:
        d=config['base']
        if only and only not in d['months']:
            raise ValueError('Out-of-scope month')
        etf.execute(d['daily'],d['excluded']['inspection'],only)


def validate(key):
    folder=views.index_location(key)
    info=w.verify(folder,key)
    record=storage.read(folder/'spec.json')
    if (storage.digest(record)!=key or record['protocol'].get('pilot') or
        info['symbols']!=list(SYMBOLS) or info['clock']!=etf.clock.POLICY or
        set(info['coverage'])!={views.ETF+s for s in SYMBOLS}):
        raise ValueError('Not a complete four-fund study')
    return record['input']['augmentation']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('survey',type=int)
    p.add_argument('--pilot')
    a=p.parse_args()
    project(a.survey,a.pilot)
