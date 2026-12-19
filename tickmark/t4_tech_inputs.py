"""Point-in-time technology membership for T4. Reuse the development tape, never rebuild prices."""
from collections import Counter
from datetime import timedelta
from pathlib import Path
import argparse
import numpy as np
import pyarrow.parquet as pq

from . import (labels, storage, study, t3_peer_groups as peers, t3_peer_inputs as inputs,
               t4_wide as w, t4_wide_bank as b, t4_wide_book as book, t4_wide_daily as daily,
               t4_wide_final as final, t4_wide_five as five, t4_wide_run as run)
from .resources import JobMeter
from .t4_sector import single_writer

PARENT = peers.PARENT
THEMES = tuple(peers.ANCHORS)
NAME = 'technology-themes-v1'
LABELS = dict(semiconductors='半导体', software='软件', cloud='云计算', cybersecurity='网络安全',
              internet='互联网', communications='通信', gaming='游戏', ai_and_robotics='AI 与机器人',
              digital_infrastructure='数字基础设施')
if set(LABELS) != set(THEMES) or PARENT != 'XLK' or w.END != '2026-01-01':
    raise ValueError('Unrecognized T4 theme universe')

PLAN = dict(parent=PARENT, groups=THEMES, source='registered historical T3 fund cohorts, as-of N-PORT with EDGAR check',
            unit='one member per theme per XLK CUSIP and session, retain simultaneous themes, never sum their plans',
            eligibility='original PIT XLK 13F intersection only; preserve rank<=200/150, original rows and decision clocks',
            membership='at original first action only; no retrospectively assigned, conflicting, blocked, stale or pre-switch reports',
            inputs='unchanged original 34 daily columns including parent peer values plus original intraday inputs',
            training='each theme alone, buy and sell under the same 12 family prescriptions including teachers and terminal 108',
            windows='unmodified full calendar, same folds, warmup and cutoff; empty origins are not fresh fits',
            comparison='adaptive versus immediate and fixed ten, both costs and fill, original joint gates over all themes',
            incremental='pair with archived XLK on identical row, direction, shares, scenario and common evidence; compare both adaptive and all34_with_fallback',
            union='no theme winner or trade allocation. distinct coverage, no stacking. same-day cross-theme dependence in joint bootstrap',
            secondary='matched 34 vs minute, other pairs, years and quantities descriptive, no refit from scores',
            usage='exposed development, not independent evidence; no formal observations, trading or accounts')


def root(key):
    if len(key) != 64 or set(key) - set('0123456789abcdef'):
        raise ValueError('Bad technology input identity')
    return w.path('training', NAME, key)


def contract(tape, profile):
    cat = book.catalog(tape, False)
    spec108, _, _ = final.contract(tape, False)
    versions, choices = five.verify(tape, profile)
    if choices != [1, 2, 3, 4, 5] or versions['projection'] != cat.ref.id:
        raise ValueError('Five verified kernels required')
    inventory = inputs.fund_inventory(w.LAYOUT)
    if inventory['missing'] or inventory['master']['missing']:
        raise ValueError('Incomplete pre-2026 fund release coverage')
    funds = inputs.funds.identity(w.LAYOUT)['cohorts']
    if set(funds) != set(THEMES) or set(inventory['partitions']) != set(inputs.archive.QUARTERS):
        raise ValueError('Unbounded theme catalog')
    shared = dict(tape=tape, projection=cat.ref.id, blocks=storage.digest(cat.ref.hashes),
                  daily=cat.ref.tape['daily'], ledger=cat.key, parent_fits=cat.fits,
                  parent_108=run.key_for(spec108), profile=profile, enabled=choices,
                  membership=inventory, funds=funds)
    modules = ('t4_tech_inputs', 't4_wide_bank', 't3_peer_inputs', 't3_peer_groups', 't4_wide_book')
    tools = {Path(m.__file__).name:storage.file_hash(m.__file__) for m in
             (inputs.master, inputs.archive, inputs.funds, inputs.archive.ranges)}
    spec = w.register('bind XLK point-in-time training subgroups', shared, modules, subdivision=PLAN,
                      plans={k:v['protocol']['rule'] for k,v in cat.specs.items()},
                      terminal=final.RULE, settlement=book.METRICS, tools=tools)
    return spec, cat.ref


def identify(snapshot, asset, fund_bits):
    themes = funds = 0
    for j, name in enumerate(THEMES):
        held = snapshot[name]['members'].get(asset, ())
        if held:
            themes |= 1 << j
            for fund in held:
                if fund not in snapshot[name]['sources']:
                    raise ValueError('Holding lacks an active filing')
                funds |= fund_bits[fund]
    return themes, funds


def build(tmp, key, spec, ref, meter):
    shared = spec['input']
    database, _, review = inputs.fund_book(w.LAYOUT, shared['membership'])
    prior, _ = daily.source()
    if prior.name != shared['daily'] or ref.id != shared['projection'] or max(ref.days) >= w.END:
        raise ValueError('Different XLK history')
    bank = b.Bank(ref, PARENT)
    pos = {int(r):i for i,r in enumerate(bank.meta['row'])}
    if len(pos) != len(bank.meta['day']):
        raise ValueError('Duplicate parent row')
    universe = sorted({f for v in database.groups.values() for f in v})
    if len(universe) > 63:
        raise ValueError('Expand filing bits first')
    bit = {f:1 << j for j,f in enumerate(universe)}
    columns = ['day','sector','asset','rank','published']
    n = len(pos)
    codes = np.zeros(n,dtype='<u2')
    held = np.zeros(n,dtype='<u8')
    visited = np.zeros(n,dtype=bool)
    day = None
    by_day = {}
    latest = None
    days = {d:i for i,d in enumerate(ref.days)}
    stats = {k:Counter() for k in (*THEMES,'union','parent')}
    overlap = Counter()
    offset = 0
    for batch in pq.ParquetFile(prior/'prior.parquet').iter_batches(columns=columns, batch_size=8192, use_threads=False):
        w.guard(meter)
        for j, (d,sector,a,rank,stamp) in enumerate(zip(*(batch[k].to_pylist() for k in columns))):
            if sector != PARENT:
                continue
            if d != day:
                if d not in days or d >= w.END or (day and d <= day):
                    raise ValueError('Off-clock XLK input')
                day = d
                clock = (labels.timestamp(ref.calendar[d][0]) + timedelta(minutes=60)).isoformat()
                snapshot = database.at(d,clock)
                active = {k:v['sources'] for k,v in snapshot.items()}
                if active != latest:
                    by_day[d] = active
                    latest = active
            if stamp > clock or not 1 <= rank <= 200:
                raise ValueError('Invalid parent eligibility')
            group, fund = identify(snapshot,a,bit)
            at = pos.get(offset+j)
            if at is not None:
                m = bank.meta
                if (visited[at] or m['day'][at] != days[d] or m['asset'][at] != a or m['rank'][at] != rank):
                    raise ValueError('Parent alignment error')
                visited[at] = True
                codes[at] = group
                held[at] = fund
            overlap[str(group.bit_count())] += 1
            names = ['parent']
            if group:
                names.append('union')
                names.extend(k for z,k in enumerate(THEMES) if group & (1 << z))
            for name in names:
                stats[name]['roster'] += 1
                stats[name]['rank150'] += int(rank<=150)
        offset += len(batch)
    if not visited.all() or not np.array_equal(codes>0,held>0):
        raise ValueError('Missing or inconsistent XLK link')
    m = bank.meta
    oof = (m['rank']<=150) & (m['day']>=bank.day0+b.FIRST)
    has = np.isfinite(m['daily']).all(axis=1)
    for name in stats:
        take = ((codes & (1 << THEMES.index(name)))>0 if name in THEMES else
                codes>0 if name=='union' else visited)
        ix = take & oof
        ds = m['day'][ix]
        stats[name].update(train_stock_days=int(take.sum()), minutes_missing=int(stats[name]['roster']-take.sum()),
                           train34=int((take & has).sum()), oof_stock_days=int(ix.sum()), oof34=int((ix&has).sum()),
                           oof_dates=len(np.unique(ds)), oof_names=len(np.unique(m['asset'][ix])),
                           oof_plans=4*int(ix.sum()), multi=int((ix & ((codes & (codes-1))>0)).sum()))
        if len(ds):
            stats[name]['first'] = ref.days[ds[0]]
            stats[name]['last'] = ref.days[ds[-1]]
    np.savez_compressed(tmp/'membership.npz', row=m['row'], groups=codes, funds=held)
    storage.write(tmp/'releases.json',dict(funds=universe,changes=by_day,blocked=review['blocked']))
    storage.write(tmp/'binding.json',spec)
    w.seal(tmp,key,coverage=stats,overlap=overlap,source=storage.digest(bank.commits),
           parent=ref.id,groups=THEMES,filing_changes=len(by_day),blocked=len(review['blocked']),
           tape=shared['tape'],profile=shared['profile'])


def verify(key):
    folder = root(key)
    manifest = w.verify(folder,key)
    spec = storage.read(folder/'binding.json')
    if (storage.digest(spec)!=key or spec['protocol']['cutoff_exclusive']!=w.END
        or spec['code']!=w.pipeline._implementation(*spec['code'])
        or tuple(manifest['groups'])!=THEMES or manifest['parent']!=spec['input']['projection']):
        raise ValueError('Unbound or changed T4 theme mapping')
    return manifest, spec


def prepare(tape, profile):
    meter = JobMeter()
    spec, ref = contract(tape,profile)
    key = storage.digest(spec)
    folder = root(key)
    with study.track(w.scope(),'fit',spec) as trial, single_writer(folder.parent/('lock-'+key)):
        w.emit('binding',attempt=trial.attempt,identity=key)
        made = storage.publish(folder,lambda tmp:build(tmp,key,spec,ref,meter))
        m,_ = verify(key)
        trial.result = dict(design=trial.key,identity=key,new_fits=0,new_bytes=storage.tree_bytes(folder) if made else 0,
                            coverage=m['coverage'],resources=w.guard(meter))
        w.emit('bound',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tape')
    p.add_argument('profile')
    a=p.parse_args()
    prepare(a.tape,a.profile)
