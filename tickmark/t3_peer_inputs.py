"""Bind historical T3 roster/labels, frozen T2 state and as-filed N-PORT membership."""
from collections import Counter, defaultdict
import inspect
from pathlib import Path
from math import isclose

import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from . import (data, storage, t3_sector_estimators as estimators, t2_etf_data as etf, t3_tech_refit as tech,
               t3_sector_continuity as continuity, t3_sector_evaluate as parent_eval,
               t3_sector_train as training, t3_sector_supply as supply,
               t3_expanded_input as extension, t3_challenger, t3_peer_groups as policy)
from .layout import market_data_directory, safe_child
from tools import t3_fund_archive as archive, t3_fund_holdings as funds, t3_filing_index as master

CUTOFF = data.HARD_STOP
PARENT = policy.PARENT
SCHEMA = pa.schema([(n, pa.string()) for n in ('theme', 'day', 'sample_id', 'asset', 'feature_at', 'reason')] +
                   [('etfs', pa.list_(pa.string())), ('peers', pa.int32()), ('x', pa.list_(pa.float64()))])


def fund_inventory(layout, parts=archive.QUARTERS):
    plan = funds.identity(layout)
    key = storage.digest(plan)
    if set(plan['cohorts']) != set(policy.ANCHORS) or any(
            policy.ANCHORS[k] not in v for k, v in plan['cohorts'].items()):
        raise ValueError('Unrecognized T2 fund cohort')
    checks, missing = {}, []
    for part in parts:
        dest = archive.folder(layout, funds.NAME, key, part)
        if not dest.is_dir():
            missing.append(part)
        else:
            receipt = archive.verified(dest, key, part)
            if receipt['archive'] != archive.BASE:
                raise ValueError('Unrecognized fund archive')
            checks[part] = receipt['sha256']
    return dict(key=key, partitions=checks, missing=missing, master=master.status(layout))


def verify_clocks(events, index):
    """Unverified releases cannot contribute or silently preserve a superseded portfolio."""
    stats = master.check(events, index)
    blocked = []
    for event in events:
        found = index.get(event['accession'])
        if found and all(found[k] == event[k] for k in ('filed', 'form', 'cik')):
            continue
        reason = 'index_conflict' if found else 'index_absent'
        blocked.append({**{k:event[k] for k in ('ticker','accession','series','form','filed','report_date')},
                        'status':reason, 'index_date':found['filed'] if found else None})
        event['blocked'] = reason
        # Only suppress membership on an earlier conflicting clock. Never activate it.
        if found and found['filed'] < event['filed']:
            event['published_at'] = policy.release_clock(found['filed'])
    return dict(stats=stats, blocked=blocked)


def fund_book(layout, inventory):
    spec = funds.identity(layout)
    if storage.digest(spec) != inventory['key'] or inventory['missing']:
        raise ValueError('Unbound fund catalog')
    path = safe_child(market_data_directory(layout.data, 'tech_etf_daily'), 'source.json')
    source = storage.read(path)
    starts = {r['symbol']: [seg['start'] for seg in r['segments']] for r in source['files']}
    events = []
    for part, digest in inventory['partitions'].items():
        lo, hi = archive.bounds(part)
        dest = archive.folder(layout, funds.NAME, inventory['key'], part)
        meta = archive.verified(dest, inventory['key'], part)
        rows = storage.read(dest / 'rows.json')
        if (meta['sha256'] != digest or meta['rows'] != len(rows)
                or any(not lo <= r['filed'] < hi for r in rows)):
            raise ValueError('Changed holding partition')
        events.extend(rows)
    policy.validate(events, funds.IDENTITIES, CUTOFF)
    index = master.lookup(layout, inventory['master'])
    review = verify_clocks(events, index)
    summary = {ticker: dict(reports=len(items), amendments=sum(x['form'].endswith('/A') for x in items),
                    first=min((x['published_at'] for x in items), default=None),
                    last=max((x['published_at'] for x in items), default=None),
                    names=sorted({x['name'] for x in items}))
               for ticker in sorted(starts) if (items := [x for x in events if x['ticker'] == ticker])}
    return policy.Book(events, spec['cohorts'], starts), summary, review


def technology(root):
    sources = etf._source_plan(root, CUTOFF, ('SPY', PARENT), returns_only=True)
    calendar = {p.relative_to(root).as_posix(): etf._stat(p) for p in etf.t1_history._cal_files(root, CUTOFF)}
    meta = etf._tech_plan(root, CUTOFF, sources, calendar)
    return {k: meta['files'][policy.ANCHORS[k]] for k in policy.ANCHORS}


def bound_parent(layout, parent, delivery):
    """Reopen by immutable prior fit. Recomputing the old fit key from today's loader is unsafe."""
    for key in (parent, delivery):
        if len(key) != 64 or set(key) - set('0123456789abcdef'):
            raise ValueError('Use a complete historical fit and delivery SHA256')
    dirs = {r: layout.path(r, 'development', 't3', continuity.NAME, parent) for r in ('training', 'results')}
    manifest = training.verified_manifest(dirs, parent)
    spec = manifest['spec']
    prior = spec['prior']
    source_id = prior['source']
    if (storage.digest(dict(stage='fit', spec=spec)) != parent
            or storage.digest(dict(stage='fit', spec=prior)) != spec['parent']
            or spec['delivery'] != delivery or spec['protocol']['target'] != 'T3'
            or spec['protocol']['design'] != continuity.NAME or spec['protocol']['promotion'] is not False
            or spec['protocol']['cutoff_exclusive'] != CUTOFF or spec['protocol']['changed_industry'] != PARENT
            or storage.digest(prior['protocol']) != storage.digest(policy.sectors.RULES)
            or len(source_id) != 64 or set(source_id) - set('0123456789abcdef')):
        raise ValueError('Unbound broad baseline or research scope')
    base = layout.path('results', 'development', 't3', policy.sectors.NAME, 'inputs', source_id)
    meta = storage.read(safe_child(base, 'manifest.json'))
    path = layout.path('results', 'development', 't3', supply.PROTOCOL, delivery, 'evidence.json')
    proof = storage.read(path)
    if (storage.file_hash(path) != spec['evidence'] or proof['id'] != delivery or proof['version'] != meta['version']
            or proof['protocol']['cutoff'] != CUTOFF or not proof['prior_unchanged']
            or proof['technology']['clock'] != 'historical_completed_bar_only'
            or manifest['version'] != spec['data'] or spec['data'] != proof['new_historical_version']
            or meta['id'] != source_id or prior['data'] != meta['version'] or meta['daily']['cutoff'] != CUTOFF
            or max(meta['calendar']) >= CUTOFF or meta['sha256'] != prior['panel']
            or storage.file_hash(safe_child(base, 'panel.parquet')) != prior['panel']
            or extension.inventory(layout.data, CUTOFF) != meta['daily']['input_inventory']):
        raise ValueError('Changed broad data, delivery or calendar')
    return base, meta, proof, dirs, manifest


def revalidate_parent(layout, objects, folder):
    """Independently reproject the changed reader and compare all XLK fields before admission."""
    base, meta, proof, roots, manifest = objects
    original = pq.read_table(base / 'panel.parquet', use_threads=False)
    prior = safe_child(roots['results'], 'input', 'patch.parquet')
    if storage.file_hash(prior) != manifest['patch']:
        raise ValueError('Changed prior technology projection')
    with tempfile.TemporaryDirectory(dir=folder, prefix='.verify-') as temp:
        continuity.project(layout, original, meta, proof, Path(temp))
        projection = Path(temp) / 'patch.parquet'
        digest = storage.file_hash(projection)
        if digest != manifest['patch'] and not pq.read_table(projection, use_threads=False).equals(
                pq.read_table(prior, use_threads=False)):
            raise ValueError('Current historical reader does not reproduce the prior XLK projection')
        return dict(rows=pq.ParquetFile(prior).metadata.num_rows, all_fields_equal=True,
                    prior=manifest['patch'], reprojected=digest, temporary_bytes=projection.stat().st_size)


def verify_parent(layout, objects):
    """An immutable compatibility receipt, reusable across fund archive refreshes."""
    from . import study
    from .resources import JobMeter
    meter = JobMeter()
    manifest = objects[-1]
    spec = dict(protocol=dict(target='T3', phase='reproduce_parent_only', cutoff=CUTOFF, no_training=True,
                scope='all XLK sample IDs, features, decisions, own/sector labels, OOF receipt linkage'),
                fit=manifest['fit'], manifest=storage.digest(manifest), source=manifest['spec']['prior']['source'],
                code=[storage.file_hash(m.__file__) for m in (continuity, continuity.inputs, supply, extension,
                      extension.t3_history, data, policy.sectors.paths, t3_challenger, parent_eval)],
                check=storage.digest([inspect.getsource(f) for f in (revalidate_parent, baseline, bound_parent)]))
    key = storage.digest(spec)
    path = layout.path('results', 'development', 't3', policy.NAME, 'parent-check', key)
    def build(folder):
        stats = revalidate_parent(layout, objects, folder)
        previous = baseline(objects, include_scores=True)
        linked = sum('J' in r for day in previous.values() for r in day.values())
        stats.update(linked=linked, source=key, fit=manifest['fit'])
        if linked != manifest['rows']:
            raise ValueError('Missing broad OOF identity')
        storage.write(folder / 'check.json', stats)
    with study.track(layout.scope('training', 'development'), 'fit', spec) as trial:
        made = storage.publish(path, build)
        stats = storage.read(safe_child(path, 'check.json'))
        if (stats['source'] != key or stats['prior'] != manifest['patch'] or not stats['all_fields_equal']
                or stats['linked'] != manifest['rows'] or stats['fit'] != manifest['fit']):
            raise ValueError('Inconsistent parent reproduction')
        trial.result = dict(**stats, new_fits=0, fresh=made, bytes=storage.tree_bytes(path) if made else 0,
                            resources=meter.snapshot())
    return stats


def bind(layout, reference, delivery, *, parts=archive.QUARTERS):
    base, meta, proof, dirs, manifest = bound_parent(layout, reference, delivery)
    parent = manifest['fit']
    source = tech.sources(layout, CUTOFF)
    if source['status'] != 'frozen_prior_bar_historical_proxy':
        raise ValueError('Unavailable historical T2 inputs')
    binding = dict(parent=parent, manifest=storage.digest(manifest), membership=fund_inventory(layout, parts),
                   ab_reference=manifest['spec']['prior']['fixed'], delivery=delivery, t2=source, anchors=technology(layout.data))
    return binding, (base, meta, proof, dirs, manifest)


def baseline(objects, *, include_scores=False):
    folder, meta, proof, roots, manifest = objects
    fresh = proof.get('mode') == 'confirmed_cash'
    fields = ['sample_id', 'asset', 'benchmark', 'rank', 'trade_eligible', 'decision_at',
              'available_at', 'end_at', 'own_return', 'own_label_available_at', 'y', 'label_available_at']
    if fresh:
        file = safe_child(folder, 'panel.parquet')
        if (manifest['spec']['panel'] != meta['sha256'] or meta['sha256'] != storage.file_hash(file)
                or manifest['spec']['cash'] != proof['key'] or meta['version'] != manifest['version']
                or manifest['input'] != meta['id']):
            raise ValueError('Changed broad projection or cash evidence')
        table = pq.read_table(file, columns=fields, filters=[('benchmark', '=', PARENT)], use_threads=False)
    else:
        directory = safe_child(roots['results'], 'input')
        file = safe_child(directory, 'patch.parquet')
        rec = storage.read(safe_child(directory, 'receipt.json'))
        if (rec['sha256'] != manifest['patch'] or rec['sha256'] != storage.file_hash(file)
                or rec['prior'] != meta['sha256'] or rec['version'] != manifest['version']):
            raise ValueError('Changed technology rows')
        table = pq.read_table(file, columns=fields, use_threads=False)
    by_day = defaultdict(dict)
    for r in table.to_pylist():
        d, a = r['decision_at'][:10], r['asset']
        if (a in by_day[d] or r['benchmark'] != PARENT or r['decision_at'] != meta['calendar'][d]
                or not r['decision_at'] < r['available_at'] < r['end_at'] < CUTOFF
                or (r['own_return'] is not None and not r['end_at'] <= r['own_label_available_at'] < CUTOFF)
                or not 1 <= r['rank'] <= policy.PLAN['train_rank']):
            raise ValueError('Incomplete baseline clock, key or rank')
        r['score'] = r['trade_eligible'] and r['rank'] <= policy.PLAN['trade_rank']
        by_day[d][a] = r
    if include_scores:
        if fresh:
            _, groups, _ = parent_eval.inputs(folder, meta, roots, manifest)
        else:
            original = pq.read_table(folder / 'panel.parquet', use_threads=False)
            full, _ = continuity.combine(directory, original, meta, proof)
            _, groups, _ = parent_eval.inputs(folder, meta, roots, manifest, source=full, active=(PARENT,))
        for d, records in groups[PARENT].items():
            for old in records:
                r = by_day[d][old['asset']]
                if not r['score'] or any(r[k] != old[k] for k in ('sample_id', 'rank', 'available_at', 'end_at')):
                    raise ValueError('Old forecast identity does not match')
                r['J'] = old['J']
        if any('J' not in r for d, g in by_day.items() for r in g.values() if d >= policy.PLAN['outer'] and r['score']):
            raise ValueError('Missing prior OOF rows')
    return by_day


def clocks(layout, binding, calendar):
    states = {}
    for r in tech._rows(layout, tech.T2_VARIANT, tech.OBSERVATION, 'state.jsonl.gz',
                        binding['t2']['state_sha256'], CUTOFF):
        day = r['session']
        if day in calendar:
            if data._stamp(r['decision_at']) > calendar[day]:
                raise ValueError('T2 state arrived after T3 decision')
            states[day] = r['state']
    if set(states) != set(calendar):
        raise ValueError('Missing T2 decision clocks')
    series = {leaf: dict(etf._tech_rows(layout.data, source, {})) for leaf, source in binding['anchors'].items()}
    return states, series


def anchor_state(theme, state, series, days, sessions, i):
    """Check the lag against T2. Keep future outcomes in a distinct date-level table."""
    symbol = policy.ANCHORS[theme]
    fund = state.get(symbol, {})
    past = []
    for width in (5, 20):
        prior = policy.fund_gain(series, days, i - 1 - width, i - 1)
        delivered = fund.get('return_' + str(width))
        if prior is not None and delivered is not None and not isclose(prior, delivered, abs_tol=1e-10):
            raise ValueError('T2 prior-session return mismatch ' + days[i] + ' ' + symbol)
        past.append(delivered if prior is not None else None)
    past.append(state.get(PARENT, {}).get('return_20'))
    endpoint = policy.fund_gain(series, days, i + 1, i + 5, future=True)
    available = sessions[days[i + 6]][2] if i + 6 < len(days) else None
    if available is None or available >= CUTOFF:
        endpoint = None
    return past, dict(fund_return=endpoint, published_at=available if endpoint is not None else None)


def roster_at(select, day, clock):
    roster = {}
    for asset, records in select(day):
        row = data._membership(records, day, clock)
        if row and 1 <= row['rank'] <= policy.PLAN['train_rank']:
            roster[asset] = row
    if sorted(r['rank'] for r in roster.values()) != list(range(1, policy.PLAN['train_rank'] + 1)):
        raise ValueError('Incomplete or duplicated as-of rank roster ' + day)
    return roster


def build_rows(theme, snapshot, parent, features, past):
    members = snapshot['members']
    selected = sorted(parent.keys() & members.keys())
    usable = {a: features[a][0] for a in selected if parent[a]['score'] and features[a][0] is not None}
    for a in selected:
        r = parent[a]
        stock, reason = features[a]
        peers = [v for name, v in usable.items() if name != a]
        if reason is None and None in past:
            reason = 'fund_context_unavailable'
        if reason is None and (len(usable) < 2 or not peers):
            reason = 'insufficient_peers'
        values = None if reason else policy.context(stock, peers, *past, len(members[a]))
        yield dict(theme=theme, day=r['decision_at'][:10], sample_id=r['sample_id'], asset=a,
                   etfs=list(members[a]), peers=len(peers), feature_at=r['decision_at'] if values else None,
                   reason=reason, x=values)


def last_example(root, day, roster, snapshot, panel):
    """Human-readable identifiers for the final eligible decision only. Never enter a feature."""
    from datetime import date
    if day >= CUTOFF:
        raise ValueError('Example is out of bounds')
    _, delivery = extension.t3_history._manifest(root, CUTOFF)
    tickers = defaultdict(set)
    members = snapshot[policy.PLAN['primary']]['members']
    shared = sorted(members.keys() & roster.keys())
    for relative, _ in delivery['native_daily']:
        path = safe_child(root, relative)
        if path.parent.name != day[:4]:
            continue
        lo, hi = extension._bounds(path, 'date')
        if hi >= CUTOFF:
            raise ValueError('Unbounded historical identifiers')
        if not lo <= day <= hi or not shared:
            continue
        matches = pq.read_table(path, columns=['cusip', 'traded_cusip', 'traded_ticker'],
                                filters=[('date', '=', date.fromisoformat(day)), ('cusip', 'in', shared)],
                                use_threads=False)
        for item in matches.to_pylist():
            if item['cusip'] == item['traded_cusip'] and item['traded_ticker']:
                tickers[item['cusip']].add(item['traded_ticker'])
    reasons = {r['asset']:r['reason'] for r in panel if r['day'] == day and r['theme'] == policy.PLAN['primary']}
    rows = []
    for a in sorted(shared, key=lambda s: roster[s]['rank']):
        names = tickers[a]
        row = roster[a]
        reason = ('unclassified' if not row['benchmark'] else 'other_industry' if row['benchmark'] != PARENT
                  else 'outside_rank' if row['rank'] > policy.PLAN['trade_rank'] else reasons[a])
        rows.append(dict(asset=a, ticker=next(iter(names)) if len(names)==1 else None,
                         benchmark=row['benchmark'], rank=row['rank'], etfs=members[a], reason=reason))
    return dict(day=day, resolved=len(members), overlap=len(shared), examples=rows)


def project(layout, binding, objects, selected=None):
    """One daily cross-section. This stage doesn't drop a single row for its future outcome."""
    _, meta, proof, _, _ = objects
    sessions_meta = meta['calendar']
    calendar = {d: c for d, c in sessions_meta.items() if selected is None or selected[0] <= d < selected[1]}
    book, summary, review = fund_book(layout, binding['membership'])
    themes = tuple(binding.get('study_themes', policy.PILOTS))
    fresh = 'cash' in binding
    if fresh:
        from . import t3_core_expansion
        loaded = t3_core_expansion.market(layout, binding, objects)
    else:
        loaded, _ = extension.load(layout.data, CUTOFF, expected_inventory=meta['daily']['input_inventory'],
                                   include_unclassified=True)
    _, cutoff, sessions, _, prices = loaded
    if cutoff != CUTOFF or max(sessions) >= cutoff:
        raise ValueError('Unapproved development market days')
    parent = baseline(objects)
    days = sorted(sessions)
    pos = {d: i for i, d in enumerate(days)}
    if fresh:
        states, series = t3_core_expansion.clocks(layout, binding, calendar, prices)
    else:
        states, series = clocks(layout, binding, calendar)
    select = t3_challenger._member_items(loaded)
    support = defaultdict(Counter)
    starts = min((c for d,c in calendar.items() if d >= policy.PLAN['outer']), default=CUTOFF)
    maturity = {name: {'initial': [], 'end': []} for name in policy.ANCHORS}
    totals = defaultdict(Counter)
    unique = defaultdict(set)
    evidence, labels, population, panel = {}, {}, [], []
    print('bound', len(calendar), len(summary), 'registered disclosures', flush=True)
    for day in sorted(calendar):
        i, clock = pos[day], sessions[day][2]
        if clock != calendar[day] or i + 5 >= len(days):
            raise ValueError('Mismatched decision or incomplete horizon')
        roster = roster_at(select, day, clock)
        if {a: r['rank'] for a, r in roster.items() if r['benchmark'] == PARENT} != {
                a: r['rank'] for a, r in parent[day].items()}:
            raise ValueError('Changed technology classification ' + day)
        snapshot = book.at(day, clock)
        counts = policy.pools(snapshot, roster)
        for group, values in counts.items():
            totals[group].update(values)
            if group != 'all':
                unique[group].update(snapshot[group]['members'])
                totals[group]['comparison_days'] += int(values['parent_trade'] >= 2)
                if day >= policy.PLAN['outer']:
                    totals[group]['outer_comparison_days'] += int(values['parent_trade'] >= 2)
        refs = {k: {name: v[name] for name in ('sources', 'unavailable')} for k, v in snapshot.items()}
        ref = storage.digest(refs)
        evidence.setdefault(ref, refs)
        population.append(dict(day=day, disclosure_state=ref, counts=counts))
        features = {}
        for theme in policy.ANCHORS:
            group = snapshot[theme]
            stocks = parent[day]
            for a in stocks.keys() & group['members'].keys():
                r = stocks[a]
                if r['available_at'] != sessions[days[i + 1]][0] or r['end_at'] != sessions[days[i + 5]][1]:
                    raise ValueError('Stock and fund endpoints do not match')
                if a not in features:
                    features[a] = policy.stats(prices, a, days, i, clock)
            past, outcome = anchor_state(theme, states[day], series[theme], days, sessions, i)
            if theme in themes:
                labels.setdefault(theme, {})[day] = outcome
            tradable = 0
            for row in build_rows(theme, group, stocks, features, past):
                if theme in themes:
                    panel.append(row)
                stock = stocks[row['asset']]
                support[theme][row['reason'] or 'valid'] += 1
                if stock['score'] and day >= policy.PLAN['outer']:
                    support[theme]['outer_' + (row['reason'] or 'valid')] += 1
                    tradable += int(row['x'] is not None)
                if row['x'] is not None and stock['own_return'] is not None and outcome['fund_return'] is not None:
                    known = max(stock['own_label_available_at'], outcome['published_at'])
                    if known < starts:
                        maturity[theme]['initial'].append(day)
                    if known < CUTOFF:
                        maturity[theme]['end'].append(day)
            if tradable >= 2:
                totals[theme]['usable_comparison_days'] += 1
    if not panel:
        raise ValueError('No stock membership evidence in pilot')
    ready = {k: {} for k in policy.ANCHORS}
    for theme, windows in maturity.items():
        for stage, qualified in windows.items():
            counts, allowed = estimators.support(qualified)
            ready[theme][stage] = dict(**counts, eligible=allowed)
    audit = dict(example=last_example(layout.data, max(calendar), roster, snapshot, panel),
                 sources=summary, release_check=review, cohorts=book.groups, readiness=ready,
                 support=dict(support), totals=dict(totals), dates=len(calendar),
                 securities={k: len(v) for k, v in unique.items()}, rows=len(panel),
                 parent_verification='matched daily 13F and previously frozen XLK roster')
    if fresh:
        audit['parent_verification'] = 'same-version XLK membership and fresh broad-sector panel'
    return audit, panel, population, evidence, labels


def write(folder, layout, binding, objects):
    if 'cash' in binding:
        verified = dict(fit=binding['parent'], panel=objects[1]['sha256'], rows=objects[-1]['rows'],
                        scope='same-delivery broad parent receipt; full forecast link checked at evaluation')
    else:
        verified = verify_parent(layout, objects)
        print('XLK reproduced', verified['rows'], flush=True)
    audit, panel, population, views, labels = project(layout, binding, objects)
    audit['reproduction'] = verified
    pq.write_table(pa.Table.from_pylist(panel, schema=SCHEMA), folder / 'features.parquet', compression='zstd')
    pq.write_table(pa.Table.from_pylist(population), folder / 'pools.parquet', compression='zstd')
    storage.write(folder / 'disclosures.json', views)
    storage.write(folder / 'fund_labels.json', labels)
    checks = {k: storage.file_hash(folder / k) for k in ('features.parquet', 'pools.parquet', 'disclosures.json', 'fund_labels.json')}
    storage.write(folder / 'manifest.json', dict(binding=storage.digest(binding), audit=audit, files=checks))


def verify(folder, binding):
    receipt = storage.read(safe_child(folder, 'manifest.json'))
    if receipt['binding'] != storage.digest(binding) or set(receipt['files']) != {
            'features.parquet', 'pools.parquet', 'disclosures.json', 'fund_labels.json'}:
        raise ValueError('Wrong peer projection')
    for k, digest in receipt['files'].items():
        if storage.file_hash(safe_child(folder, k)) != digest:
            raise ValueError('Changed peer projection ' + k)
    return receipt
