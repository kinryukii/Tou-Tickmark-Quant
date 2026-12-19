"""Post-selection diagnostics only. Entire 2023-25 validation window was already exposed."""
from collections import Counter, defaultdict
from math import isfinite
from statistics import fmean

import pyarrow as pa
import pyarrow.parquet as pq

from . import (storage, study, t3_peer_train as training, t3_peer_groups as policy,
               t3_sector_compare as compare, t3_peer_inputs as inputs, t3_common_ab as paired,
               t3_direction_evaluation as gross, t3_dual_label_evaluation as ranking)
from .layout import safe_child

PAIRS = (('peer', 'local'), ('fund', 'local'), ('peer', 'fund'), ('tree', 'peer'),
         ('peer', 'rs20'), ('peer', 'legacy'))


def read_oof(rows, calendar, manifest, roots):
    windows = training.slices(calendar)
    if [f['window'] for f in manifest['folds']] != [w[0] for w in windows]:
        raise ValueError('Changed outer periods')
    seen = set()
    themes = manifest.get('spec', {}).get('protocol', {}).get('pilots', policy.PILOTS)
    by_theme = {name: defaultdict(list) for name in themes}
    for window, registered in zip(windows, manifest['folds'], strict=True):
        record, table = training.verify_fold(roots, manifest['fit'], calendar, window, rows)
        if registered != record:
            raise ValueError('Model or prediction changed after training')
        for item in table.to_pylist():
            j = item['panel_row']
            if not 0 <= j < len(rows) or j in seen:
                raise ValueError('Duplicate or unknown OOF position')
            seen.add(j)
            r = rows[j]
            if (not r['score'] or r['day'] not in window or item['fit_at'] != calendar[window[0]]
                    or any(item[k] != r[k] for k in ('sample_id', 'day', 'rank', 'theme', 'asset', 'feature_at',
                                                       'decision_at', 'available_at', 'end_at'))):
                raise ValueError('Mismatched peer score clock or decision')
            expected = r['reason'] or (None if record['support'][r['theme']]['eligible'] else 'fit_support')
            if (expected != item['reason'] or any((item[a] is None) != (expected is not None)
                    or (item[a] is not None and not isfinite(item[a])) for a in policy.ARMS)):
                raise ValueError('Missing or invalid matched predictions')
            by_theme[r['theme']][r['day']].append(dict(item, benchmark=policy.ANCHORS[r['theme']],
                own_return=r['own_return'], y=r['peer_y'], legacy=r['J'], rotation=r['rotation'],
                parent_y=r['y'], vol=r['x'][3] if r['x'] else None, etfs=len(r['etfs'])))
    if seen != {r['panel_row'] for r in rows if r['score'] and r['day'] >= policy.PLAN['outer']}:
        raise ValueError('Incomplete peer OOF delivery')
    return by_theme


def difference(calendar, days, a, b):
    """Choose first, then score observed pairs. Preserve the entire calendar for t-5 comparisons."""
    matched = compare.support(days, (a, b))
    detail, paths, choices, paired_days = compare.compare(calendar, matched, (a, b), [(a, b)])
    key = a + '-' + b
    stats = detail['delta'][key]
    paths = paths[key]
    result = dict(delta=stats, compared=detail['days'], names=detail['names'], missing=detail['missing'],
                  first=detail['first'], last=detail['last'])
    if a == 'peer' and b == 'local':
        alias = {d: [dict(r, J=r[a]) for r in group] for d, group in matched.items()}
        # Reuse the sector attribution routine, whose challenger is named J. Legacy is stored separately.
        result['attribution'] = compare.attribution(calendar, alias, next(iter(matched.values()))[0]['benchmark'],
                                  b, paths, {'J': choices[a], b: choices[b]}, paired_days) if matched else None
        result['rank'] = compare.rank_metrics(matched, choices, paired_days)
        endpoints = []
        for day in sorted(paired_days):
            first = choices[a][day]
            item = next(r for r in matched[day] if r['asset'] == first.asset)
            if None not in (item['rotation'], item['y'], item['parent_y']):
                endpoints.append((item['y'], item['rotation'], item['parent_y']))
        result['decomposition'] = {'n': len(endpoints), **{k: 10000*fmean(seq) for k, seq in
            zip(('stock_minus_fund', 'fund_minus_parent', 'stock_minus_parent'), zip(*endpoints))}}
    series = [r['net_bps']['high'] if r['date'] in paired_days else None for r in paths]
    picks = [dict(date=r['date'], theme=matched[r['date']][0]['theme'], comparison=key,
                  control=choices[b][r['date']].asset, candidate=choices[a][r['date']].asset,
                  eligible=len(matched[r['date']]), gross=r['gross_bps'], normal=r['net_bps']['normal'],
                  high=r['net_bps']['high'], changed=bool(r['different_picks']))
             for r in paths if r['date'] in matched]
    return result, series, picks


def analyze(calendar, grouped, audit):
    results, paths, records = {}, {}, []
    for name, days in grouped.items():
        possible = audit['totals'][name].get('outer_comparison_days', 0)
        report = {}
        for a, b in PAIRS:
            item, series, daily = difference(calendar, days, a, b)
            report[a + '-' + b] = item
            if (a, b) == PAIRS[0]:
                paths[name] = series
            records.extend(daily)
        primary = report['peer-local']
        reasons = Counter(r['reason'] or 'scored' for group in days.values() for r in group)
        if primary['compared'] > possible:
            raise ValueError('Scored dates exceed membership')
        results[name] = dict(possible=possible, reasons=dict(reasons), comparisons=report,
                             coverage=primary['compared']/possible if possible else None)
    intervals = policy.intervals._block_confidence(list(zip(*paths.values(), strict=True)),
                                                  list(paths), policy.intervals.REPLICATES)
    for name, leaf in results.items():
        item = leaf['comparisons']['peer-local']
        stats = item['delta']
        gate = policy.PLAN['gates']
        bounds = {k: v[name] for k, v in intervals.items()}
        lower = [v['lower_95pct_one_sided_familywise_bps'] for v in bounds.values()]
        years = (item.get('attribution') or {}).get('years', {})
        leaf['high_cost_intervals'] = bounds
        leaf['checks'] = dict(paired=stats['days'] >= gate['paired'], different=stats['different'] >= gate['changes'],
                             coverage=(leaf['coverage'] or 0) >= gate['coverage'],
                             annual=sum(v['days'] >= gate['year_pairs'] for v in years.values()) >= gate['years'],
                             uncertainty=len(lower) == len(policy.intervals.BLOCK_DAYS)
                                and all(x is not None and x > 0 for x in lower))
        leaf['classification'] = 'exploratory_only' if all(leaf['checks'].values()) else 'insufficient_evidence'
    return results, records


def evaluate(layout, binding, objects, meter):
    key, spec, roots, folder = training.design(layout, binding)
    manifest = training.parent.verified_manifest(roots, key)
    if storage.digest(manifest['spec']) != storage.digest(spec):
        raise ValueError('Fit is not bound to these inputs')
    cfg = dict(fit_identity=dict(fit=key, manifest=storage.digest(manifest)),
               protocol_id=storage.digest(spec['protocol']), pairs=PAIRS, fusion=False,
               reason='estimate incremental value of within-theme stock ranking; no post-result tuning',
               code=[storage.file_hash(path) for path in (__file__, compare.__file__, paired.__file__,
                     gross.__file__, ranking.__file__, policy.intervals.__file__, inputs.parent_eval.__file__)])
    with study.track(layout.scope('training', 'development'), 'evaluation', cfg, planned_fit=key, weight=.5) as trial:
        print('evaluation', trial.key, trial.attempt, trial.classification, flush=True)
        path = layout.path('results', 'development', 't3', spec['protocol']['design'], trial.key)
        receipt = inputs.verify(folder, binding)
        if storage.digest(receipt) != manifest['inputs']:
            raise ValueError('Input manifest was replaced')
        rows, calendar = training.panel(folder, objects, include_scores=True)
        groups = read_oof(rows, calendar, manifest, roots)
        def publish(work):
            days = [d for d in sorted(calendar) if d >= policy.PLAN['outer']]
            findings, picks = analyze(days, groups, receipt['audit'])
            file = work / 'picks.parquet'
            schema = pa.schema([(k, pa.string()) for k in ('date', 'theme', 'comparison', 'control', 'candidate')] +
                               [('eligible', pa.int32()), ('gross', pa.float64()), ('normal', pa.float64()),
                                ('high', pa.float64()), ('changed', pa.bool_())])
            pq.write_table(pa.Table.from_pylist(picks, schema=schema), file, compression='zstd')
            result = dict(fit=key, parent=binding['parent'], evaluation=trial.key, first=days[0], last=days[-1],
                          dates=len(days), config=cfg, historical_proxy=True, independent_holdout=False,
                          strict_admission=False, promotion=False, picks_sha256=storage.file_hash(file),
                          inputs=spec['projection'], findings=findings)
            storage.write(work / 'evaluation.json', result)
            storage.write(work / 'identity.json', dict(digest=storage.digest(result)))
        fresh = storage.publish(path, publish)
        result = storage.read(safe_child(path, 'evaluation.json'))
        if (result['evaluation'] != trial.key or result['fit'] != key
                or storage.read(safe_child(path, 'identity.json'))['digest'] != storage.digest(result)
                or result['picks_sha256'] != storage.file_hash(safe_child(path, 'picks.parquet'))):
            raise ValueError('Damaged peer analysis')
        trial.result = dict(fit=key, evaluation=trial.key, new_evaluation=fresh, new_fits=0, report=str(path),
                            sha256=storage.file_hash(path / 'evaluation.json'), resources=meter.snapshot(),
                            bytes=storage.tree_bytes(path) if fresh else 0)
        return trial.result, result, receipt['audit'], manifest
