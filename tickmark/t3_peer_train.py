"""Matched, expanding historical T3 peer experiments. No terminal portfolio or live handoff."""
import json
from math import isclose, isfinite
import shutil
import time

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
from threadpoolctl import threadpool_limits

from . import (data, storage, study, t3_peer_groups as policy, t3_peer_inputs as inputs,
               t3_sector_estimators as estimators, t3_sector_train as parent)
from .layout import safe_child

SCHEMA = pa.schema([(n, pa.string()) for n in ('theme', 'sample_id', 'asset', 'day', 'decision_at', 'feature_at',
                                             'available_at', 'end_at', 'fit_at', 'reason')] +
                   [('rank', pa.int32()), ('panel_row', pa.int32())] +
                   [(n, pa.float64()) for n in (*policy.ARMS, 'rs20')])


def source_spec(binding):
    modules = (inputs, inputs.funds, inputs.archive, inputs.master, inputs.master.archive, inputs.funds.broad, inputs.etf, inputs.tech,
               inputs.extension, inputs.extension.t3_history, inputs.continuity.inputs, inputs.t3_challenger, inputs.continuity, inputs.supply, data, policy,
               policy.sectors.paths, policy.labels)
    return dict(inputs=binding, code={m.__name__: storage.file_hash(m.__file__) for m in modules})


def design(layout, binding):
    source = source_spec(binding)
    projection = storage.digest(source)
    protocol = policy.PLAN
    if 'cash' in binding:
        from . import t3_core_expansion
        protocol = t3_core_expansion.protocol(binding)
    spec = dict(protocol=protocol, source=source, projection=projection,
                code=[storage.file_hash(f) for f in (__file__, estimators.__file__, policy.sectors.__file__)],
                libraries=[np.__version__, sklearn.__version__, joblib.__version__, pa.__version__])
    key = storage.digest(dict(stage='fit', spec=spec))
    roots = {r: layout.path(r, 'development', 't3', protocol['design'], key) for r in ('training', 'results')}
    folder = layout.path('results', 'development', 't3', protocol['design'], 'inputs', projection)
    return key, spec, roots, folder


def join(rows, base, outcomes, calendar):
    """Object identities stay on the broad input. Reconstruct relative labels in memory."""
    seen = set()
    for j, feature in enumerate(rows):
        a, d, theme = feature['asset'], feature['day'], feature['theme']
        src, fund = base[d][a], outcomes[theme][d]
        identity = (theme, src['sample_id'])
        if (identity in seen or feature['sample_id'] != src['sample_id'] or calendar[d] != src['decision_at']
                or feature['asset'] != src['asset'] or not feature['etfs']
                or (feature['x'] is None) != (feature['reason'] is not None)
                or (feature['x'] is not None and (feature['feature_at'] != src['decision_at']
                     or feature['peers'] < 1 or len(feature['x']) != len(policy.STOCK + policy.CONTEXT)
                     or not all(map(isfinite, feature['x']))))):
            raise ValueError('Invalid peer link, feature clock or support')
        seen.add(identity)
        value = mature = rotation = None
        if src['own_return'] is not None and fund['fund_return'] is not None:
            available = fund['published_at']
            if not src['end_at'] < available < data.HARD_STOP:
                raise ValueError('Anchor has an invalid label clock')
            mature = max(available, src['own_label_available_at'])
            value = src['own_return'] - fund['fund_return']
            if src['y'] is not None:
                rotation = fund['fund_return'] - (src['own_return'] - src['y'])
                if not isclose(value + rotation, src['y'], abs_tol=1e-12):
                    raise ValueError('Subsector attribution failed')
        yield dict(src, **{k: v for k, v in feature.items() if k not in src}, panel_row=j,
                   peer_y=value, mature=mature, rotation=rotation)


def panel(folder, objects, *, include_scores=False):
    features = pq.read_table(folder / 'features.parquet', use_threads=False)
    if features.schema != inputs.SCHEMA:
        raise ValueError('Unexpected peer features')
    outcomes = storage.read(folder / 'fund_labels.json')
    base = inputs.baseline(objects, include_scores=include_scores)
    calendar = objects[1]['calendar']
    return list(join(features.to_pylist(), base, outcomes, calendar)), calendar



def slices(calendar):
    outer = [d for d in sorted(calendar) if d >= policy.PLAN['outer']]
    return [outer[i:i + policy.PLAN['step']] for i in range(0, len(outer), policy.PLAN['step'])]


def fit(rows, origin, themes=policy.PILOTS):
    models, report = {}, {}
    for theme in themes:
        sample = [r for r in rows if r['theme'] == theme and r['x'] is not None
                  and r['decision_at'] < origin and r['peer_y'] is not None and r['mature'] < origin]
        day = np.array([int(r['day'].replace('-', '')) for r in sample], dtype=np.int64)
        stats, ok = estimators.support(day)
        report[theme] = dict(**stats, eligible=ok, latest=max((r['mature'] for r in sample), default=None))
        if not ok:
            continue
        x = np.array([r['x'] for r in sample], dtype=float)
        y = np.array([r['peer_y'] for r in sample], dtype=float)
        w = estimators.weights(day, np.zeros(len(day), dtype=int))
        models[theme] = {arm: estimators.fit(method, cols, x[:, :len(cols)], y, w)
                         for arm, (method, cols) in policy.ARMS.items()}
    return dict(origin=origin, models=models, support=report)


def forecast(rows, state, window):
    origin = state['origin']
    valid = set(window)
    output = []
    for theme in state.get('support', policy.PILOTS):
        selected = [r for r in rows if r['theme'] == theme and r['day'] in valid and r['score']]
        candidates = [r for r in selected if r['x'] is not None]
        methods = state['models'].get(theme)
        forecasts = {}
        if methods and candidates:
            x = np.array([r['x'] for r in candidates], dtype=float)
            for arm, model in methods.items():
                values = estimators.predict(model, x[:, :len(model['columns'])])
                for r, v in zip(candidates, values, strict=True):
                    forecasts.setdefault(r['panel_row'], {})[arm] = float(v)
        for r in selected:
            item = {k: r[k] for k in ('sample_id', 'asset', 'day', 'theme', 'rank', 'feature_at',
                                       'available_at', 'end_at', 'panel_row', 'decision_at')}
            item.update(fit_at=origin, rs20=r['x'][len(policy.STOCK) + policy.CONTEXT.index('vs_fund_20')] if r['x'] is not None else None,
                        reason=r['reason'] or (None if methods else 'fit_support'))
            item.update({k: forecasts.get(r['panel_row'], {}).get(k) for k in policy.ARMS})
            if not origin <= r['decision_at'] < r['available_at'] < r['end_at'] < data.HARD_STOP:
                raise ValueError('Forecast outside its historical window')
            output.append(item)
    return pa.Table.from_pylist(output, schema=SCHEMA)


def verify_fold(roots, key, calendar, window, rows, *, reload=False):
    tag = window[0]
    origin = calendar[tag]
    train = safe_child(roots['training'], tag)
    result = safe_child(roots['results'], tag)
    model = parent.checked(train, 'fit.joblib', key, origin)
    oof = parent.checked(result, 'oof.parquet', key, origin)
    link = storage.file_hash(train / 'receipt.json')
    if (model['window'] != window or oof['fit_receipt'] != link or
            any(v['latest'] is not None and v['latest'] >= origin for v in model['support'].values())):
        raise ValueError('Broken fold identity or target leakage')
    table = pq.read_table(result / 'oof.parquet', use_threads=False)
    if table.schema != SCHEMA or table.num_rows != oof['rows']:
        raise ValueError('Schema or row count mismatch')
    if reload:
        original = joblib.load(train / 'fit.joblib')
        if not table.equals(forecast(rows, original, window)):
            raise ValueError('Reloaded model changed its forecasts')
    record = dict(window=tag, fit_receipt=link, oof_receipt=storage.file_hash(result / 'receipt.json'),
                  models=model['models'], rows=oof['rows'], support=model['support'])
    return record, table


def checkpoint(roots, key, calendar, window, rows, themes=policy.PILOTS):
    tag, origin = window[0], calendar[window[0]]
    train = safe_child(roots['training'], tag)
    result = safe_child(roots['results'], tag)
    created = {}
    def save(work):
        state = fit(rows, origin, themes)
        f = work / 'fit.joblib'
        joblib.dump(state, f, compress=3)
        created['table'] = forecast(rows, state, window)
        storage.write(work / 'receipt.json', dict(fit=key, origin=origin, sha256=storage.file_hash(f),
                      bytes=f.stat().st_size, support=state['support'], window=window,
                      models=sum(len(v) for v in state['models'].values())))
    fresh = storage.publish(train, save)
    parent.checked(train, 'fit.joblib', key, origin)
    def score(work):
        state = joblib.load(train / 'fit.joblib')
        table = forecast(rows, state, window)
        if fresh and not table.equals(created['table']):
            raise ValueError('In-memory predictions differ from reloaded fits')
        created['predicted'] = table
        f = work / 'oof.parquet'
        pq.write_table(table, f, compression='zstd')
        storage.write(work / 'receipt.json', dict(fit=key, origin=origin, sha256=storage.file_hash(f),
                      bytes=f.stat().st_size, rows=table.num_rows, fit_receipt=storage.file_hash(train / 'receipt.json')))
    new_predictions = storage.publish(result, score)
    record, table = verify_fold(roots, key, calendar, window, rows, reload=not new_predictions)
    if new_predictions and not table.equals(created['predicted']):
        raise ValueError('Published OOF readback differs')
    return record, record['models'] if fresh else 0, int(new_predictions)


def run(layout, binding, objects, meter):
    if (binding['membership']['missing'] or binding['membership']['master']['missing']
            or tuple(binding['membership']['partitions']) != inputs.archive.QUARTERS):
        raise ValueError('A full, frozen fund delivery is required')
    key, spec, roots, folder = design(layout, binding)
    with study.track(layout.scope('training', 'development'), 'fit', spec) as trial, threadpool_limits(limits=1):
        if trial.key != key:
            raise ValueError('Unexpected study identity')
        print('fit', key, trial.attempt, flush=True)
        new_input = storage.publish(folder, lambda temp: inputs.write(temp, layout, binding, objects))
        receipt = inputs.verify(folder, binding)
        rows, calendar = panel(folder, objects)
        windows = slices(calendar)
        previous = {role: storage.tree_bytes(root) if root.is_dir() else 0 for role, root in roots.items()}
        records, new_models, new_scores = {}, 0, 0
        # Late complete block is representative of the longest training window.
        for j, window in enumerate([windows[-2], *windows[:-2], windows[-1]]):
            before = time.monotonic()
            entry, count, preds = checkpoint(roots, key, calendar, window, rows, spec['protocol']['pilots'])
            if set(entry['support']) != set(spec['protocol']['pilots']):
                raise ValueError('Changed theme roster')
            records[window[0]] = entry
            new_models += count
            new_scores += preds
            if j == 0 and count:
                measure = meter.snapshot()
                estimated = len(windows) * sum(storage.tree_bytes(r / window[0]) for r in roots.values())
                free = shutil.disk_usage(roots['training']).free
                budget = dict(resources=measure, free=free, estimated_bytes=estimated, parallel_folds=1,
                              projected_fit_seconds=(time.monotonic() - before) * len(windows))
                print('probe', json.dumps(budget), flush=True)
                storage.publish(roots['training'] / 'probe', lambda p: storage.write(p / 'budget.json', budget))
                if free <= 2 * estimated or measure['system_available_physical_bytes'] < measure['job_peak_commit_bytes']:
                    raise RuntimeError('Insufficient room to scale the measured fold')
        manifest = dict(fit=key, spec=spec, inputs=storage.digest(receipt), folds=[records[k] for k in sorted(records)])
        def publish(work):
            storage.write(work / 'fit.json', manifest)
            storage.write(work / 'identity.json', dict(digest=storage.digest(manifest)))
        storage.publish(roots['training'] / 'summary', publish)
        if storage.digest(parent.verified_manifest(roots, key)) != storage.digest(manifest):
            raise ValueError('Published summary mismatch')
        trial.result = dict(fit=key, manifest=storage.digest(manifest), input=spec['projection'],
                   new_input=new_input, new_fits=new_models, new_oof=new_scores, folds=len(records),
                   models=sum(v['models'] for v in records.values()), forecasts=sum(v['rows'] for v in records.values()),
                   bytes={**{k: storage.tree_bytes(d) - previous[k] for k, d in roots.items()},
                          'input': storage.tree_bytes(folder) if new_input else 0}, resources=meter.snapshot())
        print(json.dumps(trial.result), flush=True)
        return trial.result
