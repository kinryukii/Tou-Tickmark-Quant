"""Development-only T3 sector refit from original DATA plus verified cash continuity."""
import argparse
import json
import platform

from . import (data, labels, pipeline, storage, study, t3_core_coverage as coverage,
               t3_sector_evaluate as evaluation, t3_sector_inputs as inputs,
               t3_sector_plan as plan, t3_sector_train as training)
from .layout import safe_child
from .resources import JobMeter

NAME = 'cash-sectors-v1'
COMPARISON = 'same_fold_en8_tree8'
PROTOCOL = dict(plan.RULES, design=NAME, comparisons=dict(plan.RULES['comparisons'],
                ab='same-roster same-fold local .5 EN8 + .5 Tree8; fresh fit, no archived scores'),
                prerequisite='positive 20d historical semiconductor stock-day gain with unchanged prior support',
                admission='historical proxy only; no MOOMOO, no formal period or promotion')


def source(layout, key):
    if pipeline.CUTOFF != data.HARD_STOP:
        raise ValueError('Unexpected development boundary')
    return dict(coverage.identity(layout, key), target='T3', comparison_AB=COMPARISON,
                implementation=[storage.file_hash(p) for p in (__file__, labels.__file__, inputs.__file__)])


def build(layout, source_spec, dest):
    loaded, receipt, audit = coverage.market(layout, source_spec, check=True)
    print('coverage', audit['links'], audit['themes'][coverage.groups.PLAN['primary']],
          audit['example']['counts'], flush=True)
    storage.write(dest / 'coverage.json', audit)
    receipt['coverage_sha256'] = storage.file_hash(dest / 'coverage.json')
    inputs.assemble(source_spec, dest, loaded, receipt)
    if storage.digest(source(layout, source_spec['cash'])) != storage.digest(source_spec):
        raise ValueError('Development inputs changed during projection')


def checked(folder, spec):
    meta = inputs.verified(folder, spec)
    path = safe_child(folder, 'coverage.json')
    if (meta['daily']['coverage_sha256'] != storage.file_hash(path)
            or meta['daily']['cash'] != spec['cash'] or meta['daily']['strict_admission'] is not False):
        raise ValueError('Invalid coverage or supplement identity')
    audit = storage.read(path)
    if (audit['links'] != spec['accepted'] or audit['last'] != max(meta['calendar'])
            or audit['themes'][coverage.groups.PLAN['primary']]['gained'] <= 0):
        raise ValueError('No verified semiconductor coverage gain')
    return meta


def directory(layout, spec):
    return layout.path('results', 'development', 't3', NAME, 'inputs', storage.digest(spec))


def prepare(layout, key, meter):
    spec = source(layout, key)
    dest = directory(layout, spec)
    registration = dict(protocol=dict(PROTOCOL, phase='coverage_then_projection'), input=spec)
    with study.track(layout.scope('training', 'development'), 'fit', registration) as trial:
        print('registered', trial.key, trial.attempt, flush=True)
        created = storage.publish(dest, lambda f: build(layout, spec, f))
        m = checked(dest, spec)
        trial.result = dict(input=m['id'], version=m['version'], sha256=m['sha256'], created=created,
                            new_fits=0, new_bytes=storage.tree_bytes(dest) if created else 0,
                            coverage=m['daily']['coverage_sha256'], resources=meter.snapshot())
        print(json.dumps(trial.result), flush=True)
        return trial.result


def experiment(layout, key, spec=None):
    if spec is None:
        spec = source(layout, key)
    folder = directory(layout, spec)
    m = checked(folder, spec)
    libraries = [platform.python_version(), training.np.__version__, training.sklearn.__version__,
                 training.joblib.__version__, training.pa.__version__]
    fit = dict(protocol=PROTOCOL, source=m['id'], panel=m['sha256'], data=m['version'],
               cash=key, comparison_AB=COMPARISON, coverage=m['daily']['coverage_sha256'],
               code=[storage.file_hash(p) for p in (plan.__file__, training.models.__file__, training.__file__)],
               libraries=libraries)
    design = storage.digest(dict(stage='fit', spec=fit))
    roots = {r: layout.path(r, 'development', 't3', NAME, design) for r in ('training', 'results')}
    return design, fit, folder, m, roots


def bound(layout, key):
    spec = source(layout, key)
    design, fit, folder, m, roots = experiment(layout, key, spec)
    manifest = training.verified_manifest(roots, design)
    if storage.digest(fit) != storage.digest(manifest['spec']):
        raise ValueError('Changed broad sector training plan or input')
    return spec, (folder, m, {'mode':'confirmed_cash', 'key':key}, roots, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train', 'evaluate', 'verify', 'status'))
    parser.add_argument('--cash-evidence', required=True)
    args = parser.parse_args()
    layout, key = pipeline.LAYOUT, args.cash_evidence
    meter = JobMeter()
    if args.stage == 'prepare':
        return prepare(layout, key, meter)
    if args.stage == 'status':
        _, (folder, m, _, _, manifest) = bound(layout, key)
        print(json.dumps(dict(input=m['id'], fit=manifest['fit'], rows=manifest['rows'],
                              models=manifest['regressors'], coverage=str(folder / 'coverage.json'))))
        return
    registered = experiment(layout, key)
    if args.stage == 'evaluate':
        return evaluation.evaluate_experiment(layout, registered, meter)
    return training.run_experiment(layout, registered, meter, verify=args.stage == 'verify')


if __name__ == '__main__':
    main()
