"""Independent T1 and T2 ETF development study, using the registered T6 A2 32 inputs."""
import argparse
from collections import Counter
import json
import inspect
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import (pipeline,resources,storage,study,t12_a2_fit as core,t12_backtest as preset,
               t12_backtest_signals as signals,t2_etf,t2_etf_data as source,t2_training,
               t2_tech_aligned as base,t2_tech_vtwo as tech,t7_hierarchy_inputs as hierarchy)
from .layout import safe_child
from .t2_tech_aligned import src,fit

VARIANT = core.DESIGN['variant']
DEV = 'development'
ENTRY = 'python -B -m tickmark.t12_a2 run --plan T12_PLAN_SHA'


def code():
    return dict(files=pipeline._implementation('t12_a2_fit','t6_a2_plan','t6_a2_data','t2_tech_shared',
                't3_sector_estimators','t2_tech_fit','t2_tech_features','t2_etf_models',
                't2_etf_data','t2_tech_inputs','t3_long_baseline','t3_sector_plan','t1_history',
                't2_etf_legacy','t2_etf','storage'),versions=base.code()['libraries'])


def preflight(project,key):
    """Use the plan only to identify component releases. No T3 account dependency."""
    p = storage.read(safe_child(preset.folder(project,'training',key),'plan.json'))
    if storage.digest(p) != key or p['schema'] != preset.SCHEMA or p['policy'] != preset.policy():
        raise ValueError('Wrong reference preset')
    cfg = pipeline.CONFIG
    if cfg['development_end_exclusive'] != src.CUT or src.CUT != '2026-01-01':
        raise ValueError('Wrong development cutoff')
    t1,t2 = p['T1'],p['T2']
    snap = t1['snapshot']
    ref = t2_training._t1_reference(project,DEV,snap,src.CUT,historical=True)
    if (not ref or ref != t1['forecast'] or ref['primary_forecast']['cutoff'] != src.CUT or
        hierarchy._cash_binding(project,ref['run_id'],ref['dataset_id']) != t1['cash_binding']):
        raise ValueError('T1 historical forecast or cash binding changed')
    old,receipt = preset._fit(project,p['reference']['tech_run'],tech.VARIANT)
    current,original,args = tech.preflight(project,cfg,t2['linkage'])
    b = current['inputs']
    if (storage.digest(current) != storage.digest(old) or receipt != t2['fit'] or
        not receipt['reload_verified'] or b['snapshot'] != snap or b['reference_manifest'] != t2['index']):
        raise ValueError('Technology reference changed')
    sector,_ = preset._fit(project,t2['industry_run'],t2_etf.VARIANT,by_run=True)
    broad = source.preflight(project,cfg,snapshot=snap,symbols=source.DAILY.SYMBOLS)
    control = t2_etf.preflight(project,cfg,snapshot=snap)
    if not broad['ready'] or not control['ready'] or control['delivery_id'] != sector['delivery_id']:
        raise ValueError('Sector or market archive changed')
    if [s for s in broad['symbols'] if s not in ('QQQ','SPY')] != t2['sectors']:
        raise ValueError('Changed sector universe')
    common = dict(entry=ENTRY,plan=key,cutoff=src.CUT,delivery_id=broad['delivery_id'],
                  technology=storage.digest(original['binding']),snapshot=snap,
                  implementation=code(),runner=storage.digest([inspect.getsource(f) for f in (preflight,inputs)]))
    return p,common,broad,original,args


def profile_path(project):
    return project.path('training','engineering','t12',VARIANT,storage.digest(code())+'.json')


def benchmark(project,meter):
    path = profile_path(project)
    if path.exists():
        return storage.read(path)
    first = base.resource_check(meter)
    raw = base.synthetic(n=1600,width=27)
    routes = {'fund_'+s:dict(theme=str(i%9),anchor=raw['symbols'][1+i%9])
              for i,s in enumerate(raw['symbols'][1:])}
    p = core.build(raw,'tech',routes)
    p['starts'] = p['starts'][-2:]
    t,r = [project.path(k,'engineering','t12',VARIANT) for k in ('training','results')]
    for root in (t,r):
        root.mkdir(parents=True,exist_ok=True)
    def check():
        return base.resource_check(meter)
    with tempfile.TemporaryDirectory(dir=t) as a,tempfile.TemporaryDirectory(dir=r) as b:
        params = p,'synthetic',Path(a)/'unit',Path(b)/'unit',check
        start = perf_counter()
        receipt,delta = core.publish(*params)
        sec = perf_counter()-start
        again,added = core.publish(*params,verify=True)
        if receipt != again or any(added.values()):
            raise ValueError('Synthetic reload is not idempotent')
    final = check()
    result = dict(spec=path.stem,threads=1,rows=int(np.isfinite(p['y'][121:]).sum()),
                  synthetic=True,fits=receipt['fits'],seconds=sec,bytes=delta,resources=final,
                  io={k:final[k]-first[k] for k in ('io_read_bytes','io_write_bytes')})
    storage.atomic_write(path,result)
    return result


def inputs(project,plan,broad,original,args):
    """Both ETF panels must share the admitted calendar and clock version."""
    binding,(primary,_,meta) = src.preflight(project,*args)
    if storage.digest(binding) != storage.digest(original['binding']):
        raise ValueError('Changed technology release')
    p = source.load(project,broad)
    src._clocks(project,primary,p,meta)
    yield 'market',p
    yield 'sector',p
    t = src._panel(project,primary,binding)
    src._clocks(project,primary,t,meta)
    idx,sha = base.check(project,original,plan['T2']['linkage'])
    if (sha != plan['T2']['index'] or idx['data_hashes'] != t['audit']['input_sha256'] or
        idx['folds'] != fit.fold_grid(t) or p['decision_at'] != t['decision_at']):
        raise ValueError('Technology history or folds differ from registered V1')
    yield 'tech',t


def controls(project,plan,panels):
    p = panels['market']
    calendar = dict(zip(p['days'],p['clocks']['decision_at'],strict=True))
    reference = signals._t1_forecasts(project,plan,calendar)
    idx = {d:i for i,d in enumerate(p['days'])}
    p['ref'] = np.full_like(p['y'],np.nan)
    for d,items in reference.items():
        i = idx[d]
        for sym,row in items.items():
            if (row['execution_start'] != p['clocks']['opened'][i+1] or
                row['end_at'] != p['clocks']['closed'][i+5]):
                raise ValueError('T1 horizon mismatch')
            p['ref'][i,p['symbols'].index(sym)] = row['own_return_5d']
    q = panels['tech']
    ref = np.full_like(q['y'],np.nan)
    field = plan['policy']['T2']['primary']
    cols = ('session','decision_at','target_etf','execution_start','end_at','theme_anchor',field)
    for row in signals._project(signals._tech_path(project,plan),cols,set(q['days'])):
        i,j = idx[row['session']],q['symbols'].index(row['target_etf'])
        if (np.isfinite(ref[i,j]) or row['decision_at'] != q['clocks']['decision_at'][i]
            or row['theme_anchor'] != q['anchor'][j] or not np.isfinite(row[field])):
            raise ValueError('Unexpected technology control')
        if i+core.GAP < len(q['days']) and (row['execution_start'] != q['clocks']['opened'][i+1]
                                            or row['end_at'] != q['clocks']['closed'][i+5]):
            raise ValueError('T2 horizon mismatch')
        ref[i,j] = row[field]
    q['ref'] = ref
    if (np.isfinite(ref).sum() != plan['T2']['fit']['rows'] or
        any(not np.all(np.isfinite(z['ref']).any(axis=0)) for z in panels.values())):
        raise ValueError('Reference coverage incomplete')


def train(project,key,ready,meter,verify):
    plan,common,broad,original,args = ready
    profile = profile_path(project)
    bench = storage.read(profile)
    def monitor():
        return base.resource_check(meter)
    initial = monitor()
    if (bench['spec'] != profile.stem or shutil.disk_usage(project.training).free < base.MAX_WRITE or
        initial['system_available_physical_bytes'] < 2*bench['resources']['job_peak_commit_bytes']):
        raise RuntimeError('Representative fold or resource headroom unavailable')
    scope = project.scope('training',DEV)
    panels,receipts = {},{}
    delta = Counter(fits=0,training=0,results=0,analysis=0)
    def spec(target):
        return dict(**common,protocol=dict(core.DESIGN,target=target))
    with study.track(scope,'fit',spec('T1')) as first, study.track(scope,'fit',spec('T2')) as second:
        for kind,raw in inputs(project,plan,broad,original,args):
            trial = first if kind=='market' else second
            sub = 't1' if kind=='market' else 't2'
            t,r = [project.path(role,DEV,sub,VARIANT,trial.key,kind) for role in ('training','results')]
            p = core.build(raw,kind,original['binding']['routing'])
            if len(p['symbols']) != dict(market=2,sector=11,tech=27)[kind]:
                raise ValueError('Unexpected universe')
            monitor()
            receipt,added = core.publish(p,trial.key,t,r,monitor,verify)
            receipts[kind] = dict(**receipt,input_hashes=raw['audit']['input_sha256'])
            delta.update(added)
            if kind == 'sector':
                rs = t2_etf._compound(raw['returns'],20,2)
                p['ref'] = rs[:,[raw['symbols'].index(s) for s in p['symbols']]] - rs[:,:1]
            del p['x'],p['reasons']
            panels[kind] = p
            print(json.dumps(dict(panel=kind,run=trial.key,added=added,forecasts=receipt['rows'],
                                  seconds=monitor()['elapsed_s'])),flush=True)
        first.result = dict(target='T1',variant=VARIANT,run=first.key,market=receipts['market'])
        second.result = dict(target='T2',variant=VARIANT,run=second.key,sector=receipts['sector'],tech=receipts['tech'])
    pair = dict(T1=first.key,T2=second.key)
    run = storage.digest(pair)
    from . import t12_a2_score as score
    comparison = dict(protocol=dict(core.DESIGN,target='T2'),fit_identity=second.result,
                      protocol_id=storage.digest(spec('T2')['protocol']),fits=pair,
                      market=storage.digest(first.result),aggregation='equal dates, equal instruments',
                      implementation=pipeline._implementation('t12_a2_score','t2_tech_metrics',
                      't2_tech_scoring','t2_rank1','t12_backtest_signals','t1_fit','t1_anchor','t12_a2'))
    with study.track(scope,'evaluation',comparison,planned_fit=second.key) as trial:
        folder = project.path('analysis',DEV,'t12',VARIANT,trial.key)
        if verify and not folder.is_dir():
            raise ValueError('No saved evaluation')
        def report(dest):
            controls(project,plan,panels)
            return score.save(dest,run,panels)
        manifest,added = fit.publish(folder,dict(run=run,fits=pair,evaluation=trial.key),
                                     ['summary.json','report.md'],report)
        delta['analysis'] += added
        if verify and any(delta.values()):
            raise ValueError('Extra payload on verification')
        trial.result = dict(run=run,fits=pair,evaluation=trial.key,report=str(folder/'report.md'),
                            verified=verify,delta=dict(delta),resources=monitor(),
                            summary=manifest['result'],hash=storage.digest(manifest))
    return trial.result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['benchmark','status','run','verify'])
    parser.add_argument('--plan')
    opts = parser.parse_args()
    meter = resources.JobMeter()
    project = pipeline.LAYOUT
    with threadpool_limits(limits=1):
        if opts.action == 'benchmark':
            result = benchmark(project,meter)
        else:
            if not opts.plan:
                parser.error('--plan is required')
            ready = preflight(project,opts.plan)
            if opts.action == 'status':
                result = dict(plan=opts.plan,ready=True,profile=profile_path(project).is_file(),
                              universe=ready[2]['symbols'],cutoff=src.CUT,
                              technology=ready[1]['technology'],resources=base.resource_check(meter))
            else:
                result = train(project,opts.plan,ready,meter,opts.action == 'verify')
    print(json.dumps(result,ensure_ascii=True,allow_nan=False))


if __name__ == '__main__':
    main()
