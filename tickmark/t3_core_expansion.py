"""Nine historical T3 themes on a cash-verified broad-sector baseline, from DATA only."""

import inspect

from . import (data, pipeline, storage, t3_cash_study as broad, t3_core_coverage as coverage,
               t3_hierarchy as hierarchy, t3_peer_evaluate as evaluation, t3_peer_groups as policy,
               t3_peer_inputs as inputs, t3_peer_train as training)
from .resources import JobMeter

NAME = 'cash-peer-expansion-v1'
THEMES = tuple(policy.ANCHORS)
CUTOFF = data.HARD_STOP


def protocol(binding):
    if tuple(binding['study_themes']) != THEMES or set(binding['anchors']) != set(THEMES):
        raise ValueError('Every preregistered theme must be accounted for')
    return dict(policy.PLAN, design=NAME, pilots=THEMES, broad_reference=broad.NAME,
                readiness='fit only when each fold has sufficient mature dates, rows and multi-stock support',
                state='DATA prior close only, current corrected XLK. No archived T2 state or inherited predictions.',
                tests='peer-local ridge primary; fund, tree, RS20 and fresh XLK J on matched support for diagnosis',
                uncertainty='joint high-cost calendar blocks across all nine predeclared themes including unavailable',
                fallback='no prediction without eligibility; no cross-theme stacking or industry reassignment')


def bind(layout, key):
    source, objects = broad.bound(layout, key)
    manifest = objects[-1]
    binding = dict(cash=key, parent=manifest['fit'], manifest=storage.digest(manifest),
                   membership=source['membership'], anchors=inputs.technology(layout.data),
                   study_themes=THEMES, market=storage.digest(source),
                   readers=[storage.file_hash(p) for p in (broad.__file__, coverage.__file__)],
                   implementation=storage.digest([inspect.getsource(f) for f in (bind, market, previous_state, clocks)]))
    protocol(binding)
    return binding, objects


def market(layout, binding, objects):
    source = broad.source(layout, binding['cash'])
    if (storage.digest(source) != binding['market'] or objects[1]['id'] != binding['market']
            or storage.digest(objects[-1]) != binding['manifest'] or objects[-1]['fit'] != binding['parent']
            or binding['membership'] != source['membership']):
        raise ValueError('Inconsistent broad market or membership binding')
    loaded, receipt, _ = coverage.market(layout, source)
    if (loaded[0]['version'] != objects[1]['version'] or
            storage.digest(receipt['raw_xlk']) != storage.digest(objects[1]['daily']['raw_xlk'])):
        raise ValueError('Mismatched daily delivery')
    return loaded


def previous_state(prices, series, day, clock):
    """All features stop at i-1. A gap breaks a window, including a source/strategy switch."""
    days = prices.days
    i = prices.index[day]
    if not day <= clock < CUTOFF or clock != prices.sessions[day][2]:
        raise ValueError('Wrong decision time')
    state = {}
    for theme, bars in series.items():
        state[policy.ANCHORS[theme]] = {'return_' + str(width):
            policy.fund_gain(bars, days, i - 1 - width, i - 1) for width in (5, 20)}
    parent = None
    if i >= 21:
        paths = policy.sectors.paths
        bars = [paths._maybe_bar(prices, policy.PARENT, d, clock) for d in days[i-21:i]]
        if all(b is not None for b in bars) and len({b.get('tri_segment') for b in bars}) == 1:
            parent = paths._gain(bars[0], bars[-1])
    state[policy.PARENT] = dict(return_20=parent)
    return state


def clocks(layout, binding, calendar, prices):
    if not calendar or max(calendar) >= CUTOFF or set(binding['anchors']) != set(THEMES):
        raise ValueError('Incompatible anchor projection')
    series = {}
    for theme, src in binding['anchors'].items():
        if src['symbol'] != policy.ANCHORS[theme] or src['end_exclusive'] > CUTOFF:
            raise ValueError('Unknown or out-of-bounds fund')
        # The shared ETF reader verifies hashes, strategy segments and the delivered row counts.
        series[theme] = {d: r for d, r in inputs.etf._tech_rows(layout.data, src, {}) if d in prices.index}
    states = {d: previous_state(prices, series, d, c) for d, c in calendar.items()}
    return states, series


def broad_intro(layout, objects, meter, result, peer_manifest):
    from pathlib import Path
    folder, meta, _, roots, parent = objects
    key = parent['fit']
    registered = (key, parent['spec'], folder, meta, roots)
    receipt = broad.evaluation.evaluate_experiment(layout, registered, meter)
    path = Path(receipt['report'])
    summary = storage.read(path)
    if (storage.file_hash(path) != receipt['sha256'] or summary['fit'] != result['parent']
            or summary['input'] != meta['id'] or summary['data'] != meta['version']
            or summary['start'] != result['first'] or summary['end'] != result['last']):
        raise ValueError('Parent evaluation version or period mismatch')
    evidence = storage.read(folder/'coverage.json')
    primary = evidence['themes'][policy.PLAN['primary']]
    active = sum(any(r['support'][theme]['eligible'] for r in peer_manifest['folds']) for theme in THEMES)
    passed = [hierarchy.DISPLAY[k] for k,v in result['findings'].items() if all(v['checks'].values())]
    names = '、'.join(receipt['conditional_pass']) or '无'
    methods = dict(parts='正负收益分别拟合的浅树', en='弹性网', huber='Huber 损失提升树',
                   hist='直方图梯度提升', ridge='岭回归', hinge='分段线性岭回归')
    sectors = dict(XLY='可选消费', XLC='通信服务', XLI='工业', XLK='科技', XLF='金融',
                   XLV='医疗保健', XLP='日常消费')
    lines = [
        '## 覆盖核对与训练范围', '',
        f"本轮接通 {evidence['links']:,} 个已核实的分红断点。半导体在 {primary['eligible']:,} 个同口径候选股票日中，"
        f"具备连续 20 日价格的从 {primary['before']:,} 增至 {primary['after']:,}，"
        f"至少两只可比的日期从 {primary['two_before']:,} 增至 {primary['two_after']:,}。"
        '这些数字仅验证行情。标签和模型门槛另计。', '',
        f"六个主行业及日常消费短窗共 {len(parent['folds'])-1} 个外层窗口，另有一次期末拟合。"
        f"九个主题中有 {active} 个至少在一个窗口满足训练门槛。"
        f"通过全部预设开发检查的主行业为{names}，细分组为{'、'.join(passed) or '无'}。", '',
        '预测和对照的核验状态以本次运行记录为准。'
        '同一股票可以属于多个主题，不能将跨主题结果合计为组合收益。'
        '最低可执行资金未测，当前无建议使用金额。', '',
        '## 一级行业的选股差异', '',
        '六个主行业分别使用 8 项基础特征加行业专属列，日常消费独立使用短窗口特征。'
        '技术指标使用与历史价格口径相容的收益和相对变化。模型逐折拟合，各折仅使用当时已成熟的标签。', '',
        '| 行业 | 专属算法 | 输入列数 | 成熟训练候选行 | 可拟合窗口 |',
        '|---|---|---:|---:|---:|']
    for name in broad.plan.ACTIVE:
        algo = methods[broad.plan.CHALLENGE[name]]
        width = len(broad.plan.feature_names(name, 'custom'))
        eligible = meta['counts'][name]['custom_mature']
        admitted = summary['sectors'][name]['admitted_main']
        lines.append(f"| {sectors[name]} {name} | {algo} | {width} | {eligible:,} | {admitted} |")
    lines += ['', '成熟训练候选按全部开发期样本去重统计，未跨折重复累加。'
        '下表按首选五日收益差取均值，单位为基点，按压力成本扣减。'
        '正值有利于行业专属模型。下界按 20 日分块，对六个行业和两个对照联合校正。'
        '日常消费只有短窗与 20 日相对强弱的比较，不参加六行业的联合检验。', '',
        '| 行业 | 可打分股票日 | 可核对天数 | 相对等权 | 等权差值下界 | 相对强弱 | 强弱差值下界 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    fmt = hierarchy.fmt
    lower = summary['joint']['20']['comparisons']
    for name in broad.plan.ACTIVE:
        item = summary['sectors'][name]
        delta = item['main']['delta']
        def bound_value(arm):
            return fmt(lower.get(name+'/'+arm, {}).get('lower'))
        lines.append(f"| {name} | {item['coverage']['J']['scored']:,} | {item['main']['paired']} | "
                     f"{fmt(delta.get('J-fixed',{}).get('high'))} | {bound_value('fixed')} | "
                     f"{fmt(delta['J-rs20']['high'])} | {bound_value('rs20')} |")
    lines += ['', '### 相同样本上的特征和算法归因', '',
              '32 项量价采用连续总收益和相邻不重叠区间的量额变化，属于旧版因子的适配。'
              '左侧固定直方图梯度提升，在三个特征版本共同可训练、可打分的样本上比较。'
              '右侧从各行业的基础特征和参考算法出发，在另一组共同样本上分别替换行业特征、算法和两者。'
              '两组的可比日期不同，单位为压力成本后基点。', '',
              '| 行业 | 三版本天数 | 32 减 8 | 34 减 8 | 32 减 34 | 归因天数 | 只换特征 | 只换算法 | 两者都换 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in broad.plan.PRIMARY:
        item = summary['sectors'][name]
        bridge, factor = item['bridge'], item['factorial']
        bridge_diffs = ' | '.join(fmt(bridge['delta'][k]['high']) for k in ('H32-H8','H34-H8','H32-H34'))
        decomposition = ' | '.join(fmt(factor['delta'][k]['high']) for k in ('F-L','M-L','J-L'))
        lines.append(f"| {name} | {bridge['paired']} | {bridge_diffs} | {factor['paired']} | {decomposition} |")
    lines += ['', '### 同行模型相对个股模型', '',
              '下表按同一主题、同一批股票和同一岭回归算法比较。'
              '覆盖分母是至少两只符合行业和排名条件的日期。收益均为扣除压力成本后的五日差值，单位为基点。'
              '区间使用 20 日分块并对九组联合校正。没有足够训练样本的窗口保留为空。', '',
              '| 细分组 | 已拟合窗口 | 可比较日 / 入围日 | 双方收益可核对日 | 首选不同日 | 差值 | 95% 区间 |',
              '|---|---:|---:|---:|---:|---:|---|']
    for theme in THEMES:
        rec = result['findings'][theme]
        n = sum(r['support'][theme]['eligible'] for r in peer_manifest['folds'])
        pair = rec['comparisons']['peer-local']
        stats = pair['delta']
        ci = rec['high_cost_intervals']['20']['central_95pct_familywise_bps']
        band = f"{fmt(ci[0])} 至 {fmt(ci[1])}" if ci else '样本不足'
        lines.append(f"| {hierarchy.DISPLAY[theme]} | {n} | {pair['compared']} / {rec['possible']} | "
                     f"{stats['days']} | {stats['different']} | {fmt(stats['high'])} | {band} |")
    lines += ['', f"行业评价版本 `{receipt['evaluation']}`。现金证据版本 `{meta['daily']['cash']}`。", '']
    return lines, receipt


def execute(layout, key, stage):
    meter = JobMeter()
    binding, objects = bind(layout, key)
    if stage == 'status':
        design, _, roots, folder = training.design(layout, binding)
        info = dict(parent=binding['parent'], fit=design, anchors=policy.ANCHORS, inputs=folder.is_dir(),
                    cutoff=CUTOFF, fitted=False)
        if (roots['training'] / 'summary').is_dir():
            m = training.parent.verified_manifest(roots, design)
            r = inputs.verify(folder, binding)
            if storage.digest(r) != m['inputs']:
                raise ValueError('Changed peer input')
            info.update(fitted=True, folds=len(m['folds']), models=sum(t['models'] for t in m['folds']),
                        coverage=r['audit']['example']['day'])
        return info
    if stage in ('train','run'):
        fit = training.run(layout, binding, objects, meter)
        if stage == 'train':
            return fit
    if stage not in ('run','evaluate'):
        raise ValueError('Invalid stage')
    receipt, result, audit, manifest = evaluation.evaluate(layout, binding, objects, meter)
    evidence, extra = hierarchy.diagnostics(layout, objects, result, manifest)
    intro, parent_receipt = broad_intro(layout, objects, meter, result, manifest)
    notes = hierarchy.summarize(result, audit, manifest, extra, intro)
    published = hierarchy.publish_summary(layout, NAME, result, notes)
    return dict(evaluation=receipt, diagnostics=evidence, analysis=published, sectors=parent_receipt,
                training=fit if stage == 'run' else None)
