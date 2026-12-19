"""Public command for the opt-in T3 historical peer hierarchy. Never invokes formal testing."""
from collections import defaultdict
import inspect
from math import isclose
from statistics import fmean

import pyarrow.parquet as pq

from . import (data, pipeline, storage, study, t3_peer_groups as policy, t3_peer_inputs as inputs,
               t3_peer_train as training, t3_peer_evaluate as evaluation)
from .layout import safe_child
from .resources import JobMeter

DISPLAY = dict(semiconductors='半导体', software='软件', cloud='云计算', cybersecurity='网络安全',
               internet='互联网', communications='通信', gaming='游戏', ai_and_robotics='人工智能与机器人',
               digital_infrastructure='数字基础设施')
TITLES = {'peer-local': 'ETF 与同行信息相对个股', 'fund-local': 'ETF 信息相对个股',
          'peer-fund': '同行信息相对已含 ETF', 'tree-peer': '树模型相对同特征岭回归',
          'peer-rs20': '完整岭回归相对 20 日强弱', 'peer-legacy': '完整岭回归相对旧 XLK 模型'}


def fmt(x, digits=1):
    return '无' if x is None else f'{x:,.{digits}f}'


def aligned_comparisons(calendar, records, findings):
    """Post-exposure reconciliation of existing picks. No score choice or new trading rule."""
    choices = defaultdict(dict)
    for r in records:
        k = r['theme'], r['comparison']
        if r['date'] in choices[k]:
            raise ValueError('Duplicated paired decision')
        choices[k][r['date']] = r
    components = ('fund-local', 'peer-fund', 'peer-local')
    legacy, aligned = {}, {}
    for theme in findings:
        old = choices[theme, 'peer-legacy']
        legacy[theme] = [old.get(day, {}).get('high') for day in calendar]
        common = []
        for day in calendar:
            group = [choices[theme, comparison].get(day) for comparison in components]
            if not any(group):
                continue
            if not all(group):
                raise ValueError('Unmatched ablation days')
            a, b, whole = group
            if (a['control'] != whole['control'] or b['candidate'] != whole['candidate']
                    or a['candidate'] != b['control'] or len({r['eligible'] for r in group}) != 1):
                raise ValueError('Unmatched ablation picks')
            if any(r['gross'] is None for r in group):
                continue
            if not all(isclose(a[k]+b[k], whole[k], abs_tol=1e-8) for k in ('gross','normal','high')):
                raise ValueError('Paired returns or costs do not reconcile')
            common.append(group)
        aligned[theme] = dict(dates=len(common), high={name: fmean(g[i]['high'] for g in common) if common else None
                              for i,name in enumerate(components)})
        for label, item in findings[theme]['comparisons'].items():
            daily = choices[theme, label]
            valid = [r for r in daily.values() if r['gross'] is not None]
            spec = item['delta']
            if (len(daily) != item['compared'] or len(valid) != spec['days']
                    or (valid and any(not isclose(fmean(r[k] for r in valid), spec[k], abs_tol=1e-8)
                                      for k in ('gross', 'normal', 'high')))):
                raise ValueError('Paired ledger and aggregate disagree')
    ci = policy.intervals._block_confidence(list(zip(*legacy.values(), strict=True)),
                                           list(legacy), policy.intervals.REPLICATES)
    return dict(on_common_days=aligned, legacy_intervals=ci)


def diagnostics(layout, objects, result, manifest):
    """A new evaluation identity for the explicitly post-hoc checks. Do not refit."""
    key = manifest['fit']
    domain = manifest['spec']['protocol']['design']
    spec = dict(fit_identity=dict(fit=key, manifest=storage.digest(manifest)),
                protocol_id=storage.digest(manifest['spec']['protocol']),
                purpose='post-exposure common-day attribution and high-cost interval vs bound sector comparator',
                stage='exploratory_only', base=result['evaluation'], file=result['picks_sha256'],
                method=policy.PLAN['bootstrap'], no_selection=True,
                code=storage.digest(inspect.getsource(aligned_comparisons)))
    with study.track(layout.scope('training', 'development'), 'evaluation', spec, planned_fit=key, weight=.5) as trial:
        dest = layout.path('results','development','t3',domain,trial.key)
        path = layout.path('results','development','t3',domain,result['evaluation'],'picks.parquet')
        if storage.file_hash(path) != result['picks_sha256']:
            raise ValueError('Changed pairwise pick history')
        def build(folder):
            sessions = [d for d in sorted(objects[1]['calendar']) if d >= policy.PLAN['outer']]
            rows = pq.read_table(path, use_threads=False).to_pylist()
            record = aligned_comparisons(sessions, rows, result['findings'])
            storage.write(folder / 'diagnostics.json', dict(**record, design=trial.key, source=result['evaluation']))
            storage.write(folder / 'hash.json', dict(sha256=storage.file_hash(folder / 'diagnostics.json')))
        fresh = storage.publish(dest, build)
        info = safe_child(dest,'diagnostics.json')
        digest = storage.file_hash(info)
        value = storage.read(info)
        if (value['design'] != trial.key or value['source'] != result['evaluation']
                or storage.read(safe_child(dest,'hash.json'))['sha256'] != digest):
            raise ValueError('Changed secondary diagnosis')
        trial.result = dict(fit=key, new_fits=0, new_diagnostics=fresh, report=str(info), sha256=digest,
                            bytes=storage.tree_bytes(dest) if fresh else 0)
        return trial.result, value


def summarize(result, audit, manifest, extra, intro=()):
    config = manifest['spec']['protocol']
    costs = config['costs']
    history = manifest['spec']['source']['inputs']
    checks = audit['release_check']['stats']
    blocked = audit['release_check']['blocked']
    index_url = inputs.master.archive.INDEX.replace('/resolve/', '/tree/')
    confirmed = audit['reproduction']
    fresh = 'cash' in history
    count = len(result['findings'])
    parent = '同轮重训的 XLK 行业模型' if fresh else '原 XLK 行业模型'
    summary = ('九个主题分别检查每折的成熟样本。' if fresh else '半导体是主检验，软件是并行验证。其余主题只检查覆盖。')
    if fresh:
        linkage = '行业与细分层共用同一份股票输入。按样本、证券、时间和排名核对同轮 XLK 折外预测。'
    else:
        linkage = f"已重建 {confirmed['rows']:,} 条原科技行业样本，全部字段一致。已关联 {confirmed['linked']:,} 条折外记录。"
    notes = [
        '# T3 分层选股研究',
        '',
        '历史开发复核，未晋级。正式测试与实盘未启用，当前无建议使用金额。',
        '',
        f"外层决策从 {result['first']} 到 {result['last']}，共 {result['dates']} 个交易日，"
        f"{len(manifest['folds'])} 个向前验证窗口。该区间已有研究暴露。各折只拟合起点前已经成熟的五日收益。",
        '',
        *intro,
        '## 同行模型与科技行业模型的比较', '',
        f'在同一天、同一批可打分股票中比较同行模型和{parent}。下表按五日首选收益差计，正值有利于同行模型。'
        f'区间按 {count} 个主题联合校正，仅供已暴露窗口的补充复核。', '',
        '| 主题 | 可比较天数 | 收益可核对天数 | 压力成本后差值（基点） | 95% 区间（基点） |',
        '|---|---:|---:|---:|---:|']
    for key in result['findings']:
        link = result['findings'][key]['comparisons']['peer-legacy']
        ci = extra['legacy_intervals'].get('20', {}).get(key, {}).get('central_95pct_familywise_bps')
        band = f'{fmt(ci[0])} 至 {fmt(ci[1])}' if ci else '样本不足'
        notes.append(f"| {DISPLAY[key]} | {link['compared']} | {link['delta']['days']} | {fmt(link['delta']['high'])} | {band} |")
    notes += ['', '## 股票池和分组',
        '',
        '大行业仍使用原行业归属、六个主行业和日常消费短窗口。基金持股只提供细分标签。'
        '13F 排名前 200 可训练，前 150 可打分。ETF 单独覆盖、跨行业或大行业待核实的股票不进入科技行业选股。',
        '',
        '每个数字按该日已披露且仍有效的最新基金持仓统计。多 ETF 在同一主题内按证券代码去重。'
        '跨主题保留多个标签，各主题独立观察，不能把各行相加。无法核实代码的持仓未计入证券数。',
        '',
        '| 细分行业 | 有申报的基金数 | 历史证券并集 | 日均 ETF 证券 | 日均仅 ETF | 日均与 13F 交集 | 日均交集内前 150 名且归属 XLK | 外层至少两只的天数 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for theme in policy.ANCHORS:
        a = audit['totals'][theme]
        counts = [fmt(a.get(k, 0)/audit['dates']) for k in ('unique', 'etf_only', 'overlap', 'parent_trade')]
        n = len(set(audit['sources']) & set(audit['cohorts'][theme]))
        notes.append(f"| {DISPLAY[theme]} | {n} | {audit['securities'].get(theme, 0)} | "
                     + ' | '.join(counts) + f" | {a.get('outer_comparison_days', 0)} |")
    all_names = audit['totals']['all']
    notes += ['', f"按全部主题去重后，历史日均有 {fmt(all_names['unique']/audit['dates'])} 只基金持股，"
              f"其中 {fmt(all_names['overlap']/audit['dates'])} 只同时进入 13F 前 200 名。"
              f"日均 {fmt(all_names['multi_theme']/audit['dates'])} 只证券具有多主题标签。", '',
              '## 细分研究的样本条件', '',
              '首折使用第一个外层决策前的成熟样本，期末只统计开发截止前的样本。两者均要求至少 120 个日期、240 条记录且至少 40 天有两只或更多股票。'
              '满足样本条件只表示可以尝试拟合，不能证明方法有效。所有主题都只统计原归属 XLK 的交集。', '',
              '| 细分行业 | 外层行情足够且有同行的天数 | 首折可拟合 | 期末成熟行数 | 期末日期 | 期末有同行的日期 | 期末可拟合 |',
              '|---|---:|---|---:|---:|---:|---|']
    for name in policy.ANCHORS:
        support = audit['readiness'][name]
        terminal = support['end']
        notes.append(f"| {DISPLAY[name]} | {audit['totals'][name].get('usable_comparison_days', 0)} | "
                     f"{'是' if support['initial']['eligible'] else '否'} | {terminal['rows']} | {terminal['dates']} | "
                     f"{terminal['multi']} | {'是' if terminal['eligible'] else '否'} |")
    notes += ['', '## 选股比较', '',
              summary + '选股前仅使用决策时已知的成员和上一完整交易日的行情。'
              '不足两只可打分的股票时不做同行排序。先锁定每个方法的首选，再检查收益，缺失不换人。',
              '',
              '训练目标为下一正常交易日开盘至第五日收盘的个股总收益减同期细分 ETF 总收益。'
              '表中数值是两个方法首选股票的五日收益差，单位为基点，正数有利于前一个方法。'
              f"成本按前五个交易日对应持仓的变化计算，常规 {costs['normal']:g} 基点，压力 {costs['high']:g} 基点。"
              '这是选股比较，未回放完整账户、成交或税务。', '']
    for theme, leaf in result['findings'].items():
        detail = leaf['comparisons']['peer-local']
        n = detail['delta']['days']
        interval = leaf['high_cost_intervals'].get('20', {}).get('central_95pct_familywise_bps')
        limits = f"{fmt(interval[0])} 至 {fmt(interval[1])} 基点" if interval else '有效配对不足'
        reasons = leaf['reasons']
        labels = {'missing_bar':'行情缺失', 'discontinuous_stock':'股票价格中断', 'fund_context_unavailable':'基金或母行业数据缺失',
                  'short_history':'历史过短', 'invalid_history':'价格不可用', 'insufficient_peers':'同行不足',
                  'fit_support':'训练样本不足', 'scored':'已打分'}
        diag = '，'.join(f"{labels.get(k,k)} {v}" for k, v in sorted(reasons.items()))
        gates = dict(coverage='覆盖', annual='跨年支持', paired='配对天数', different='不同首选数', uncertainty='压力成本下的统计区间')
        failed = '、'.join(gates[k] for k, v in leaf['checks'].items() if not v)
        notes += [f"### {DISPLAY[theme]} · {policy.ANCHORS[theme]}", '',
                  f"在 {leaf['possible']} 个至少有两只合资格同行的决策日中，{detail['compared']} 天可比较，"
                  f"{n} 天可核对双方收益。未通过的检查为{failed or '无，仍只作探索'}。", '',
                  f"逐只股票统计，{sum(reasons.values()):,} 条候选中有 {reasons.get('scored',0):,} 条可打分。{diag or '无可打分记录'}。", '',
                  '| 成对比较 | 可核对天数 | 首选不同 | 成本前 | 常规成本后 | 压力成本后 |',
                  '|---|---:|---:|---:|---:|---:|']
        for key, label in TITLES.items():
            if key == 'peer-legacy' and fresh:
                label = '完整岭回归相对同轮 XLK 模型'
            s = leaf['comparisons'][key]['delta']
            notes.append(f"| {label} | {s['days']} | {s['different']} | {fmt(s['gross'])} | {fmt(s['normal'])} | {fmt(s['high'])} |")
        notes += ['', f"完整岭回归相对只用个股的压力成本后差值，20 日分块、{count} 个细分行业联合校正的 95% 区间为{limits}。"
                  '同时检查 5 日和 40 日分块。其他比较用于归因，不能将最佳方法直接认定为有效。', '']
        joint = extra['on_common_days'][theme]
        if joint['dates']:
            h = joint['high']
            notes += [f"补充归因只保留三种岭回归的首选收益都能核实的 {joint['dates']} 天。"
                      f"在同一样本上，加入 ETF 信息贡献 {fmt(h['fund-local'])} 基点，"
                      f"继续加入同行信息贡献 {fmt(h['peer-fund'])} 基点，合计 {fmt(h['peer-local'])} 基点。"
                      '这里使用压力成本。上表各行独立配对，样本量有别，不能直接相加。', '']
        attr = detail['attribution']
        if attr:
            years = '，'.join(f"{y} 年 {fmt(v['high'])} 基点（{v['days']} 天）" for y, v in sorted(attr['years'].items()))
            notes += [f"按年看，压力成本后为{years or '无可用数据'}。", '']
            if n:
                comp = attr['all']['gross_contributions']
                vals = [fmt(comp[k]['sum_bps']/n) for k in ('more_earned', 'less_earned', 'loss_avoided', 'more_lost')]
                notes += [f"每个配对日的毛收益差可拆为多赚 {vals[0]}、少赚 {vals[1]}、少亏 {vals[2]}、多亏 {vals[3]} 基点。"
                          '多赚与少亏为正贡献。', '']
            if attr['leave_top_out']:
                notes += [f"移除毛收益贡献最大的证券并重新排名，压力成本后差值为 {fmt(attr['leave_top_out']['high'])} 基点。", '']
        decomp = detail['decomposition']
        if decomp['n']:
            notes += [f"完整岭回归首选在 {decomp['n']} 个有三方行情的决策日，个股相对 XLK 为 "
                      f"{fmt(decomp['stock_minus_parent'])} 基点，其中相对细分 ETF 为 {fmt(decomp['stock_minus_fund'])} 基点，"
                      f"细分 ETF 相对 XLK 为 {fmt(decomp['fund_minus_parent'])} 基点。此分解描述持有收益来源，与方法差值分开。", '']
    case = audit['example']
    notes += ['## 半导体分组实例', '',
              f"{case['day']} 可核对 {case['resolved']} 只不同的证券，其中 {case['overlap']} 只在当时的 13F 前 200 名。"
              '下表只列交集。股票代码仅在当日证券身份一致时展示，缺失时保留原证券标识。', '',
              '| 证券 | 13F 名次 | 原行业 | 提供证据的 ETF | 分组结果 |', '|---|---:|---|---|---|']
    status = {'other_industry':'保留原行业', 'unclassified':'原行业待核', 'outside_rank':'只作训练候选',
              'missing_bar':'缺行情', 'discontinuous_stock':'行情中断', 'insufficient_peers':'同行不足',
              'fund_context_unavailable':'缺 ETF 状态', 'invalid_history':'行情不可用', 'short_history':'历史不足'}
    for entry in case['examples']:
        name = entry['ticker'] or entry['asset']
        why = status.get(entry['reason'], entry['reason'] or '可参与同行比较')
        notes.append(f"| {name} | {entry['rank']} | {entry['benchmark'] or '待核'} | {', '.join(entry['etfs'])} | {why} |")
    notes += ['', '## 时点与证据', '',
              '使用 [SEC N-PORT 公开申报](https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets) 的'
              f" [固定镜像](https://huggingface.co/datasets/trader298/sec-nport/tree/{inputs.archive.PIN})。"
              '基金持仓最早在申报后纽约次日零点可用。按报告期和修订顺序整份替换，报告期超过 183 天、'
              '同一时点版本冲突、策略切换前持仓均停用。申报持仓不代表当日实时指数名单。', '',
              f"另与 [EDGAR 主索引镜像]({index_url}) 逐份核对注册人、表单、档案号和申报日。"
              f"匹配 {checks.get('matched', 0)} 份，索引缺失 {checks.get('absent', 0)} 份，冲突 {checks.get('conflict', 0)} 份。"
              f"未匹配的记录不进入分组，涉及 {', '.join(sorted({x['ticker'] for x in blocked})) or '无'}。", '',
              '该核对只支持申报日期。T2 与 T3 的日线也未证明历史首次发布时间及全部修订。'
              '五日 ETF 标签额外等到下一交易日决策时才允许使用。当前只支持历史代理研究。', '',
              f"基金申报覆盖 {len(audit['sources'])} 只 ETF，共 {sum(v['reports'] for v in audit['sources'].values())} 份，"
              f"其中更正 {sum(v['amendments'] for v in audit['sources'].values())} 份。", '',
              linkage, '',
              f"- 基金分区版本 `{history['membership']['key']}`",
              f"- 行业拟合 `{result['parent']}`",
              f"- 同行输入 `{result['inputs']}`",
              f"- 同行拟合 `{result['fit']}`",
              f"- 补充复核 `{extra['design']}`",
              f"- 配对评价 `{result['evaluation']}`", '']
    return '\n'.join(notes)


def execute(action, parent, delivery):
    if pipeline.CUTOFF != data.HARD_STOP or action not in ('status', 'train', 'evaluate', 'run'):
        raise ValueError('Only T3 historical development is available')
    layout = pipeline.LAYOUT
    meter = JobMeter()
    binding, objects = inputs.bind(layout, parent, delivery)
    found = binding['membership']
    missing = found['missing'] + ['master/' + y for y in found['master']['missing']]
    if action == 'status':
        status = dict(target='T3', research=policy.NAME, ready=not missing, cutoff_exclusive=data.HARD_STOP,
                      admission='historical_proxy_only', parent=binding['parent'], supply=binding['delivery'],
                      partitions=len(found['partitions']), index_years=len(found['master']['partitions']),
                      missing=missing, anchors=policy.ANCHORS, pilot=policy.PILOTS,
                      paused=['XLE', 'XLU', 'XLB', 'XLRE'], default_model_changed=False)
        if not missing:
            key, _, roots, folder = training.design(layout, binding)
            status.update(fit=key, trained=(roots['training'] / 'summary' / 'fit.json').is_file(),
                          input_manifest_present=(folder / 'manifest.json').is_file())
        return status
    if missing:
        raise ValueError('Missing historical N-PORT partitions ' + ', '.join(missing))
    out = {}
    if action in ('run', 'train'):
        out['training'] = training.run(layout, binding, objects, meter)
    if action in ('run', 'evaluate'):
        receipt, result, audit, manifest = evaluation.evaluate(layout, binding, objects, meter)
        out['diagnostics'], extra = diagnostics(layout, objects, result, manifest)
        content = summarize(result, audit, manifest, extra)
        out['evaluation'] = receipt
        out['analysis'] = publish_summary(layout, policy.NAME, result, content)
    return out


def publish_summary(layout, domain, result, content):
    report = layout.path('analysis', 'development', 't3', domain, result['evaluation'], storage.digest(content))
    fresh = storage.publish(report, lambda p: (p / 'summary.md').write_text(content, encoding='utf-8'))
    path = safe_child(report, 'summary.md')
    if path.read_text(encoding='utf-8') != content:
        raise ValueError('Report content mismatch')
    return dict(path=str(path), new_report=fresh, sha256=storage.file_hash(path),
                bytes=path.stat().st_size if fresh else 0)
