"""Registered V2 vs V1 comparisons on common dates. Never reads trading or formal-test data."""
import csv
from collections import Counter
from time import perf_counter
from . import storage,pipeline,study,t2_tech_vtwo as job,t2_tech_metrics as metrics
from .layout import safe_child
from . import t2_tech_view
from .t2_tech_vtwo import alg,fit,v1
from .t2_tech_scoring import NAMES

FILES=['report.md','summary.json','funds.csv','years.csv','methods.csv','comparison.html']
PLAN=dict(target='T2',variant=job.VARIANT,role='matched_exploratory_development',
          returns=metrics.RETURN,comparisons=metrics.BASELINES,primary=metrics.PRIMARY,
          score='squared error on relative return, equal dates then funds; report RMSE and MAE in bp',
          secondary='raw USD returns, win Brier vs 1/2, historical calibration bins, V1 adapted 32 common only',
          rank=metrics.RANK,themes='rank_anchor on 9, rank_hier on 27; ordered ties averaged, omit undefined IC',
          rank_score='daily rank IC and high-minus-low future return with equal shares within ties',
          support='all compared predictions, common matured labels, at least 3 funds on a rank date',
          periods=metrics.PERIODS,years=True,rank_against=['v1_lag8','v1_34','rs20'],
          uncertainty='descriptive circular 20-session block resamples, 2000 draws, seed 581392',
          exclusions='no strategy, no transactions, no capital threshold or deployment',
          selection='unchanged training plan, no choice or fitting from the evaluation')
DISPLAY={'zero':'零收益','v1_lag8':'V1 滞后 8','v1_base8':'V1 基础 8','v1_34':'V1 增强 34',
          'v1_32':'V1 长窗 32','pool':'全体共享','local':'单基金','hier':'三层共享',
          'weak':'共享 · 弱惩罚','strong':'共享 · 强惩罚','rolling':'共享 · 756 日窗口',
          'decay':'共享 · 504 日半衰期','adaptive':'按历史折选参数','calibrated':'V2 历史校准',
          'elastic':'Elastic Net','lag':'共享 · 滞后 8','base':'共享 · 基础 8','path':'共享 · 加趋势路径',
          'peer':'共享 · 加同行','all34':'共享 · 增强 34','sector':'共享 · 主题信息',
          'light':'LightGBM','cat':'CatBoost','rs20':'20 日相对强弱','rank_pool':'共享学排名',
          'rank_hier':'分层学排名','rank_light':'LightGBM 排名','rank_anchor':'主题独立排序'}
WINDOW={'all':'全历史','t3':'T3 共同日历','recent':'2023 年起','complete':'全部同时可用'}
BASKETS={'funds':'27 只基金','themes':'9 个主题基准'}


def number(q,n=2):
    return '—' if q is None else f'{q:.{n}f}'


def interval(z,n=2):
    return '—' if not z else '['+', '.join(number(v,n) for v in z)+']'


def save_csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def all_rows(result):
    for group in BASKETS:
        for goal in ('excess','total','ranking'):
            for period,report in result[group][goal]['periods'].items():
                for name,values in report['methods'].items():
                    yield dict(scope=group,goal=goal,period=period,method=name,name=DISPLAY[name],
                              first=report['first'],last=report['last'],sessions=report['dates'],
                              rows=report['rows'],**values)


def return_table(out,record):
    items=record['excess']['periods']['all']
    out+=['',f"从 {items['first']} 至 {items['last']}，共 {items['dates']:,} 个决策日、{items['rows']:,} 个基金日。"
              '对照行使用相同的日期、ETF 和五日标签。误差及预测幅度单位为基点，误差越低越好。','',
          '| 方法 | 超额 MAE | 超额 RMSE | 预测均方根 | 自身 MAE |',
          '|---|---:|---:|---:|---:|']
    for name in ['zero','v1_lag8','v1_base8','v1_34','local','pool','hier','adaptive','calibrated',
                 'lag','base','path','peer','all34','sector','weak','strong','rolling','decay','elastic','light','cat']:
        m=items['methods'][name]
        own=record['total']['periods']['all']['methods'].get(name,{})
        out.append(f"| {DISPLAY[name]} | {number(m['mae'])} | {number(m['rmse'])} | "
                   f"{number(m['rms_forecast'])} | {number(own.get('mae'))} |")
    out+=['','下表为前一方法误差减去后一方法误差，正值有利于后一方法。区间以交易日为单位，按 20 日分块重抽样。','',
          '| 对照 → 候选 | 配对行 | MAE 改善 | MSE 改善（基点²） | MSE 改善的 95% 区间 |',
          '|---|---:|---:|---:|---|']
    for pair,z in record['excess']['pairs'].items():
        a,b=pair.split('_vs_')
        out.append(f"| {DISPLAY[a]} → {DISPLAY[b]} | {z['rows']:,} | {number(z['gain_mae_bp'])} | "
                   f"{number(z['gain_mse_bp2'])} | {interval(z['mse_gain_ci'])} |")
    out+=['','| 时段 | 日期 | 配对行 | V1 滞后 8 RMSE | V1 增强 34 RMSE | V2 校准 RMSE | 零超额 RMSE |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for key in WINDOW:
        z=record['excess']['periods'][key]
        vals=' | '.join(number(z['methods'].get(k,{}).get('rmse')) for k in ['v1_lag8','v1_34','calibrated','zero'])
        out.append(f"| {WINDOW[key]} | {z['dates']:,} | {z['rows']:,} | {vals} |")
    wl=record['win']
    out+=['',f"跑赢 XLK 概率的 Brier 误差为 {number(wl['calibrated']['brier'],6)}，"
          f"未校准分层模型为 {number(wl['hier']['brier'],6)}，固定 50% 为 {number(wl['half']['brier'],6)}。数值越小越好。"]


def rank_table(out,record):
    rank=record['ranking']
    z=rank['periods']['all']
    out+=['',f"有至少三只可评分基金的日期为 {rank['all_eligible_dates']:,} 天。共同排序比较涵盖 {rank['paired_days']:,} 天，"
           f"首日为 {z['first']}，末日为 {z['last']}。其余日期包括直接排序模型预热期和无法定义秩相关的日期。",
           '', '| 方法 | 平均秩相关 | 最高组 bp | 最低组 bp | 头尾差 bp |','|---|---:|---:|---:|---:|']
    for m,v in z['methods'].items():
        out.append(f"| {DISPLAY[m]} | {number(v['ic'],5)} | {number(v['high'])} | {number(v['low'])} | "
                   f"{number(v['spread'])} |")
    out+=['','| 对照 → 主排序 | 秩相关变化 | 95% 区间 | 头尾差变化 bp | 95% 区间 bp |',
          '|---|---:|---|---:|---|']
    for info in rank['pairs'].values():
        out.append(f"| {DISPLAY[info['a']]} → {DISPLAY[info['b']]} | {number(info['ic']['gain'],5)} | "
                  f"{interval(info['ic']['ci'],5)} | {number(info['spread']['gain'])} | {interval(info['spread']['ci'])} |")
    out+=['','| 时段 | 排序日 | V1 滞后 8 秩相关 | V1 增强 34 秩相关 | V2 主排序秩相关 | V2 头尾差 bp |',
          '|---|---:|---:|---:|---:|---:|']
    for key,label in WINDOW.items():
        part=rank['periods'][key]
        base=part['methods']
        out.append(f"| {label} | {part['dates']} | {number(base['v1_lag8']['ic'],5)} | "
                   f"{number(base['v1_34']['ic'],5)} | {number(base[rank['target']]['ic'],5)} | "
                   f"{number(base[rank['target']]['spread'])} |")


def report(data):
    item=data['funds']
    r=item['excess']['periods']['all']['methods']
    choices=data['choices']['excess_xlk']
    individuals=data['funds_individual']
    out=['# T2 V2 科技 ETF 分层训练与行业强弱排序','',
         f"共 {len(individuals)} 只 ETF、9 个主题、{data['fold_count']} 个向前验证折，另有期末拟合。"
         '以下全是已暴露的历史开发结果，五日收益来自次一交易日开盘至第五个交易日收盘。','',
         '## 主比较','',
         f"- 按决策日等权，27 只基金的相对 XLK 均方根误差由 V1 滞后 8 项的 {number(r['v1_lag8']['rmse'])} "
         f"和增强 34 项的 {number(r['v1_34']['rmse'])} 变为 V2 校准模型的 {number(r['calibrated']['rmse'])} 基点。"
         f"零超额基线为 {number(r['zero']['rmse'])} 基点。",
         f"- 相同输入和惩罚系数下，单基金、全体共享、三层共享的相对收益均方根误差分别为 "
         f"{number(r['local']['rmse'])}、{number(r['pool']['rmse'])}、{number(r['hier']['rmse'])} 基点。",
         f"- 分别按基金计算，V2 校准版平均绝对误差低于 V1 滞后 8 项的有 "
         f"{sum(z['gain_vs_v1_lag8']>0 for z in individuals)} 只，低于增强 34 项的有 "
         f"{sum(z['gain_vs_v1_34']>0 for z in individuals)} 只，低于零超额的有 "
         f"{sum(z['gain_vs_zero']>0 for z in individuals)} 只。"]
    for name,scope in BASKETS.items():
        rank=data[name]['ranking']
        a=rank['periods']['all']['methods']
        b=a[rank['target']]
        out.append(f"- {scope}的直接分层排序平均秩相关为 {number(b['ic'],5)}，"
                   f"V1 滞后 8 项为 {number(a['v1_lag8']['ic'],5)}。"
                   f"实际五日相对收益的最高组减最低组为 {number(b['spread'])} 基点。")
    out+=['','## 如何理解这些结果','',
          f"分层模型同时估计全体、主题、基金三层的截距和斜率。偏离共享规律的部分受到额外惩罚。"
          '每次只在训练折内拟合标准化参数，三个对照采用相同特征和权重。每个训练日、日内每个主题等权，主题内基金再等权。'
          '评分沿用 V1 的逐日口径，先对当天基金等权，再对日期等权。',
          '', 'V2 收益主模型每折从五个预设分层版本中选择。只比较在该折前已经成熟的历史折外预测，'
          '再根据历史预测和实际收益估计 0 至 1 之间的缩放系数。初始不足 120 个评分日时采用固定分层模型和单位系数。'
          f"超额收益缩放系数的折间中位数为 {number(choices['median_slope'],4)}，其中 {choices['fully_shrunk']} 折的预测被缩至零。"
          '误差下降可能来自更保守的估计，须独立看排序是否改善。',
          '', '排序主模型直接学习每日的相对名次，每天至少三只可评分。27 只基金共同排序另与只含 9 个主题基准的排序区分。'
          '同分使用平均名次，首尾同分的基金等权。头尾差没有扣除交易成本，五日收益相互重叠，不能视为每日可实现收益。',
          '', '### 数据和缺失处理','',
          f"采用 V1 相同的发布时间、已成熟标签及 20 日时间折。每只 ETF 需达到 252 个可用训练日。"
          f"共同的 T3 日历为 {data['clock'][0]} 至 {data['clock'][1]}。主题内其他基金不足时采用中性值并保留可用性标志。"
          '此前一交易日的成交额变化只代表交易活跃度，不代表基金净申购或赎回。',
          '', f"T1 的 SPY 和 QQQ 状态按发布时间对齐。在折外预测行中，{data['age']['0']:,} 行使用当日已发布状态，"
          f"{data['age']['1']:,} 行使用上一交易日状态，{data['age']['-1']:,} 行没有合格状态并保留缺失标志。",
          '', 'V1 长窗 32 项只在共同日期比较。直接排序、单基金及全体共享等方法均为事先给定的比较，'
          '选择最佳历史分项会引入额外选择偏差。95% 区间为逐项描述，未对多个候选做联合显著性校正。']
    for k,label in BASKETS.items():
        out+=['','## '+label+'的收益预测']
        return_table(out,data[k])
        out+=['','## '+label+'的强弱排序']
        rank_table(out,data[k])
    out+=['','## 每只 ETF 与原模型的比较','',
          '相对 XLK 平均绝对误差，单位为基点。末列为三层共享与单基金的原始误差之差，负数表示分层更低。','',
          '| 主题 | ETF | 首个评分日 | 样本 | 滞后 8 | 增强 34 | 分层 | V2 校准 | 分层减单基金 |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in sorted(individuals,key=lambda v:(v['theme'],v['symbol'])):
        out.append(f"| {NAMES[r['theme']]} | {r['symbol']} | {r['first']} | {r['n']:,} | "
                   f"{number(r['v1_lag8_mae'])} | {number(r['v1_34_mae'])} | {number(r['hier_mae'])} | "
                   f"{number(r['calibrated_mae'])} | {number(r['hier_mae']-r['local_mae'])} |")
    out+=['','## 复核路径和阶段','',
          '- [交互对照](comparison.html) · [逐基金对照](funds.csv) · [分年结果](years.csv) · [完整方法和时段](methods.csv) · [校准、分段与配对统计](summary.json)',
          '- 线性方法同时给出自身收益、相对 XLK 和跑赢概率。浅层回归树以相对收益为目标，直接排名模型输出排序分数。'
          '原 DCC 联动使用 V1 已验收版本，没有重复拟合。T3、T7 及正式测试均未改动。',
          '- 只评价预测，没有成交回放，未测最低可执行资金。当前无建议使用金额。',
          '- V1 参照为 '+data['base']+'。','- V2 训练为 '+data['fit']+'。','- 逐日折外预测目录为 '+data['root']+'。']
    return '\n'.join(out)+'\n'


def evaluate(project,meter,spec,reference,key):
    start=perf_counter()
    identity=job.check(project,spec,key)
    design=dict(protocol=PLAN,fit_identity=identity,protocol_id=storage.digest(spec['protocol']),
        implementation=pipeline._implementation('t2_tech_compare','t2_tech_metrics','t2_tech_scoring','t2_rank1','t2_tech_view'))
    with study.track(project.scope('training','development'),'evaluation',design,planned_fit=key) as trial:
        dest=job.root(project,'analysis',trial.key)
        def build(path):
            P=metrics.read(project,spec,reference,key)
            v1.resource_check(meter)
            data=metrics.calculate(P)
            data.update(base=spec['inputs']['reference'],fit=key,evaluation=trial.key,plan=PLAN)
            rows=list(all_rows(data))
            save_csv(path/'funds.csv',data['funds_individual'])
            save_csv(path/'years.csv',[z for z in rows if z['period'].isdigit()])
            save_csv(path/'methods.csv',[z for z in rows if z['period'] in WINDOW])
            storage.write(path/'summary.json',data)
            (path/'report.md').write_text(report(data),encoding='utf-8')
            view=t2_tech_view.render(data,DISPLAY,WINDOW,BASKETS)
            (path/'comparison.html').write_text(view,encoding='utf-8')
            result={scope:dict(score_dates=data[scope]['excess']['periods']['all']['dates'],
                     rows=data[scope]['excess']['periods']['all']['rows'],
                     ranking_dates=data[scope]['ranking']['paired_days']) for scope in BASKETS}
            return result
        rec,size=fit.publish(dest,design,FILES,build)
        if size>job.v1.MAX_WRITE:
            raise RuntimeError('Report size limit')
        delta=Counter(analysis=size,training=0,results=0,fits=0)
        result=dict(run=key,target='T2',variant=job.VARIANT,report=str(dest/'report.md'),
                    report_sha256=storage.digest(rec),**rec['result'])
        return v1.attempt(project,trial,meter,result,delta,dict(evaluation=perf_counter()-start))
