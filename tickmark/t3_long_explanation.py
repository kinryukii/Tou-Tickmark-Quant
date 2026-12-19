"""Reader view of historical comparisons, including unavailable cohorts and adverse outcomes."""
from . import t3_sector_plan as plan,t3_long_tables as tables

ORDER=('XLK','XLC','XLY','XLI','XLV','XLF')
METHOD={'en':'弹性网','ridge':'岭回归','tree':'浅层提升树','huber':'Huber 损失提升树',
        'parts':'涨跌分开建模','hist':'直方图提升树','hinge':'分段线性岭回归'}


def f(n):
    if n is None:
        return '—'
    if isinstance(n,str):
        return n
    if isinstance(n,int):
        return f'{n:,}'
    return f'{n:.2f}'


def line(*values):
    return '| '+' | '.join(f(x) for x in values)+' |'


def grid(columns,rows):
    header=columns.split()
    if any(len(row)!=len(header) for row in rows):
        raise ValueError('Table width mismatch '+columns)
    return '\n'.join([line(*header),line('---',*(['---:']*(len(header)-1))),*[line(*r) for r in rows]])


def label(g):
    return tables.NAMES[g]+' '+g if g in tables.NAMES else g.removeprefix('fund_')


def floor(stats):
    values=tables.lower(stats)
    return None if None in values else min(values)


def positive(vs):
    v=[a for a in vs if a is not None]
    return '—' if not v else f'{sum(x>0 for x in v)} / {len(v)}'


def count_summary(rows,field,metric):
    return positive([r[field].get(metric) for r in rows])


def spans(t):
    return list(tables.components(t))+[t.get('gross'),t.get('high')]


def sector(groups,*,continuous=False):
    contrasts={n:groups[n]['contrasts'] for n in ORDER}
    def rows(k):
        return [v[k] for v in contrasts.values()]
    history=rows('AB34-nativeAB34')
    cc=plan.ROUND_TRIP_BPS
    body=[
       '## 行业行情补齐前后的选股比较' if continuous else '## 训练历史和选股',
       ('补回行业行情后，' if continuous else '延长历史后，')+'34 列等权模型在 '+count_summary(history,'error','gain')+
       ' 个可比较行业降低了预测误差。首选股在高成本下改善的行业为 '+count_summary(history,'top','high')+
       '，三个区块长度下净差下限都为正的行业为 '+positive([floor(v['top']) for v in history])+'。'
       '因此，扩大历史对预报数值和挑出第一名的影响需要分开看。',
       '新旧模型都由弹性网与浅层梯度提升树等权组合。'+
       ('两版以同一组时间折、股票和更新后的相对标签比较。首日为新版首次有预测和目标的日期。'
        '误差行数和选股日分别取补前与补后均可比较的部分。' if continuous else
        '固定同一折、股票和标签，原区间从 2019 年 11 月开始。'
        '下表的首日指长区间首次同时有预测和目标的日期，误差行及选股日取长短区间的交集。')+
       '所有收益和绝对误差均用基点表示。误差改善等于基准误差减候选误差，净差等于候选收益减基准收益。'
       '每五个交易日比较同一轮换位置，换股的常规和高成本假设分别为 '
       +f"{cc['normal']:.0f} 和 {cc['high']:.0f} 个基点。空缺记作 —。",
       grid('行业 长窗首日 误差行 误差改善 误差下限 配对日 选股不同 常规净差 高成本净差 净差下限',
          [[label(n),groups[n]['points']['AB34']['first'],v['error']['rows'],v['error']['gain'],floor(v['error']),
            v['top']['days'],v['top']['different'],v['top']['normal'],v['top']['high'],floor(v['top'])]
            for n,v in zip(ORDER,history,strict=True)]),
       '给定同一项比较和一个指标，在六行业、九主题或 27 基金组内分别作 Bonferroni 校正。'
       '按交易日成组重抽 2,000 次。表中下限取 5、20、40 日区块单侧 95% 下限的最小值。'
       '完整三列见配对表。校正未覆盖历次全部搜索，不能作为独立检验。',
       '### 换股后的收益变化',
       '在上表相同配对日上分解首选股的毛差。前四项分开记录正负收益的变化，按全部配对日摊分，相加得到毛差。'
       '去贡献股表示先剔除累计贡献最高的证券、再选股。正相位为每五日一次的五种起点中净差为正的数量。',
       grid('行业 多赚 少赚 避免损失 多亏 毛差 高成本净差 去贡献股净差 正相位',
          [[label(n),*spans(v['top']),tables.stable(v['top'])[2],tables.stable(v['top'])[6]]
           for n,v in zip(ORDER,history,strict=True)]),
       '逐年剔除、按年、同行基准事后涨跌和五个起点见 [分期归因](compare-sector_periods.csv)。'
       '事后涨跌只解释已发生的相对表现，未作为预测输入。',
       '### 同行业的输入与算法',
       '等权 34 对 8 保留各自最长可用的训练历史，只在共同评分样本上评价。'
       '直方图提升树的 8、32、34 还要求三个版本使用同一训练样本。'
       '两个实验回答的问题不同，前者保留实际覆盖差异，后者更适合衡量更换特征的影响。',
       grid('行业 等权34对8净差 共同训练34对8净差 共同训练34对32配对日 34对32误差改善 34对32净差 12对全34净差 加行业特征净差',
         [[label(n),c['AB34-AB8']['top']['high'],c['H34-H8']['top']['high'],c['H34-H32']['top']['days'],
           c['H34-H32']['error']['gain'],c['H34-H32']['top']['high'],c['Top12-All34']['top']['high'],
           c['Plus-Top12']['top']['high']] for n,c in contrasts.items()]),
       '34 列包含 21 列输入值和 13 列可用性标记。逐折只用已成熟的训练记录，按日内去均值后的相关系数绝对值选出 12 列，'
       '再与预定的行业列合并去重。下表按入选折数列前三项，括号内是折数，不代表因果贡献。'
       '各折合计以及期末版本的全部列名见 [特征表](compare-sector_features.csv)。',
       grid('行业 行业模型 高频入选列',[[label(n),METHOD[plan.CHALLENGE[n]],
             '、'.join(f'{k}（{v}）' for k,v in sorted(groups[n]['selection']['outer_counts'].items(),
                    key=lambda a:(-a[1],a[0]))[:3]) or '—'] for n in ORDER]),
       '### 用共同决策拆分因子和模型',
       '在每个行业的固定本地基准上，单独改变输入、单独改变估计方法，最后一起改变。'
       '交互项等于一起改变的净差减去两个单独净差。最后一列另与 8 项等权模型配对，覆盖可不同。',
       grid('行业 本地基准 共同配对日 只改输入 只改算法 交互 两者都改 对8项等权',
         [[label(n),METHOD[plan.REFERENCE[n]],g['common']['paired'],g['common']['delta']['F-L']['high'],
           g['common']['delta']['M-L']['high'],g['interaction']['high'],g['common']['delta']['J-L']['high'],
           contrasts[n]['J-AB8']['top']['high']] for n in ORDER for g in [groups[n]['factorial']]])]
    x=groups[plan.SHORT]
    t=x['contrasts']['J-nativeJ']
    rs=x['contrasts']['J-rs20']['top']
    body+=['### 日常消费单独恢复',
       'XLP 使用 20 日相对强弱、5 日相对收益、20 日下行指标和 20 日高点指标拟合岭回归。'
       f"首个有标签的滚动预测为 {f(x['points']['J']['first'])}。与"+('补齐前' if continuous else '原区间')+"短窗比较，"+
       f"{f(t['top']['days'])} 个配对日的高成本净差为 {f(t['top']['high'])}，误差改善 {f(t['error']['gain'])}。"
       f"与直接按 20 日相对强弱选股比较，{f(rs['days'])} 天的高成本净差为 {f(rs['high'])}。"
       '本组不进入六行业 34 列比较。']
    return '\n\n'.join(body)


def themes(groups):
    cohorts=sorted(n for n in groups if not n.startswith('fund_'))
    funds=sorted(set(groups)-set(cohorts))
    def row(n):
        g=groups[n]
        c=g['contrasts']
        a=c['peer-local']['top']
        return [label(n),g['coverage']['target'],g['points']['peer']['rows'],g['points']['AB34']['rows'],
                a['days'],a['high'],floor(a),c['peer-parentAB34']['top']['high'],
                c['H34-H32']['top']['high']]
    columns='分组 主题基准 14项有标签 34列有标签 14对5配对日 14对5净差 净差下限 14对科技净差 34对32净差'
    body=['## 科技行业内部',
          '按历史公开持仓构建九个主题，再按 27 只 ETF 成分单独拟合。'
          '5 项为个股信息，10 项增加主题基金，14 项再加入剔除本股后的同行状态。'
          '单基金组沿用所在主题的基准。同一股票可进入多个组，各组样本量不能相加。'
          '14 对科技只比较同一组股票中两种排序的首选股。34 对 32 使用共同样本的直方图提升树。',
          grid(columns,[row(n) for n in cohorts])]
    semi=groups['semiconductors']
    dec=semi['contrasts']['peer-local']['top'].get('decomposition',{})
    body+=['### 半导体',
       f"在 {f(dec.get('rows'))} 个同时具备两个基准结果的配对日，14 项模型首选股相对主题为 "
       f"{f(dec.get('stock_minus_fund'))}，主题相对 XLK 为 {f(dec.get('fund_minus_parent'))}，"
       f"合计个股相对 XLK 为 {f(dec.get('stock_minus_parent'))} 个基点。这里是同一首选股的毛超额收益分解。",
       '身份补证仅支持独立观察的股票不进主训练或上述比较，见 [补证覆盖](compare-themes_supplemental.csv)。'
       '完整基金组合和盘中覆盖以该组当时有记录的日期为准。',
       '### 单只基金成分组',grid(columns,[row(n) for n in funds]),
       '无共同日、同行不足或标签缺失的格子留空。'
       '表内全部净差采用高成本假设，详细覆盖见 [候选池](compare-themes_coverage.csv)和[状态计数](compare-themes_reasons.csv)。']
    return '\n\n'.join(body)


def steps(scope,groups):
    if scope!='themes':
        raise ValueError('Expected fund and theme groups')
    def row(n):
        g=groups[n]
        v=g['delta']
        drop=g['removed'] or g
        return [label(n),g['paired'],v['fund-local']['high'],v['peer-fund']['high'],v['peer-local']['high'],
                floor(v['peer-local']),g['exposures'],drop['paired'],drop['delta']['peer-local']['high']]
    names=sorted(n for n in groups if not n.startswith('fund_'))
    return '\n\n'.join(['### 基金信息和同行信息分别带来多少变化',
       '由于两两对照可用日期不同，追加一次同日归因。保持岭回归、训练样本和每版原始排序不变，'
       '在 5、10、14 项的首选股均有结果时比较。5 到 10 项增加相对基金的强弱、基金相对科技板块的表现、'
       '两者交互及持仓基金数量。10 到 14 项再加入剔除自身后的同组涨幅、上涨比例和离散度。'
       '未舍入前，两步的高成本净差逐日相加等于 14 对 5。各步的下限在同一类组内校正。',
       grid('主题 共同结果日 10对5 14对10 14对5 14对5下限 NVDA可选日 剔除后结果日 剔除后14对5',[row(n) for n in names]),
       '逐组、分年和五种轮换起点的结果见 [同日增量及剔除复核](steps-themes_common.csv)。'])


def minutes(scope,groups):
    def row(n):
        s=groups[n]['paired']
        a=s['Cum34-AB34/mae']
        t=s['Cum34-AB34/top']
        u=s['Cum8-Last8/mae']
        y=s['Cum8-Last8/top']
        return [label(n),a['days'],a['mean'],s['Cum34-AB34/dense_mae']['mean'],t['days'],t['mean'],
                floor(t),u['mean'],y['mean']]
    names=ORDER if scope=='sector' else sorted(n for n in groups if not n.startswith('fund_'))
    body=['### '+tables.TITLES[scope],
      grid('分组 误差日 34修正误差改善 完整分钟改善 选股日 34修正净差 下限 累计对末分钟误差改善 累计对末分钟净差',
            [row(n) for n in names])]
    if scope=='sector':
        x=groups['XLP']['paired']['Short-native/mae']
        body.append('日常消费只恢复短窗复核，不加 34 列残差。'
             f"在 {f(x['days'])} 个共同日相对原版的误差改善为 {f(x['mean'])}。")
    else:
        body.append('单基金与主题的全部时点结果见 [各组汇总](intraday-themes_review.csv) 和 [各组逐时点](intraday-themes_clock.csv)。')
    return '\n\n'.join(body)


def matched(scope,groups):
    names=ORDER if scope=='sector' else sorted(n for n in groups if not n.startswith('fund_'))
    def row(n):
        g=groups[n]
        methods=['AB34','industry','pairwise','lambdamart','mlp','extra','Pool2Learned_relative']
        return [label(n),g['days'],g['paired'],g['delta']['AB8-rs20']['high'],
                *[g['delta'][k+'-AB8']['high'] for k in methods]]
    checks=[]
    for n in names:
        for method in ('AB34','industry','pairwise','lambdamart','mlp','extra','Pool2Learned_relative'):
            bounds=[floor(groups[n]['delta'][method+'-'+ref]) for ref in ('AB8','rs20')]
            if None not in bounds:
                checks.append(min(bounds))
    part='行业专属' if scope=='sector' else '14项同行'
    discussion=''
    if scope=='sector':
        x=groups['XLK']
        a=x['delta']
        discussion=('科技在 '+f(x['paired'])+' 个结果日中，极端随机树相对 8 项等权的净差为 '
            +f(a['extra-AB8']['high'])+'，相对 20 日强弱为 '+f(a['extra-rs20']['high'])+'。'
            '成对排序对应为 '+f(a['pairwise-AB8']['high'])+' 和 '+f(a['pairwise-rs20']['high'])+'。'
            '六个行业中，34 列等权超过 8 项等权的数量为 '
            +positive([g['delta']['AB34-AB8']['high'] for g in groups.values()])+'。')
    return '\n\n'.join(['### '+tables.TITLES[scope],
        grid('分组 共同日 结果日 8项对强弱 34项 '+part+' 成对逻辑 LambdaMART MLP 极端随机树 学习融合',
             [row(n) for n in names]),
        discussion+'表内下限可同时估算的组别与方法组合中，三种区块长度下相对两个基准的下限均为正的数量为 '
        +positive(checks)+'。详细配对结果和区间见 [共同排名](same-'+scope+'_matched.csv)，'
        '年份与五种轮换起点见 [共同分期](same-'+scope+'_periods.csv)。'])


def numerics(scope,groups):
    if scope!='sector':
        raise ValueError('Unexpected scaling audit')
    items=[v for g in groups.values() for v in g.values()]
    def row(label,key):
        values=[g[key] for g in groups.values()]
        return [label,*[sum(v[n] for v in values) for n in
             ('scalers','at_limit','convergence_warning_folds','negative_folds','compared_rows','compared_values')]]
    worst=max(v['max_abs_gap'] for v in items)
    negative=min(v['minimum_variance'] for v in items)
    return '\n\n'.join(['### 标准化与迭代告警复核',
        f'最大绝对差为 {worst:.3g}。'
        +(f'保存的方差最小值为 {negative:.3g}，负值对应列的实际缩放因子均为 1。' if negative<0 else
          '这两类模型的缩放器中未发现负方差。')
        +'能重现预测只能说明权重和计算结果一致。达到迭代上限的试验仍保留原来的收敛风险。',
        grid('方法 含估计器折 达到上限 收敛告警折 含负方差折 重现行数 重现数值',
          [row('小型神经网络','mlp'),row('逻辑回归','logistic')]),
        '计数含期末模型，重现行仅来自有预测的滚动折。每折的告警是整个分支的记录，可能来自同一折内的不同估计器。'
        '核验只覆盖上述两个评分器，见 [逐行业核查](numerics-sector_checks.csv)。'])


def iterations(scope,groups,baseline=None):
    if scope!='sector':
        raise ValueError('Unexpected scope for sensitivity')
    totals={k:{m:sum(g['log'][k][m] for g in groups.values()) for m in ('triggered','at_limit')}
            for k in ('mlp','logistic')}
    a,b=totals['mlp'],totals['logistic']
    def row(n):
        r=groups[n]
        t=r['top']
        e=r['error']
        reference=None
        if baseline is not None:
            q=baseline[n]
            if any(q[k]!=e[k] for k in ('first','last','common','days','rows')) or q['candidate_mae']!=e['reference_mae']:
                raise ValueError('Different MLP cohorts for the equal-weight comparison')
            reference=q['reference_mae']
        return [label(n),e['reference_mae'],e['candidate_mae'],reference,t['days'],t['different'],t['gross'],t['high'],floor(t),
                  f"{r['direction']['brier_gain']:.6g}" if r['direction'].get('brier_gain') is not None else None]
    return '\n\n'.join(['### 延长迭代后选股是否改变',
        '看到迭代告警后追加了一次检查，仅对达到原上限的时间折从头拟合。使用原样本、权重、缩放器及算法参数，'
        '其余折保留原预测。此处只与各自原模型比较，不参与此前的排名或模型选择。',
        f"神经网络上限由 40 次提高至 400 次，重训 {a['triggered']:,} 次，仍有 {a['at_limit']:,} 次达到上限。"
        f"逻辑回归上限由 200 次提高至 2,000 次，重训 {b['triggered']:,} 次，仍有 {b['at_limit']:,} 次达到上限。"
        '次数含期末。原误差和新误差为神经网络两次拟合的 MAE，等权误差为同批样本上 34 列等权模型的 MAE。'
        '改选、毛差及净差比较新旧神经网络。末列为逻辑回归三分类 Brier 分数改善原值，正值代表改善。',
        grid('组别 原误差 新误差 等权误差 配对日 改选日 毛差 高成本净差 净差下限 Brier改善',[row(n) for n in ORDER]),
        '净差下限对六行业同时校正，取三种区块长度的最低值。见 [拟合次数](iterations-sector_limits.csv) 和'
        ' [误差与排名](iterations-sector_effects.csv)。'])


def warnings(groups):
    alerts={}
    failed=0
    for g in groups.values():
        for r in g['audit'].values():
            for name,n in r['warnings'].items():
                kind=('平方根数值告警' if 'invalid value encountered in sqrt' in name else
                      '神经网络达到迭代上限' if 'Stochastic Optimizer' in name else
                      '优化器达到迭代上限' if 'lbfgs failed to converge' in name else '其他告警')
                alerts[kind]=alerts.get(kind,0)+n
            failed+=sum(v.get('failed_estimator',0) for v in r['missing'].values())
    return ('按训练折回执汇总，同类告警在折内会合并。'+
        ('，'.join(name+' '+f(count)+' 次' for name,count in sorted(alerts.items())) if alerts else '没有记录到告警')+
        '。输出中标为估计失败的缺失项共 '+f(failed)+' 个。有有限预测值也不等于求解已收敛。')


def methods(scope,groups):
    names=ORDER if scope!='themes' else sorted(n for n in groups if not n.startswith('fund_'))
    def row(n):
        g=groups[n]
        models=g['models']
        b=g['control']
        def delta(k):
            return models['selection'].get(k+'-'+b,{}).get('high')
        p=models['probabilities'].get('logistic',{})
        return [label(n),models['points'][b]['rows'],delta('pairwise'),delta('lambdamart'),delta('mlp'),
                delta('extra'),delta('Pool2Learned_relative'),p.get('rows'),pct(p.get('brier_gain')),
                pct(p.get('confidence',{}).get('ece'))]
    body=['### '+tables.TITLES[scope],
          grid('分组 基准行 成对逻辑 LambdaMART MLP 极端随机树 学习融合 方向行 Brier改善×100 校准误差×100',
               [row(n) for n in names])]
    body.append(warnings(groups))
    if scope=='sector':
        tech=groups['XLK']['models']['selection']
        variants=['Tech_soxx_pairwise-Tech_base_pairwise','Tech_compact_pairwise-Tech_soxx_pairwise',
             'Tech_rolling_pairwise-Tech_relative_only_pairwise','Tech_shrinkage_pairwise-Tech_rolling_pairwise',
             'Tech_dcc_pairwise-Tech_shrinkage_pairwise']
        labels=['加入 SOXX','缩减到指定输入','加入滚动相关','收缩相关对滚动','DCC 对收缩']
        body.extend(['科技的相关性分支只取上一完整交易日可用的 10 只 ETF 日线，按原预测算法重建相关性输入。'
                     '每格分别配对，单列的差额不能连加。',
            grid('变化 配对日 不同日 毛差 高成本净差',
               [[title,*[tech.get(k,{}).get(z) for z in ('days','different','gross','high')]]
                for title,k in zip(labels,variants,strict=True)])])
    if scope=='themes':
        body+=['上表为 14 项分支，完整 34 列的增量单独按相同证券与日期配对。'
               '各方法对照见 [34 对 14](models-themes_expanded.csv)。']
    return '\n\n'.join(body)


def pct(x):
    return x*100 if x is not None else None


def recovery(scope,groups):
    items=[v for g in groups.values() for v in g['verification'].values()]
    gaps=[v['terminal_gap'] for v in items if v['terminal_gap'] is not None]
    def tally(k,label):
        logs=[r['log'][k] for r in groups.values()]
        return [label,*[sum(x[s] for x in logs) for s in ('original','triggered','at_limit','updated_rows')]]
    def effect(n):
        v=groups[n]
        t=v['top']
        return [label(n),t['days'],t['different'],t['high'],floor(t),v['direction'].get('brier_gain')]
    return '\n\n'.join([
        '### 细分组 34 列的数值复核',
        '原完整分支只留存期末权重。依照原有样本、随机种子和参数，单独重现两类有迭代告警的模型。'
        f"核对 {sum(v['compared_values'] for v in items):,} 个折外数值及缺失位置，"
        f"最大绝对差 {max(v['replication_gap'] for v in items):.3g}。"
        f"{len(gaps)} 个期末估计器的参数最大绝对差 {max(gaps):.3g}。"
        '负方差列均要求实际缩放系数为 1。重现与后续增加的拟合都计入日频次数，未替换原预测。',
        '仅原先达到上限的折按原样本和缩放参数重训。神经网络上限改为 400 次，逻辑回归改为 2,000 次。'
        '本次只检查 34 列的两个估计器，14 项模型的告警保留。计数含期末，更新预测行仅限滚动折。',
        grid('方法 重现拟合 触顶后重训 再次触顶 更新预测行',[tally('mlp','神经网络'),tally('logistic','逻辑回归')]),
        '下表将增加迭代后的神经网络与其原版本配对。高成本净差单位为基点。'
        '末列为逻辑回归的三分类 Brier 分数改善。下限在九主题和 27 基金组内分别校正，只作敏感性分析。',
        grid('主题 配对日 改选日 高成本净差 下限 Brier改善',
             [effect(n) for n in sorted(groups) if not n.startswith('fund_')]),
        '逐组可查 [原版与重现](recovery-themes_equality.csv)、[数值核查](recovery-themes_checks.csv)、'
        '[迭代上限](recovery-themes_limits.csv) 与 [排名和误差](recovery-themes_effects.csv)。'])


def render(part,groups):
    kind,scope=part.split('-')
    if kind=='compare':
        return (sector if scope=='sector' else themes)(groups)
    return {'recovery':recovery,'steps':steps,'intraday':minutes,'models':methods,'same':matched,'numerics':numerics,'iterations':iterations}[kind](scope,groups)


def support(samples):
    primary=set(plan.PRIMARY)
    groups=sorted({n for n,v in samples if v=='peer'})
    def count(tag):
        return sum(samples[n,tag]['rows'] for n in primary)
    def qualified(tag):
        return sum(samples[n,tag]['qualified'] for n in groups)
    def show(n):
        first=samples[n,'long-main']
        other=samples[n,'short-main']
        both=samples.get((n,'long-long'),{})
        return [label(n),first['first'],first['last'],first['assets'],other['rows'],first['rows'],first['rows']-other['rows'],first['dates'],
                first['multi'],both.get('rows'),(first['latest'] or '')[:10]]
    return '\n\n'.join([
        '## 真正进入期末拟合的历史',
        f"六行业可供 34 列模型使用的成熟样本从 {f(count('short-main'))} 行增至 {f(count('long-main'))} 行。"
        '下表只数最后一次拟合的股票与决策日，未叠加重复使用这些记录的滚动训练折。'
        '主训练池使用 8 与 34 列共同口径，日常消费单独使用四项。三版共同还要求旧版 32 项量价可算。',
        grid('行业 首样本日 末样本日 证券数 原区间行 长区间行 增加行 长区间日 多股票日 三版共同行 标签最晚成熟日',
             [show(n) for n in (*ORDER,'XLP')]),
        f"细分层面，36 个组中 14 项、34 列、8／32／34 共同比较分别有 {qualified('peer')}、"
        f"{qualified('enhanced')}、{qualified('long')} 组达到期末最低要求。"
        '半导体在三个口径下各有 '+'、'.join(f(samples['semiconductors',v]['rows'])
            for v in ('peer','enhanced','long'))+' 行。期末有足够记录不保证每个历史折均可训练。'
        '首末样本日是满足输入要求且收益已在截止前成熟的决策日。跨年或跨基金组的证券数不能直接相加。',
        '见 [期末样本](terminal.csv)、[逐年核对](years.csv) 和 [输入列清单](input_columns.csv)。期末表中 long 和 short 前缀表示长短训练区间，'
        'main 为主样本，long 后缀为三版共同比较。细分组中的 peer、enhanced、long 依次表示上述三个口径。'])


def triplets(scope,groups):
    primary=scope=='sector'
    names=ORDER if primary else sorted(n for n in groups if not n.startswith('fund_'))
    def row(name):
        s=groups[name]
        r=s['results']
        return [label(name),s['slots'],s['days'],s['missing'],r['H32-H8']['high'],r['H34-H8']['high'],
                     r['H34-H32']['high'],r['H34-H32']['different']]
    return '\n\n'.join(['### '+tables.TITLES[scope],
        grid('分组 决策日 共同结果日 缺结果日 32对8 34对8 34对32 34与32改选日',[row(n) for n in names]),
        '逐组误差与高成本净差区间见 [三版同日比较](compare-'+scope+'_three.csv)。'])


def finding(part,groups):
    if part=='compare-sector':
        hist=[groups[n]['contrasts']['AB34-nativeAB34'] for n in ORDER]
        common=[groups[n]['contrasts']['H34-H32'] for n in ORDER]
        return ('长历史的 34 列等权模型在 '+count_summary(hist,'error','gain')+' 个行业改善误差，在 '
             +count_summary(hist,'top','high')+' 个行业提高高成本净差。'
             '把训练样本和直方图提升树固定后，34 列相对 32 项的高成本净差为正的行业为 '
             +count_summary(common,'top','high')+'。')
    if part=='same-sector':
        t=[groups[n]['delta']['AB34-AB8'] for n in ORDER]
        comp=[floor(m) for n in ORDER for m in groups[n]['delta'].values()]
        return ('九种排序方法固定同一候选池后，34 列等权超过 8 项等权的行业为 '
                +positive([v['high'] for v in t])+'。按行业分别校正后，全部预设比较中高成本净差下限为正的数量为 '
                +positive(comp)+'。')
    if part=='compare-themes':
        c=groups['semiconductors']['contrasts']
        p=c['peer-local']['top']
        full=c['H34-H32']['top']
        return (f"半导体在 {f(p['days'])} 个配对日，加入基金和同行信息的 14 项模型较个股 5 项模型的高成本净差为 "
             f"{f(p['high'])} 个基点。34 对 32 的共同样本比较有 {f(full['days'])} 个配对日，"
             f"高成本净差为 {f(full['high'])} 个基点。")
    if part=='intraday-sector':
        z=[groups[n]['paired']['Cum34-AB34/top'] for n in ORDER]
        return ('用复核前已完成的分钟线修正 34 列基线，高成本选股净差为正的行业为 '
                +positive([v['mean'] for v in z])+'，校正后下限为正的行业为 '+positive([floor(v) for v in z])+'。')
    raise ValueError('Unknown introductory summary')


def december(delivery):
    complete=[]
    short=[]
    missing=[]
    for n,m in sorted(delivery.items()):
        if not m:
            missing.append(n)
        elif m['first']=='2025-12-01' and m['last']=='2025-12-24':
            complete.append(n)
        else:
            short.append(n+'（'+m['first']+' 至 '+m['last']+'）')
    out=[f'九只主题基准中，{len(complete)} 只补充分钟档首末记录覆盖 2025 年 12 月 1 日至 24 日。']
    if short:
        out.append('部分覆盖的基准有 '+'、'.join(short)+'。')
    if missing:
        out.append('、'.join(missing)+' 的该月数据受供应商额度限制，保留至上月的可用记录。')
    data=[[s,*[m[k] if m else None for k in ('rows','openings','slots','entries')]]
          for s,m in sorted(delivery.items())]
    return '\n\n'.join([''.join(out)+'首末日期不能保证每分钟都有成交。缺档时点保持缺失。',
        grid('主题基准 原档有效行 开盘可用日 可复核时点 执行价可核时点',data),
        '这里只数补充档在 12 月的基准记录。开盘分钟要有正成交量，执行价还要求当时有成交。'
        '零表示该来源没有可用记录，不能据此推断全市场没有成交。实际入模还要匹配个股、同行与收益标签。'])


def combine(summary,sections):
    start,last,n,prior=summary['calendar']
    c=summary['counts']
    ledger=grid('评价 组数 原始结果',[[k,v['groups'],'[指标和逐项对照]('+v['path']+')'] for k,v in summary['studies'].items()])
    return '\n\n'.join([
       '# T3 个股历史重训与配对归因',
       f'**历史开发评估**　{start} 至 {last}，{n:,} 个决策日。原区间从 {prior} 开始。'
       f"共复用和核对 {summary['fit_manifests']} 个独立训练版本，"
       f"日频 {c['日频']:,}、盘中 {c['盘中']:,}、行业及基金基准 {c['基准']:,} 次拟合。"
       f"合计 {c['合计']:,} 次，其中期末重拟合 {c['期末']:,} 次。"
       '计数按训练回执去重，包含各个时间折与子估计器，不能解释成互相独立的策略数量。',
       '本报告固定首次长区间重训使用的行业日线。另一次一级行业对照补回了 ETF 分红和拆股附近的行情，'
       '两版入口均在 DATA 中的 T3 数据说明内，细分行业与基金分组仍以本报告为准。',
       '## 开发结果摘要',
       '\n'.join('- '+sections['finding-'+k] for k in ('compare-sector','same-sector','compare-themes','intraday-sector')),
       '净差为两种排序在相同决策上的五日差额，每日等权。日期和成分会重叠，不能直接累加或年化。数据已用于开发。',
       sections['compare-sector'],sections['training'],sections['compare-themes'],sections['steps-themes'],
       '## 固定训练样本和三版首选股结果日',
       '直方图提升树的 8 项、旧版适配 32 项和增强 34 列使用同一批训练股票和打分候选。'
       '两两比较时，首选股结果缺失会让配对日数略有差别。因此追加一项严格的同日核对。'
       '先保留每版当日选择及原换股成本，再只比较三者均有结果的日期，不重新选股。下表为高成本净差（基点）。'
       '区间在每个组内对三种配对和正反两个方向同时校正，不能涵盖跨组挑选或此前的反复研究。',
       sections['three-sector'],sections['three-themes'],
       '## 固定候选名单后的排序对照',
       '这是看到各方法覆盖不同之后追加的开发诊断。保持已经生成的预测不变，只让九种方法在同一天都能打分的股票参与，'
       '每天至少要有两只。先独立选择并计算换手，再要求全部首选股都能观测收益。共同日和结果日的差额就是缺结果的日期。',
       '以五日高成本净差表示。8 项对强弱一列以 20 日相对强弱为基准，后七列统一以 8 项等权为基准。'
       '在同一行中，两列相减可以比较相应方法。各学习方法在这个对照中使用增强 34 列，行业专属和 14 项同行例外。'
       '每个组内对十五个固定比较校正，未同时覆盖多个行业或多轮研究。',
       sections['same-sector'],sections['same-themes'],sections['funds-themes'],
       '## 分钟线对盘中复核的增量',
       '从纽约时间 10 时起每半小时复核，提前收市时相应缩短。先在相同复核时点预测，再用当时已成熟的历史折外残差训练浅树。'
       '34 修正比较累计分钟与相同 34 列基线。累计对末分钟固定 8 项基线，比较当日截至复核的累计量与上一分钟量。'
       '允许有成交间断的分钟路径，另列全部分钟均有记录的误差结果。每日先平均可比较时点，再跨日等权平均。'
       '误差与选股有各自的分母。完整分钟和普通样本不同，净差按高成本计算。'
       '各组各时点在期末用于训练的样本数与末次标签时间见 [盘中训练样本](minute_terminal.csv)。'
       '不达标的行保留潜在样本数，实际拟合记为零。',
       december(summary['december']),sections['intraday-sector'],sections['intraday-themes'],
       '## 历次方法重训',
       '对同一行业同日的候选股，比较成对逻辑回归、LambdaMART、小型神经网络、极端随机树及按历史折外结果学习的第二组融合。'
       '表中前五项是高成本净差，一级行业基准是 34 列等权，主题基准是 14 项岭回归。'
       '末三列为个股自身收益三分类逻辑回归的有效行数、相对历史先验的 Brier 分数改善和最高置信度的十分箱加权绝对校准误差。'
       '不同方法的覆盖可不同，逐项配对数保留在下方明细。这些对照只作描述。',
       sections['models-sector'],sections['numerics-sector'],sections['iterations-sector'],sections['models-standard'],sections['models-themes'],sections['recovery-themes'],
       '分支还覆盖岭回归、Huber 损失、分段线性、偏最小二乘、核岭和随机傅里叶特征、样条广义加性模型、'
       '正负幅度分开建模、联合预测、分位数、近邻、下行风险、概率校准、偏移修正以及学习融合。'
       '行业专属保留科技 T01 至 T13、D01 至 D04、F01 至 F04，工业 I01 至 I03，可选消费 C01 至 C04，'
       '医疗 H01 至 H02 及通信、金融专属分支。只在有先决数据的组和折拟合。'
       '34 是增强输入表的宽度。专题模型可取子集、行业变量或由原始列派生变换，设计矩阵宽度随算法变化。'
       'GAM 保留三个指定来源，可选消费的变换展开后可超过 34 个数值。',
       '## 证据边界与复用',
       '以当时可知的 13F 与基金持仓确定候选及行业。训练排名前 200，打分排名前 150。'
       '按原时间网格每 20 个交易日滚动扩展。一般行业模型至少要有 120 日、240 行、40 个多股票日，各专题另有适用条件。'
       '先选出当时的第一名，再检查能否观察结果。结果缺失时保留空值。'
       '日频从下一开盘到第五个收盘，盘中改用复核后执行起点并保留相应终点。重叠五日回报不能直接累加或年化。',
       '历史日线按收盘后五分钟、分钟线按整根完成计入。持仓申报、证券身份、公司行动和标签成熟仍按可知日核对。'
       '已完成历史 K 线无需原供应商逐笔首发记录。未补齐的现金或拆股证据会中断连续样本。'
       '补证股未确认为原行业正式成员时只作单独观察。能源、公用事业、材料及房地产仍暂缓。',
       '使用过的开发窗口均已暴露，全部输入、训练、选择和目标早于 2026-01-01。未使用 MOOMOO，未打开封存测试进行评价。'
       '初查 311 曾出现两笔历史 ASML 事件的越界公告日期字段，二者均未作历史可用依据，相关分红未接续。'
       '未作连续账户、成交、税费或资金容量验证。最低已测可执行资金未知，当前无建议使用金额。',
       '### 结果索引',
       ledger,
       '训练和基准版本见 [拟合清单](fits.csv)，各组结果、行数及身份见 [索引](index.json)，校验摘要见 [回执](receipt.json)。'
       '详细输入、公司行动和个股补证范围见 DATA 域的 T3 数据说明。',
       grid('明细 一级行业 科技主题及成分组',[
         ['共同样本比较','[行业](compare-sector_daily.csv)','[主题与基金](compare-themes_daily.csv)'],
         ['候选状态与缺失原因','[行业](compare-sector_reasons.csv)','[主题与基金](compare-themes_reasons.csv)'],
         ['换股归因','[行业](compare-sector_attribution.csv)','[主题与基金](compare-themes_attribution.csv)'],
         ['入选特征','[行业](compare-sector_features.csv)','[主题与基金](compare-themes_features.csv)'],
         ['逐方法覆盖','[行业](models-sector_forecasts.csv)','[主题与基金](models-themes_forecasts.csv)'],
         ['概率、尾部与区间','[行业](models-sector_diagnostics.csv)','[主题与基金](models-themes_diagnostics.csv)'],
         ['换股与排序','[行业](models-sector_selection.csv)','[主题与基金](models-themes_selection.csv)'],
         ['失败与缺失原因','[行业](models-sector_audit.csv)','[主题与基金](models-themes_audit.csv)'],
         ['盘中覆盖','[行业](intraday-sector_clock_coverage.csv)','[主题与基金](intraday-themes_clock_coverage.csv)'],
         ['分时点比较','[行业](intraday-sector_clock.csv)','[主题与基金](intraday-themes_clock.csv)'],
         ['分年比较','[行业](intraday-sector_review_years.csv)','[主题与基金](intraday-themes_review_years.csv)']]),
       '明细中 models 表示各层原口径，full 表示专题全 34 列。单位列区分收益、概率、无量纲排序和风险。'
       'AB 为弹性网和提升树等权，H 为直方图提升树，native 为原区间重训。'
       'J 为行业专用算法和因子的组合，L 为本地基准，F 与 M 分别只改因子和算法。'
       'peer、fund 和 local 分别使用 14、10 和 5 项。top 为首选股净差，mae 为绝对误差改善，dense_mae 只使用完整分钟。'
       '审计表按方法输出统计缺失，不能跨输出合计为独立股票数。告警和没有通过支持条件的分支均保留。',''])
