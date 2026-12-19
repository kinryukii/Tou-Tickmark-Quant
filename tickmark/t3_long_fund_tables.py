"""Within-day explanation of the candidate set and score changes in the ETF study."""
from . import t3_long_tables as tables,t3_long_explanation as notes

SEMIS=('SOXX','SMH','XSD','SOXQ','PSI')


def summary(groups):
    effects=[]
    levels=[]
    stress=[]
    years=[]
    for name,g in groups.items():
        theme=g['theme']
        for arm,v in g['stress']['contrasts'].items():
            old=v['stats']
            reduced=v.get('reranked') or {}
            small=[r['high'] for r in v.get('leave_year_out',{}).values() if r['high'] is not None]
            stress.append([name,theme,arm,g['stress']['slots'],v['paired'],old['different'],
                    old['gross'],old['normal'],old['high'],v['top'],reduced.get('days'),reduced.get('high'),
                    min(small,default=None),max(small,default=None)])
        if 'attribution' not in g:
            continue
        a=g['attribution']
        cols=[name,theme,a['primary'],a['common'],a['days'],a['paired'],a['missing'],a['first'],a['last']]
        for stage,r in a['relative'].items():
            levels.append([*cols,stage,r['different'],r['gross'],r['normal'],r['high']])
        for stage,r in a['effects'].items():
            effects.append([*cols,stage,r['high'],*tables.lower(r),r['family_size']])
            years.extend([[name,theme,stage,y,by['days'],by['high']] for y,by in r['annual'].items()])
    head='组别 主题 并集行 交集行 决策日 结果日 缺结果日 结果首日 结果末日 '
    return {'funds-themes_effects.csv':tables.table(head+'拆分项 净差 下限5 下限20 下限40 校正组数',effects),
            'funds-themes_levels.csv':tables.table(head+'比较 首选不同 毛差 常规净差 高成本净差',levels),
            'funds-themes_years.csv':tables.table('组别 主题 拆分项 年 结果日 净差',years),
            'funds-themes_exclusion.csv':tables.table('组别 主题 比较强弱的输入 决策日 结果日 不同日 毛差 常规净差 高成本净差 '
                 '贡献最大证券 剔除后结果日 剔除后净差 逐年剔除最小净差 逐年剔除最大净差',stress)}


def block(groups):
    names=['fund_'+name for name in SEMIS]
    if set(names)!={n for n,g in groups.items() if n.startswith('fund_') and g['theme']=='semiconductors'}:
        raise ValueError('Changed semiconductor group mapping')
    def row(n):
        a=groups[n]['attribution']
        return [n[5:],a['paired'],*[a['relative'][k]['high'] for k in ('union','restricted','fund')],
                *[a['effects'][k]['high'] for k in ('slate','scores','total')]]
    def remove(n):
        values=groups[n]['stress']['contrasts']
        v=values['AB34']
        s=v['reranked'] or {}
        return [notes.label(n),v['paired'],values['AB8']['stats']['high'],v['stats']['high'],v['top'],
                s.get('days'),s.get('high')]
    a=[g['attribution'] for g in groups.values() if 'attribution' in g]
    return '\n\n'.join(['## 单只 ETF 的差异从哪里来',
        '按各基金的共同样本比较 34 项和 8 项特征，分别列出归因与分期结果。',
        '并集模型保留主题内全部合格股票。限定股票时，用相同评分只在交集内选股。最后改用基金组模型，在同一交集内选股。'
        '候选变化为限定股票后的净差减去并集净差，评分变化为基金模型净差减去限定股票后的净差。各基金的共同日不同，这张表的数值不必等于上面的九方法比较。'
        '这是条件比较，不能解释为因果贡献。',
        notes.grid('基金 结果日 并集模型 限定股票 基金模型 候选变化 评分变化 合计变化',[row(n) for n in names]),
        '在可比较的基金中，替换为单基金评分后，34 列相对 8 项的净差进一步提高的组数为 '
        +notes.positive([v['effects']['scores']['high'] for v in a])+'。'
        '区间就每个变化分别按 27 组校正。见[全部组](funds-themes_effects.csv)、'
        '[分层收益与调仓](funds-themes_levels.csv)、[年度结果](funds-themes_years.csv)。',
        '### 更换强弱基准和剔除主要贡献股',
        '下表回到九方法同日样本。8 项和 34 列分别与 20 日强弱比较。'
        '剔除指定证券后重新比较。详见[剔除检验](funds-themes_exclusion.csv)。',
        notes.grid('组别 同日 8对强弱 34对强弱 主要证券标识 剔除后日数 剔除后34对强弱',
              [remove(n) for n in ('semiconductors',*names,'ai_and_robotics','fund_ROBT','software')])])
