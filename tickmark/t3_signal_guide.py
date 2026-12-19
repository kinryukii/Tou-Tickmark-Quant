"""Interpretation for the registered T3 studies. Keep targets and comparison arms separate."""
from . import t3_sector_plan as plan,t3_long_tables as base,t3_long_explanation as words

SECTORS=(*words.ORDER,plan.SHORT)
THEMES=dict(semiconductors='半导体',software='软件',cloud='云计算',cybersecurity='网络安全',
    internet='互联网',communications='通信技术',gaming='游戏',ai_and_robotics='人工智能与机器人',
    digital_infrastructure='数字基础设施')
VIEWS=dict(AB8='8 项等权',AB34='34 列等权',J='行业专属',H8='8 项直方图树',H32='旧 32 项直方图树',
    H34='34 列直方图树',local='5 项个股岭回归',fund='10 项含主题岭回归',peer='14 项含同行岭回归',
    peer_hist='14 项直方图树',Cum34='34 列加累计分钟修正',Cum8='8 项加累计分钟修正',
    Last8='8 项加前一分钟修正',context='行业背景单列排序')
MODES=dict(direct='单列',observed='有值间置换',joint='标记与值联动',ic='仅排序相关')
CHANNEL=dict(models='原输入',full='改用34列')
INPUTS=dict(ret_1='1 日收益',ret_5='5 日收益',ret_20='20 日收益',ret_60='60 日收益',
    relative_5='5 日行业相对收益',volatility_20='20 日波动',dollar_volume_change_20='20 日成交额变化',
    overnight_total_return_gap='含分配的隔夜跳空',relative_strength_10='10 日相对强弱',relative_strength_20='20 日相对强弱',
    signal_direction='信号方向',signal_age_sessions='信号距今天数',signal_realized_change='信号后累计收益',
    signal_realized_relative_change='信号后相对收益',session_open_to_close_return='开盘至收盘收益',
    relative_overnight_gap='相对隔夜跳空',relative_session_open_to_close_return='相对日内收益',
    prior_peer_excess_mean='前期同行平均超额',prior_peer_excess_positive_share='前期同行正超额比例',
    peer_follow_signed_excess='跟随同行方向的超额',peer_follow_slope_60='60 日同行跟随斜率',
    vol_20='20 日波动',overnight_gap='隔夜跳空',vs_fund_5='5 日相对主题强弱',vs_fund_20='20 日相对主题强弱',
    fund_vs_parent_20='主题相对 XLK 的20日强弱',relative_strength_interaction='个股相对主题强弱 × 主题相对科技强弱',
    holding_count='主题内共同持有基金数',vs_other_5='5 日相对其他同行',vs_other_20='20 日相对其他同行',
    other_up_20='其他同行20日上涨比例',other_dispersion_20='其他同行20日收益离散度',
    down20='20 日下行波动',up20='20 日上行波动',turnover_change20='相邻两段20日平均成交额变化',
    path_since_open='开盘至复核前价格变化',previous_session_relative_cumulative_reported_volume='相对上个交易日同刻的累计成交量',
    excess_path='累计档相对基准价格变化',path_since_observed_open='观测开盘至上分钟价格变化',
    last_completed_minute_same_clock_relative_volume='上个完整分钟的同刻相对量',peer_relative_path='单分钟档相对基准价格变化',
    next_residual20='20 日残差',next_vote_delta='方向票差',next_peers='同行背景',next_trend='趋势背景',
    scale_sd20='20 日标准差',scale_sd60='60 日标准差',scale_ewma20='20 日指数加权波动',
    tech_etf_mean_correlation='科技 ETF 平均相关',correlation_x_stock_strength='平均相关 × 个股强弱',
    correlation_x_realized_strength='平均相关 × 已实现强弱')
for h in (5,10,20,50,60,120):
    for stem,title in [('vs_ma','相对均线偏离'),('vol','波动率'),('high','距区间高点'),('low','距区间低点'),
                        ('drawdown','最大回撤幅度'),('volume_change','平均成交量环比')]:
        INPUTS[stem+str(h)]=str(h)+' 日'+title
for h in (1,3,5,10,20,40,60,120):
    INPUTS['total_ret_'+str(h)]=str(h)+' 日总收益'
for a,b in ((5,20),(10,20),(20,50),(20,60),(50,120)):
    k=f'{a}_{b}'
    INPUTS['ma'+k]=f'{a} 日相对 {b} 日均线偏离'
    INPUTS['volume'+k]=f'{a} 日与 {b} 日均量比'
for sym in ('IGV','SOXX','XSD'):
    INPUTS['beta_'+sym]='对 '+sym+' 的敏感度'
    INPUTS['beta_move_'+sym]='对 '+sym+' 的敏感度 × 变动'
    for n in (10,20):
        k=sym.lower()+'_relative_'+str(n)
        INPUTS[k]=f'{sym} {n} 日相对强弱'
        INPUTS[k+'_x_stock_strength']=INPUTS[k]+' × 个股强弱'
TECH=dict(soxx='半导体',compact='精简',rolling='滚动',shrinkage='收缩',dcc='动态相关',relative_only='仅相对强弱')


def field(k):
    if k.endswith('_present'):
        return field(k[:-8])+'有值标记'
    for a,t in TECH.items():
        prefix='Tech_'+a+'_'
        if k.startswith(prefix):
            return t+' · '+field(k[len(prefix):])
    return INPUTS[k]


def industry(group,custom=True):
    if group not in SECTORS:
        return '同行岭回归'
    name=(plan.CHALLENGE if custom else plan.REFERENCE)[group]
    return words.METHOD[name]+('短窗' if group==plan.SHORT else '')


GENERIC=dict(AB34='34 列等权',AB8='8 项等权',rs20='20 日相对强弱',EN8='8 项弹性网',EN34='34 列弹性网',
    Tree8='8 项浅层提升树',Tree34='34 列浅层提升树',extra='极端随机树',pairwise='成对逻辑排序',
    mlp='多层感知机',lambdamart='LambdaMART 排序',paired_ridge='成对排序同特征岭回归',own_ridge='自身收益岭回归',
    relative_ridge='超额收益岭回归',H34='34 列直方图提升树',H8='8 项直方图提升树',H32='旧 32 项直方图提升树',
    leaf20='限制叶样本提升树',Learned8='8 项历史学习权重',Learned34='34 列历史学习权重',logistic='逻辑回归',
    prior='历史频率',gam='样条广义加性模型',medical_prior='医疗历史频率',linear3='三分类线性模型',
    slope='随机斜率',slope_own='随机斜率 · 自身',tail_logit='尾部逻辑回归',tail_tree='尾部树',severity='超阈后损失',
    Top12='折内选 12 列',All34='完整 34 列',RidgeSelected='筛选后岭回归',RidgePlus='扩展岭回归',Plus='扩展输入',
    I01='工业换股基线',I02='工业换股扩展',I03='工业换股全量',C01='原预警及原选择',C02='更新预警',
    C03='更新替代股',C04='更新预警及替代股',S01='通信专属',S02='金融专属',H01='医疗模型一',H02='医疗模型二',
    Medical1='医疗前版一',Medical2='医疗前版二',D01='方向与幅度分解',D01_direct='幅度直接回归',
    D02='尾部逻辑回归',D03='尾部提升树',D04='损失区间',F01='稀疏融合',F02='仅排序融合',
    F03='可靠度融合',F04='分状态收缩融合')
for j,title in enumerate(('固定效应','随机斜率','残差','方向票差','残差与票差','价格路径','路径与样条',
        'ETF 敏感度','敏感度和同行','提升回归树','LambdaMART','趋势','残差与路径样条'),1):
    GENERIC[f'T{j:02d}']='科技 · '+title
for n in (1,2):
    for tag,t in (('Equal','等权'),('Learned','学习权重')):
        GENERIC[f'Pool{n}'+tag]=f'模型池 {n} · '+t
for a,desc in dict(TECH,base='基础').items():
    for s,t in [('pairwise','成对排序'),('shallow_gbr','浅层树'),('elastic_net','弹性网')]:
        GENERIC['Tech_'+a+'_'+s]=desc+' · '+t


def method(k,g):
    if k in GENERIC:
        return GENERIC[k]
    if k in ('J','industry'):
        return industry(g)
    if k in ('F','L','M','P') and g in plan.PRIMARY:
        return dict(P='跨行业基础',L='行业基础',F='行业特征',M='基础挑战者')[k]+' · '+industry(g,k=='M')
    if k in VIEWS:
        return VIEWS[k]
    if k.startswith('C_'):
        return '校准 · '+method(k[2:],g)
    for suffix,t in (('_own','自身'),('_relative','超额')):
        if k.endswith(suffix):
            return method(k[:-len(suffix)],g)+' · '+t
    for stem,title in [('knn','近邻'),('qrf','分位数森林'),('mixed','混合效应'),('krr','核岭'),
                 ('pls','偏最小二乘'),('full_rff_ridge','完整随机傅里叶岭'),('rff_ridge','随机傅里叶岭'),
                 ('full_ridge','完整岭'),('ridge','岭回归')]:
        if k.startswith(stem) and k[len(stem):].isdigit():
            return title+' '+k[len(stem):]
    if k.startswith(('Own8_','Own34_')):
        tag,head=k.split('_',1)
        title={'A':'自身 A','B':'自身 B','expanding_mean':'扩展均值','expanding_mean_mean':'均值修正',
               'expanding_mean_median':'中位数修正','expanding_mean_optimized_median':'优化中位数修正',
               'industry_ridge':'行业岭回归','industry_spy_ridge':'行业和 SPY 岭回归','mean_252':'252 日均值',
               'selected':'已选模型','shrunk_mean':'收缩均值'}.get(head,head)
        return tag[3:]+' 列 · '+title
    return k


def years(series):
    return [v for _,(n,v) in sorted(series.items()) if n>=plan.GATE['year_pairs'] and v is not None]


def sign(lo,hi):
    if lo is not None and lo>0:
        return 1
    if hi is not None and hi<0:
        return -1
    return 0


def result(days,values,bounds,changes=None):
    """Descriptive support and interval, never a promotion rule."""
    if not days:
        return '无有效日'
    if days<plan.GATE['paired'] or len(years(values))<plan.GATE['years']:
        return '跨期样本不足'
    if changes is not None and changes<plan.GATE['changes']:
        return '未改变首选' if not changes else '改选日少'
    if None in bounds:
        return '区间不足'
    return {1:'区间全正',-1:'区间全负',0:'方向未定'}[sign(*bounds)]


def feature_status(r):
    if r['mode']=='ic':
        if not r['ic_days']:
            return '同日无可比变动' if r['observed_rows'] else '无观测'
        return 'IC '+result(r['ic_days'],r['ic_years'],r['ic_interval'])
    if not r['mae_days'] and not r['high_days']:
        return '无模型对照'
    if not r['moved_scores']:
        return '置换未改分'
    if r['mode']=='joint' and not r['ic_days']:
        return '标记缺乏变动'
    a=result(r['high_days'],r['high_years'],r['high_interval'],r['affected_days'])
    b=result(r['mae_days'],r['mae_years'],r['mae_interval'])
    if a in ('区间全正','区间全负'):
        return '净差'+a
    if b in ('区间全正','区间全负'):
        return '误差改善' if b=='区间全正' else '误差变差'
    return a
