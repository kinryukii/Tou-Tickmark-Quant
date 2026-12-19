"""A concise reader for pre-committed T4 comparisons, without copying forecasts or selecting winners."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from urllib.parse import quote
from collections import Counter
import sqlite3,json,math,os
from . import (storage,study,t4_tech_cards as cards,t4_tech_groups as more,t4_tech_relative as rel,
    t4_tech_inputs as themes,t4_tech_views as view,t4_tech_supply as supply,t4_tech_clock as clock,
    t4_wide as w,t4_wide_report as tables,t4_wide_stats as stats,t4_wide_book as book)
from .resources import JobMeter
from .t4_sector import single_writer

PAIRS='paired_scope'
RULES={'intraday':cards.RULE,'individual':cards.RULE,more.LOCAL:more.RULE,more.ADDED:more.RULE,PAIRS:rel.POLICY}
ARMS={**cards.METHODS,**more.ARMS,PAIRS:rel.METHODS}
TITLES={'intraday':'固定盘中双轮模型','individual':'逐股独立模型与缺失回退',
        more.LOCAL:'逐股六种特征视图的同样本比较',more.ADDED:'三类抽样试验',PAIRS:'同一订单下的个股与分组模型'}
LABELS={'r2_realtime':'盘中双轮实时','ridge_unrestricted':'全部合格订单的分钟模型',
        'all34_with_fallback':'34 列含回退','local16_with_fallback':'局部 16 列含回退',
        'ridge_minute':'同样本分钟','ridge_base8':'基础 8 列','ridge_path26':'路径 26 列',
        'ridge_peer16':'同业 16 列','ridge_local16':'局部 16 列','ridge_all34':'完整 34 列'}
RULE=dict(target='T4',stage='read-only fixed decision summary of historical T4 security execution',
    cutoff_exclusive=w.END,clock=clock.POLICY,origins={k:storage.digest(v) for k,v in RULES.items()},
    comparison='every supplied frozen cohort, separately by side, paired against both anchors. No ranking by outcomes.',
    reporting='retain number of eligible orders, joint evidence, direct decisions and paired costs/fills in both regimes',
    evidence='exploratory development only. Point screens are descriptive, no deployment, no tuning or family-wise claim',
    thresholds=w.PROTOCOL['threshold'],minimum=[stats.MIN_DAYS,stats.MIN_PLANS],methods=ARMS,
    labels=LABELS,titles=TITLES)
CODE=('t4_tech_digest','t4_tech_cards','t4_tech_groups','t4_tech_relative','t4_tech_supply',
      't4_wide_report','t4_wide_stats','t4_wide_book')


def sources(numbers):
    records=[]
    with closing(sqlite3.connect((w.scope()/'research_trials.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        for i in numbers:
            r=db.execute("""SELECT json_extract(a.result,'$.group'),json_extract(a.result,'$.subject'),
                json_extract(a.result,'$.report'),json_extract(d.spec,'$.protocol_id'),
                json_extract(d.spec,'$.fit_identity'),json_extract(d.spec,'$.code')
                FROM attempts a JOIN designs d ON d.id=a.design_id
                WHERE a.id=? AND a.status='completed' AND d.stage='evaluation'
                AND json_extract(d.spec,'$.protocol.target')='T4'
                AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?""",(i,w.END)).fetchone()
            if not r or r[0] not in RULES or r[3]!=RULE['origins'][r[0]]:
                raise ValueError('Unregistered T4 comparison '+str(i))
            group,name,key,_,parents,code=r
            expected=json.loads(code)
            if (len(key)!=64 or set(key)-set('abcdef0123456789') or
                w.pipeline._implementation(*expected)!=expected):
                raise ValueError('Changed input or evaluation code')
            folder=w.path('results','cards',key)
            records.append(dict(group=group,subject=name,key=key,fit=json.loads(parents),
                                proof=storage.file_hash(folder/'manifest.json')))
    if len(set(r['key'] for r in records))!=len(records):
        raise ValueError('Repeated summary by another attempt')
    return sorted(records,key=lambda r:(list(RULES).index(r['group']),r['subject']!=view.P,r['subject'],r['key']))


def num(s):
    if s in ('',None):
        return None
    value=float(s)
    return value if math.isfinite(value) else None


def gate(pair):
    if any(int(r['days'])<stats.MIN_DAYS or int(r['orders'])<stats.MIN_PLANS for r in pair):
        return '样本不足'
    all_cost=[num(r[k+'_saved_bp']) for k in book.REGIMES for r in pair]
    all_fill=[num(r[k+'_fill_delta']) for k in book.REGIMES for r in pair]
    if None in all_cost or None in all_fill:
        return '缺证据'
    cost=min(all_cost)>=RULE['thresholds']['saving_bps']
    fill=min(all_fill)>=-RULE['thresholds']['max_fill_loss']
    return ('均达标' if fill else '成交不足') if cost else ('成本不足' if fill else '两项不足')


def title(name):
    if name==view.ALL:
        return '逐股'
    if name.startswith(view.ETF):
        return name[len(view.ETF):]+' 本身'
    if name.startswith(view.HOLD):
        return name[len(view.HOLD):]+' 持仓'
    return themes.LABELS.get(name,supply.NAMES.get(name,name))


def combined(group,name,rows):
    pool=[r for r in rows if r['quantity']=='all']
    table={(r['arm'],r['side'],r['reference']):r for r in pool}
    if len(table)!=len(pool) or len(table)!=len(ARMS[group])*4:
        raise ValueError('Missing or repeated policy or anchor')
    for arm in ARMS[group]:
        for side in w.SIDES:
            p=[table[arm,side,k] for k in stats.BOTH]
            for field in ('name','plans','prior34','direct','paired_direct','first_decision','orders','days'):
                if p[0][field]!=p[1][field]:
                    raise ValueError('Denominator does not match the anchor')
            r=p[0]
            if (r['name']!=name or not 0<=int(r['paired_direct'])<=int(r['orders'])<=int(r['plans'])
                or not int(r['paired_direct'])<=int(r['direct'])<=int(r['plans'])):
                raise ValueError('Invalid stock coverage')
            row=dict(cohort=name,subject=title(name),group=group,arm=arm,side=side)
            for k in ('plans','prior34','orders','direct','paired_direct','first_decision','days'):
                row[k]=int(r[k])
            for ref,original in zip(stats.BOTH,p,strict=True):
                for k,v in original.items():
                    if k.endswith(('_bp','_delta','lo95','hi95')):
                        row[ref+'_'+k]=num(v)
            row['screen']=gate(p)
            yield row


def link(base,src,label):
    return '['+label+']('+quote(Path(os.path.relpath(src,base)).as_posix(),safe='/._-')+')'


def section(lines,group,data):
    lines.extend(['## '+TITLES[group],''])
    delta=tables.delta
    if group==PAIRS:
        lines.append('每行比较同一只股票的相同订单。节省为正表示前一模型的执行成本较低，成交率差为正表示成交更多。')
        lines.append('')
        lines.extend(tables.mdtable(['比较','视图','方向','配对订单','正常节省','压力节省','正常成交差，百分点','压力成交差，百分点'],
          [[title(r['focal'])+' 对 '+title(r['reference']),LABELS.get(r['arm'],r['arm']),
           '买' if r['side']=='buy' else '卖',int(r['orders']),delta(r['base_saved_bp']),delta(r['stress_saved_bp']),
           points(r['base_fill_delta']),points(r['stress_fill_delta'])] for r in data]))
        return
    if group==more.LOCAL:
        lines.extend(['六种视图严格限于同时具备直接判断及完整成交证据的订单。'
                      '原始策略的业务回退计入逐股执行表，未计入本节。特征带来的变化见源表“方法对照”。',''])
    if group==more.ADDED:
        lines.extend(['树模型按 15 分钟错位抽取训练分钟，两种序列模型按 5 分钟错位。每个可评价订单均逐分钟判断。'
                      '下表按预先确定的顺序列出 18 种策略，各组均单列，未根据收益挑选展示项。',''])
    small=len(data)>40
    counts=Counter(x['screen'] for x in data)
    lines.extend([f"两项基准、两个情形的点估计都达到成本和成交门槛的有 {counts['均达标']} / {len(data)} 项。"
                  f"样本不足的另有 {counts['样本不足']} 项。按方向和策略分别计数，不能视为独立试验。",''])
    if small:
        lines.extend(['各组完整数值见 [按基准与方向的汇总](effects.csv)。分组计数如下。',''])
        rows=[]
        for name in dict.fromkeys(r['cohort'] for r in data):
            part=[r for r in data if r['cohort']==name]
            c=Counter(r['screen'] for r in part)
            rows.append([title(name),len(part),c['均达标'],c['样本不足'],c['成本不足'],c['成交不足'],c['两项不足'],c['缺证据']])
        lines.extend(tables.mdtable(['组别','合计','均达标','样本不足','成本不足','成交不足','两项不足','缺证据'],rows))
        return
    rows=[]
    for r in data:
        def twin(regime):
            return ' / '.join(delta(r[k+'_'+regime+'_saved_bp']) for k in stats.BOTH)
        def fills(regime):
            return ' / '.join(points(r[k+'_'+regime+'_fill_delta']) for k in stats.BOTH)
        who=r['subject'] if group=='intraday' else LABELS.get(r['arm'],r['arm'])
        rows.append([who,'买' if r['side']=='buy' else '卖',f"{r['orders']:,} / {r['plans']:,}",
                     f"{r['paired_direct']:,}",twin('base'),twin('stress'),fills('base'),fills('stress'),r['screen']])
    lines.extend(tables.mdtable(['组别或输入','方向','配对 / 原始','其中直接','正常节省','压力节省',
                 '正常成交差','压力成交差','点估计'],rows))


def points(value):
    v=num(value)
    return '—' if v is None else f'{100*v:+.3f}'


def build(tmp,identity,references,meter):
    effects=[]
    hyperlinks=[]
    relative=[]
    for origin in references:
        group,key,name=origin['group'],origin['key'],origin['subject']
        d=w.path('results','cards',key)
        meta=w.verify(d,key)
        if storage.file_hash(d/'manifest.json')!=origin['proof'] or meta['clock']!=clock.POLICY:
            raise ValueError('Changed timing report during aggregation')
        if group==PAIRS:
            batch=[r for r in tables.verified_rows(d,'paired.csv') if r['quantity']=='all']
            if len(batch)!=len(rel.METHODS)*2 or meta['coverage']['cohort']!=name:
                raise ValueError('Lost cross-scope method')
            relative.extend(batch)
        elif meta['name']!=name or meta['group']!=group or list(ARMS[group])!=meta['policies']:
            raise ValueError('Wrong decision source')
        else:
            effects.extend(combined(group,name,tables.verified_rows(d,'policy.csv')))
        files=[('policy.csv','两种股数'),('issuers.csv','逐只证券'),('years.csv','逐年'),
                ('contrasts.csv','方法对照'),('paired.csv','跨层比较')]
        hyperlinks.append([title(name),TITLES[group],' · '.join(link(tmp,d/file,label) for file,label in files if file in meta['files'])])
        w.guard(meter)
    if effects:
        book.csvfile(tmp/'effects.csv',effects)
    lines=['# T4 开盘半小时后的买卖执行比较','',
      '证券、方向和股数在判断前已确定。正常交易日从美东 09:59 开始逐分钟判断，最早 10:00 尝试成交。'
      '压力情形最早 10:01。首次启动与实际成交分别记录。两种股数为 10 股和 1,000 股，买卖分开。','',
      '## 如何读表','',
      '成本与成交差的双数值依次对照立即执行和等十分钟。成本节省单位为基点，成交率差单位为百分点，正数有利于模型。'
      '全表只比较相同订单，两个成交情形都需要有效证据。先按交易日内订单取平均，再给各日相同权重。'
      '“其中直接”统计直接模型决策及到期决策，其他回退仍留在可执行策略的配对结果中。','',
      '描述性门槛为至少 60 个配对交易日、200 笔计划，正常与压力情形下相对两项基准均节省至少 1 个基点，'
      '成交率损失最多 0.5 个百分点。点估计达到门槛仍需考虑不确定性。'
      '汇总表保留 5 个交易日分块、400 次重抽样的边际 95% 区间。','',
      '仅使用 2026 年以前已暴露的开发历史和按时间滚动的折外判断。模型的期末拟合不参与自身评价。'
      '这些比较只用于开发研究。重叠成分在各池独立比较，不能将各行订单或节省相加。','']
    if effects:
        lines+=['[下载按方向汇总与区间](effects.csv)','']
    for group in RULES:
        data=relative if group==PAIRS else [r for r in effects if r['group']==group]
        if data:
            section(lines,group,data)
    lines+=['## 可追溯明细','']
    lines.extend(tables.mdtable(['组别','方法','已核验明细'],hyperlinks))
    (tmp/'opening.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    w.seal(tmp,identity,inputs=references,policies=len(effects),relative=len(relative),
           counts=Counter(r['screen'] for r in effects),clock=clock.POLICY)


def execute(numbers):
    entries=sources(numbers)
    fits={r['key']:r['fit'] for r in entries}
    config=dict(protocol=RULE,fit_identity=fits,protocol_id=storage.digest(RULE),weight=.5,
              input=entries,code=w.pipeline._implementation(*CODE))
    ref=next(iter(entries[0]['fit'].values()))
    meter=JobMeter()
    with study.track(w.scope(),'evaluation',config,planned_fit=ref,weight=.5) as trial:
        dest=w.path('analysis','reports',trial.key)
        with single_writer(w.path('training','locks',trial.key,'reader')):
            made=storage.publish(dest,lambda tmp:build(tmp,trial.key,entries,meter))
            m=w.verify(dest,trial.key)
            if m['inputs']!=entries:
                raise ValueError('Unmatched evidence')
        trial.result=dict(report=trial.key,policies=m['policies'],relative=m['relative'],counts=m['counts'],
               new_fits=0,new_bytes=storage.tree_bytes(dest) if made else 0,resources=w.guard(meter))
        w.emit('digest',attempt=trial.attempt,**{k:v for k,v in trial.result.items() if k!='resources'})


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('numbers',nargs='+',type=int)
    execute(parser.parse_args().numbers)
