"""Verify the complete opening-clock equity grid and its separate security-specific baseline."""
from argparse import ArgumentParser
from contextlib import contextmanager,ExitStack
from pathlib import Path
import json,os
import numpy as np
from threadpoolctl import threadpool_limits
from . import (storage,study,t4_tech_fund_report as grid,t4_tech_train as train,t4_tech_dispatch as dispatch,
               t4_tech_pending as pending,t4_tech_runtime_scope as scope,t4_tech_views as view,t4_tech_cards as cards,
               t4_tech_stock as stock,t4_tech_clock as clock,
               t4_wide as w,t4_wide_run as run,t4_wide_final as final,t4_wide_stats as stats,t4_wide_report as prior)
from .resources import JobMeter
from .t4_sector import single_writer
from .t4_research_ten_hooks import temporary

RULE=dict(grid.RULE,stage='verify full earlier-clock equity fits, ledgers and paired uncertainty',
          cohort='Ten additional independent sectors plus the stocks held by each of 27 funds. Individual and XLK studies remain separate.',
          family='jointly adjust the precommitted policy across all eligible group-side comparisons here. Never sum memberships as unique orders.')
CODE=('t4_tech_equity_report','t4_tech_cards','t4_tech_stock','t4_tech_supply','t4_tech_handoff',
      *pending.CODE,*scope.CODE,*grid.CODE)


def checkpoint(keys,*,ready=True):
    index,profile,serial,receipt=keys
    saved=grid.jobs.batch.read_status(grid.jobs.path('stocks'))
    if (saved['input']!=dict(key=index,profile=profile,serial=serial) or saved['check'] or saved['mode']!='stocks'
        or saved['empty'] or ready and (saved['live'] or saved['failed'] or saved['queued'] or saved['phase']!='completed'
        or set(saved['items'])!=set(saved['completed']))):
        raise ValueError('Full registered stock grid is not complete')
    coverage=w.verify(view.index_location(index),index)['coverage']
    names=sorted(set(coverage)-{view.ALL,view.P})
    full={name+'/'+phase for name in names for phase in train.PHASES}|{view.ALL+'/'+stock.GROUP}
    if (len(names)!=37 or sum(k.startswith(view.HOLD) for k in names)!=27 or
        len(saved['items'])!=len(full) or set(saved['items'])!=full or not all(coverage[k]['score'] for k in names)):
        raise ValueError('Unexpected earlier-clock universe')
    policy=scope.roster(*keys)
    if ready and saved.get('efficiency',{}).get('implementation')!=receipt:
        raise ValueError('Missing resource routing')
    return saved,names,policy,coverage


@contextmanager
def enter(keys,policy,name):
    with ExitStack() as stack:
        if name in policy['subjects']:
            stack.enter_context(dispatch.routed(keys,name,'score'))
            stack.enter_context(scope.resource(*keys,name,'score'))
        else:
            stack.enter_context(pending.route(keys,name,'score'))
        tape,ref,_,_=stack.enter_context(train.model_scope(*keys[:3],name))
        stack.enter_context(train.summary.enabled())
        if ref.id['index']!=keys[0] or ref.id['name']!=name or max(ref.days)>=w.END or ref.first_minute!=clock.FIRST:
            raise ValueError('Unexpected stock entry')
        yield tape,ref


def group(keys,policy,name):
    with enter(keys,policy,name) as (tape,ref):
        cat=train.catalog(tape)
        _,score,pairs=stats.specification(cat)
        terminal,_,parent=final.contract(tape,False)
        end=run.key_for(terminal)
        if (parent!=cat.fits['intraday'] or set(cat.fits)!=set(train.group.FAMILIES) or
                cat.ref.id!=ref.id or len(cat.arms)!=122):
            raise ValueError('Inconsistent stock catalog')
        return cat,score,pairs,end


def counts(ref,name,claimed):
    # The training and teacher tapes deliberately include ranks 151..200. Only the ledger restricts the rank.
    order=np.load(view.index_location(ref.index)/'order.npy',mmap_mode='r',allow_pickle=False)
    if order.dtype!=view.SCHEMA or ref.days[0][:7]!=ref.months[0] or max(ref.days)>=w.END or view.b.FIRST!=30:
        raise ValueError('Changed development calendar')
    use=view.group_mask(order,name,ref.symbols)
    if np.count_nonzero(use)!=claimed['days']:
        raise ValueError('Unexpected stock membership')
    use&=order['day']>=view.b.FIRST
    if np.any(order['rank'][use]>200):
        raise ValueError('Rank outside the registered stock universe')
    total=int(np.count_nonzero(use))
    use&=order['rank']<=150
    eligible=int(np.count_nonzero(use))
    if (eligible!=claimed['score'] or 4*eligible!=claimed['plans']
        or np.count_nonzero(use&order['has_daily'])!=claimed['prior34']):
        raise ValueError('Inconsistent forward or evaluation coverage')
    return total


def individual(db,keys,saved,coverage):
    name=view.ALL
    with cards.provider(keys[0],name,keys[1],keys[2]) as (ref,label):
        if ref.first_minute!=clock.FIRST or max(ref.days)>=w.END:
            raise ValueError('Wrong individual stock clock')
        spec,fit,folder,_=cards.choose(ref,label,stock.GROUP)
    attempt=grid.identity(db,saved,name,stock.GROUP,fit)
    forward=counts(ref,name,coverage[name])
    # Link the actual archived issuer report. A later change to the cards entry point
    # cannot retroactively change the code identity of either evaluation.
    uid='5cde1ea7bc2ec4b1e81f1ba0a63fbf64a9ae6b980b273251be0354200c129dec'
    row=db.execute("""SELECT d.spec FROM designs d WHERE d.id=? AND d.stage='evaluation'
        AND json_extract(d.spec,'$.protocol.target')='T4' AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=?
        AND json_extract(d.spec,'$.protocol.clocks.first_decision')=29
        AND json_extract(d.spec,'$.fit_identity.individual')=?""",(uid,w.END,fit)).fetchone()
    if not row:
        raise ValueError('Unknown original attribution receipt')
    archive=json.loads(row[0])
    def compatible(s):
        return dict(s,code={k:v for k,v in s['code'].items() if k!='t4_tech_cards'})
    if (storage.digest(dict(stage='evaluation',spec=archive))!=uid or
        storage.digest(compatible(archive))!=storage.digest(compatible(spec)) or
        archive['code']['t4_tech_cards']!='260222691654b8d5697405b204087ea319cf8fca48f0736bb8c94bcc44948da8'):
        raise ValueError('Changed issuer attribution source')
    path=w.path('results','cards',uid)
    details=w.verify(path,uid)
    origin=storage.read(folder/'complete.json')
    if (origin['design']!=fit or origin['sector']!=name or origin['folds'][-1][0]!='terminal'
        or any(t[0]>=w.END for t in origin['folds'][:-1]) or origin['days']!=forward
        or details['series']!=storage.file_hash(folder/'complete.json') or details['fit']!=fit
        or details['clock']!=clock.POLICY or details['coverage']['stock_days']!=coverage[name]['score']
        or details['coverage']['plans']!=coverage[name]['plans']):
        raise ValueError('Missing or contaminated individual evidence')
    last=folder/'terminal'/'manifest.json'
    if storage.file_hash(last)!=origin['folds'][-1][1]:
        raise ValueError('Terminal manifest changed')
    terminal=storage.read(last)['details']
    ids=db.execute("""SELECT a.id,json_extract(a.result,'$.new_fits'),json_extract(a.result,'$.new_bytes')
        FROM attempts a JOIN designs d ON a.design_id=d.id WHERE d.id=? AND d.stage='evaluation'
        AND a.status='completed' AND json_extract(d.spec,'$.protocol.target')='T4'
        AND json_extract(d.spec,'$.protocol.cutoff_exclusive')=? AND json_extract(d.spec,'$.protocol.clocks.first_decision')=29
        ORDER BY a.id""",(uid,w.END)).fetchall()
    if len(ids)<2 or any(x[1] for x in ids) or ids[-1][2]:
        raise ValueError('Individual cards were not reopened')
    return dict(fit=fit,attempt=attempt,cards=uid,archived_code=archive['code']['t4_tech_cards'],receipt=storage.file_hash(path/'manifest.json'),
        attempts=[ids[0][0],ids[-1][0]],origins=len(origin['folds']),eligible=origin['eligible'],fits=origin['fits'],
        forward=forward,heads=terminal['with_model'],assets=terminal['assets'],**details['coverage'])


def configure(keys):
    saved,names,policy,coverage=checkpoint(keys)
    links={}
    groups={}
    fits={}
    with dispatch._read() as db:
        separate=individual(db,keys,saved,coverage)
        for name in names:
            cat,score,pairs,end=groups[name]=group(keys,policy,name)
            ids=dict(cat.fits,terminal=end,ledger=cat.key,score=score)
            attempts={k:grid.identity(db,saved,name,k,v) for k,v in ids.items()}
            fits[name]=cat.fits
            links[name]=dict(attempts=attempts,terminal=end,score=score,ledger=cat.key,
                             forward=counts(cat.ref,name,coverage[name]),orders=coverage[name]['plans'],days=coverage[name]['score'],prior34=coverage[name]['prior34'])
    spec=dict(protocol=RULE,protocol_id=storage.digest(RULE),weight=.5,fit_identity=fits,
              input=dict(keys=list(keys),mode='stocks',links=links,queue=saved['trial'],separate=separate),
              code=w.pipeline._implementation(*CODE))
    return spec,groups

def histories(name,cat,ledger,links):
    c=ledger['coverage']
    if (links['days']!=c['days'] or links['orders']!=c['plans'] or links['prior34']!=c['prior34'] or
        not 0<=links['prior34']<=c['days']<=links['forward'] or 4*c['days']!=c['plans']):
        raise ValueError('Wrong issuer count, qualification or order coverage')
    # The ETF history check uses a single stock-day denominator. Here both counts
    # are independently certified against the dated index before any comparison.
    source=dict(ledger,coverage=dict(c,days=links['forward']))
    for row in grid_history(name,cat,source,links):
        yield dict(row,evaluation_days=c['days'],teacher_only=links['forward']-c['days'])


grid_history=grid.histories


def label(name):
    return (name[len(view.HOLD):]+' 成分股') if name.startswith(view.HOLD) else prior.NAMES.get(name,name)


def compare(rows,name):
    output=[]
    for row in rows:
        if row['sector']!=name:
            continue
        def pair(prefix,scale=1.):
            keys=('fill_vs_now','fill_vs_wait10') if scale==100. else ('vs_now_bp','vs_wait10_bp')
            return ' / '.join(prior.display(row[prefix+k],2,scale,True) for k in keys)
        output.append(f"| {label(name)} | {row['direction']} | {int(row['days']):,} | {int(row['orders']):,} | "
            f"{pair('')} | {pair('stress_')} | {pair('',100.)} | {pair('stress_',100.)} | {row['conclusion']} |")
    if len(output)!=2:
        raise ValueError('Missing paired evidence')
    return output


def write_md(folder,spec,data,summary):
    e=spec['input']['separate']
    index=Path(os.path.relpath(w.path('results','cards',e['cards']),folder)).as_posix().replace(' ','%20')
    coverage={row['sector']:row for row in data['coverage']}
    forward=spec['input']['links']
    lines=['# T4 · 行业与细分 ETF 成分股的订单执行','',
        f"独立个股评估覆盖 {e['tickers']:,} 只股票、{e['stock_days']:,} 个股票日、{e['plans']:,} 笔买卖计划。"
        f"另有 {len(coverage)} 组独立建模，每组复跑 15 类方法。共 {summary['nonempty']} 项有拟合，"
        f"{summary['empty']} 项没有拟合。{summary['terminal']} 组在末次双轮训练中保存了参数。",'',
        '行业与细分组的结论按买入和卖出分别统计。'
        +'，'.join(k+' '+str(n)+' 项' for k,n in summary['decisions'].items())+'。'
        '同一股票可以属于多只 ETF，不能累加各组计划数来推算独立订单数。科技母行业和九个科技细分组、ETF 本身均另行评价。','',
        '## 单只股票','',
        f"独立个股训练覆盖 {e['forward']:,} 个折外股票日，其中 {e['forward']-e['stock_days']:,} 个排名在 151 至 200 的股票日仅供训练和教师模型使用。"
        '按决策时已知的排名和时间筛选，前 150 名进入订单评估。'
        '个股固定方法的结果用于归因，不能代替分组自适应方法通过门槛的证据。'
        f"可查阅原始版本的[买卖明细]({index}/issuers.csv)、[策略对照]({index}/policy.csv)和[年度分解]({index}/years.csv)。",'',
        '## 两种基准的同单对照','',
        '每格依次对照立即执行和再等十分钟。成本节省用基点，成交率变化用百分点，正值有利于模型。'
        '只纳入三种策略均有正常和压力成交证据的同一笔指令。明确零成交和缺失证据分开处理。'
        '先按日内平均，再给每个有配对证据的交易日相同权重。','']
    for hold,heading in ((False,'其他十个行业'),(True,'27 只细分 ETF 各自的成分股')):
        lines+=['### '+heading,'','| 股票组 | 方向 | 配对日 | 订单 | 正常节省 | 压力节省 | 正常成交差 | 压力成交差 | 开发段判定 |',
                '|---|---|---:|---:|---:|---:|---:|---:|---|']
        for n in coverage:
            if n.startswith(view.HOLD)==hold:
                lines+=compare(data['decisions'],n)
        lines+=['']
    lines+=['## 训练与评估覆盖','',
        '| 股票组 | 有拟合的方法 | 折外股票日 | 进入评估 | 有完整日频输入 | 买卖计划 | 末次双轮拟合有参数 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for name,x in coverage.items():
        lines.append(f"| {label(name)} | {x['nonempty']} / 15 | {forward[name]['forward']:,} | {x['days']:,} | "
            f"{x['prior34']:,} | {x['plans']:,} | {'有' if x['terminal_parameters'] else '无'} |")
    lines+=['','## 解释与限制','',
        '证券、方向和数量已给定。每份计划为 10 股或 1,000 股。美东 09:59 开始每分钟决定执行或等待，正常情形最早 10:00 尝试成交，压力情形最早 10:01。'
        '每折只用当时可得的信息和已经成熟的标签，模型与局部特征按前序开发证据选择。无模型时保留已登记的回退规则。','',
        '每个方向至少需要 60 个配对交易日和 200 笔订单。两种情形对两项基准的成本节省都需达到 1 基点，成交率最多下降 0.5 个百分点。'
        '在本表所有满足样本要求的方向、场景、基准和指标间，以 5 个交易日为块重抽样 400 次，95% 同时区间下界也过线才记为通过。','',
        '这些结果来自已暴露的 2026 年前开发段。未读取 2026 年测试期，未下单，未验证资金容量。','',
        '[各方法拟合](families.csv) · [覆盖](coverage.csv) · [判定](decisions.csv) · [同时区间](primary.csv) · [订单大小](sizes.csv)',
        '[执行与回退](execution.csv) · [方法对照](methods.csv) · [末次选择](terminal.csv) · [双轮拟合](end_models.csv)']
    (folder/'opening.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def build(folder,key,spec,groups,meter):
    def render(tmp,mode,data,summary):
        if mode!='stocks':
            raise ValueError('Unexpected subject')
        write_md(tmp,spec,data,summary)
    emit=w.emit
    def progress(event,**fields):
        emit('verified_equity' if event=='verified_etf' else event,**fields)
    with temporary(grid,'histories',histories),temporary(grid,'write_md',render),temporary(w,'emit',progress):
        grid.build(folder,key,spec,groups,meter)


def execute(keys,verify=False):
    meter=JobMeter()
    spec,groups=configure(keys)
    parent=next(iter(groups.values()))[0].fits['context']
    with study.track(w.scope(),'evaluation',spec,planned_fit=parent,weight=.5) as trial,threadpool_limits(limits=1):
        out=w.path('analysis','reports',trial.key)
        w.emit('equity_review',attempt=trial.attempt,report=trial.key,count=len(groups))
        with single_writer(w.path('training','locks',trial.key,'analysis')):
            if verify and not out.is_dir():
                raise ValueError('Missing report')
            made=storage.publish(out,lambda tmp:build(tmp,trial.key,spec,groups,meter))
            doc=w.verify(out,trial.key)
        if doc['clock']!=clock.POLICY or doc['links']!=spec['input']['links']:
            raise ValueError('Mismatched coverage sources')
        checked=set()
        for row in prior.verified_rows(out,'coverage.csv'):
            name=row['sector']
            cat,score,_,_=groups[name]
            if (name in checked or storage.file_hash(stats.folder(score,name)/'manifest.json')!=row['score_sha256'] or
                storage.file_hash(grid.book.where(cat,name)/'manifest.json')!=row['ledger_sha256']):
                raise ValueError('Duplicate or replaced settlement or score')
            checked.add(name)
        if (checked!=set(groups) or doc['summary']['methods']!=555 or sum(doc['summary']['decisions'].values())!=74):
            raise ValueError('Incomplete equity evidence')
        trial.result=dict(report=trial.key,summary=doc['summary'],separate=spec['input']['separate']['cards'],
            resources=w.guard(meter),new_fits=0,new_bytes=storage.tree_bytes(out) if made else 0)
        w.emit('equity_results',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('keys',nargs=4)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    execute(args.keys,args.verify)
