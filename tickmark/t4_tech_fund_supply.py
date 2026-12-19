"""Single pass over verified ETF path blocks. Compare the fund itself with its historical stock coverage."""
from argparse import ArgumentParser
from collections import OrderedDict
import csv
import numpy as np
from . import (storage,study,t4_wide as w,t4_wide_book as book,t4_wide_bank as bank,
               t4_tech_clock as clock,t4_tech_etf_path as funds,t4_tech_blocks as blocks,
               t4_tech_views as view,t4_tech_inputs as groups)
from . import t4_tech_time_rules as rules
from .resources import JobMeter
from .t4_sector import single_writer

RULE=dict(target='T4',stage='fund and distinct held-stock membership, joint comparator evidence at open+30',
          cutoff_exclusive=w.END,opening=clock.POLICY,starts=[0,10],sides=w.SIDES,shares=w.SHARES,
          scope='pre-2026 exposed development. Both benchmark starts in both scenarios require finite cost and observed fill, including zero. No model output or selection.',
          unit='ETF-day and original held security-day kept separate; comparator support is only an upper bound.',
          eligibility=bank.FIRST)
CODE=('t4_tech_fund_supply','t4_tech_etf_path','t4_tech_inputs','t4_tech_views','t4_tech_blocks',
      't4_tech_time_rules','t4_tech_clock','t4_wide_book','t4_wide_bank')


def support(paths):
    """Return days by size by side by benchmark by scenario. Missing never denotes zero."""
    n=len(paths)
    if bank.WIDTH!=clock.width(390) or paths.shape!=(n,2,2,2,bank.WIDTH,2) or not n:
        raise ValueError('Wrong number of actions or scenarios')
    actions=np.broadcast_to(np.array(RULE['starts'],dtype=np.int16),(4*n,2))
    plan,minute,raw,index=book.lookup(actions,paths.reshape(4*n,2,bank.WIDTH,2))
    if (np.any(index<0) or np.any(plan[index]!=np.arange(4*n)[:,None]) or not np.array_equal(minute[index],actions)):
        raise ValueError('Baseline time or order mixup')
    v=raw[index].reshape(n,2,2,2,2,2)
    return np.isfinite(v).all(axis=-1)&(v[...,1]>=0)


def summarize(sym,admit,idx,verified):
    n=int(admit.sum())
    joint=np.all(verified,axis=(-1,-2))
    if not n or n!=len(joint):
        raise ValueError('Misaligned fund cohort')
    full=idx['has_daily'][admit]
    rows=[]
    for i,size in enumerate(w.SHARES):
        for j,side in enumerate(w.SIDES):
            proof=verified[:,i,j]
            keep=joint[:,i,j]
            rows.append(dict(symbol=sym,shares=size,side=side,orders=n,immediate=int(proof[:,0].all(1).sum()),
                    delay10=int(proof[:,1].all(1).sum()),normal=int(proof[:,:,0].all(1).sum()),
                    stress=int(proof[:,:,1].all(1).sum()),both=int(keep.sum()),missing=n-int(keep.sum()),
                    both34=int((full&keep).sum())))
    return rows


def collect(ref,key,info,meter):
    original=np.load(view.index_location(key)/'order.npy',mmap_mode='r',allow_pickle=False)
    if original.dtype!=view.SCHEMA or np.any(original['which']!=2) or len(original)!=info['rows']:
        raise ValueError('Wrong ETF index')
    day0=next(i for i,d in enumerate(ref.days) if d[:7]>=ref.months[0])+bank.FIRST
    ok=(original['day']>=day0)&(original['rank']==1)
    status=np.zeros((len(original),2,2,2,2),dtype=bool)
    seen=np.zeros(len(original),bool)
    for m,month in enumerate(ref.months):
        w.guard(meter)
        where=np.flatnonzero(original['month']==m)
        folder,receipt=view.shard(ref,2,m,True)
        if len(where)!=receipt['coverage'].get('days',0):
            raise ValueError('Missing ETF trading day')
        if not len(where):
            continue
        with np.load(folder/'index.npz',allow_pickle=False) as data:
            offset=data['offset']
            if (not np.array_equal(data['row'],original['row'][where]) or
                not np.array_equal(data['original_sector'],original['sector'][where]) or
                not np.array_equal(np.arange(len(where)),original['pos'][where])):
                raise ValueError('Wrong monthly ETF order')
        dtype=blocks.dtype_of(storage.read(folder/'layout.json'))
        positions=np.flatnonzero(ok[where])
        with (folder/'grid.bin').open('rb') as f:
            for a in range(0,len(positions),64):
                pos=positions[a:a+64]
                take=where[pos]
                data=view.read_grid(f,dtype,offset,pos,OrderedDict(),m,budget=dtype.itemsize)
                status[take]=support(data['paths'])
                seen[take]=True
                del data
    if not np.array_equal(ok,seen):
        raise ValueError('Lost a benchmark block')
    return original,ok,status


def build(tmp,identity,key,ref,info,theme_book,stock,origin,prior,meter):
    with rules.activate():
        idx,ok,proof=collect(ref,key,info,meter)
    rows=[]
    sizes=[]
    for theme in groups.THEMES:
        for sym in theme_book[theme]:
            label=view.ETF+sym
            take=ok&(idx['sector']==label)
            b=info['coverage'][label]
            a=stock[view.HOLD+sym]
            if int(take.sum())!=b['score'] or int(idx['has_daily'][take].sum())!=b['prior34']:
                raise ValueError('Wrong fund counts')
            records=summarize(sym,take,idx,proof[take])
            sizes.extend(records)
            rows.append(dict(theme=theme,title=groups.LABELS[theme],symbol=sym,train_days=b['days'],
                first=ref.days[idx['day'][take][0]],last=ref.days[idx['day'][take][-1]],
                days=b['score'],prior34=b['prior34'],plans=b['plans'],joint=sum(x['both'] for x in records),
                joint34=sum(x['both34'] for x in records),stocks=int(a['n_assets']),stock_days=int(a['score_days']),
                stock34=int(a['prior34']),stock_plans=int(a['plans'])))
    total={k:sum(x[k] for x in rows) for k in ('days','prior34','plans','joint','joint34')}
    if (len(rows)!=27 or len({x['symbol'] for x in rows})!=27 or total['plans']!=4*int(ok.sum())
        or any(x['joint34']>x['joint'] or x['joint']>x['plans'] for x in rows)):
        raise ValueError('Missing or repeated fund')
    book.csvfile(tmp/'funds.csv',rows)
    book.csvfile(tmp/'benchmarks.csv',sizes)
    c=info['total']
    lines=['# T4 细分 ETF 本身与当时的成分股','',
      f"27 只 ETF 各用自己的行情，合计 {c['roster']:,} 个候选基金交易日。"
      f"其中 {c['absent']:,} 个没有可用行情，{c['not_at_first']:,} 个首判时缺少已发布的行情。"
      f"保留 {c['days']:,} 个训练交易日，预热后有 {total['days']:,} 个可评价日。",'',
      f"有 {total['prior34']:,} 个可评价日具备 34 列输入，占 {total['prior34']/total['days']:.2%}。"
      f"分买卖和 10 股、1,000 股共有 {total['plans']:,} 笔基金订单。"
      f"其中 {total['joint']:,} 笔有两项基准的完整证据，占 {total['joint']/total['plans']:.2%}，"
      f"同时有 34 列输入的为 {total['joint34']:,} 笔。",'',
      '两项基准分别在美东 09:59 和 10:09 启动。两者在正常和压力情形下都必须有成本和成交比例记录，明确的零成交也保留。'
      '模型自身也需要有执行证据，所以可比上限通常高于最终配对数。这里只核对可用性，不按结果选择方法。','',
      '右侧持股列指该基金当时持有且进入候选范围的股票。各基金之间允许重叠，不将持股数相加。'
      '每个日数都以预热后的证券交易日为单位。基金本身与持股池的买卖分别建模。','',
      '| 主题 | ETF | 基金日 | 完整 34 列 | 基金订单 | 可比上限 | 成分股数 | 成分股日 | 完整 34 列股日 |',
      '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['title']} | {r['symbol']} | {r['days']:,} | {r['prior34']:,} | {r['plans']:,} | "
                     f"{r['joint']:,} | {r['stocks']} | {r['stock_days']:,} | {r['stock34']:,} |")
    if prior:
        lines+=['',f"补充源 {prior['month']} 的分区无法排除边界外观测，本轮未读这些观测，也没有用未来价格补齐。"]
    lines+=['','仅用早于 2026 年的已暴露开发期。未读测试观测，未评估账户、资金门槛或收益，当前无建议使用金额。','',
           '[按基金、区间与持股池](funds.csv) · [按方向、股数及基准](benchmarks.csv) · '
           f'[股票及特征覆盖详情](../{origin}/coverage.md)']
    (tmp/'funds.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    w.seal(tmp,identity,clock=clock.POLICY,funds=key,stocks=origin,summary=total)


def execute(key,origin):
    if any(len(i)!=64 or set(i)-set('0123456789abcdef') for i in (key,origin)):
        raise ValueError('Expected two verified identifiers')
    ref,info,binding=funds.reference(key)
    _,old=groups.verify(binding)
    themes=old['input']['funds']
    if (sorted(s for names in themes.values() for s in names)!=list(info['symbols']) or
        set(themes)!=set(groups.THEMES) or max(ref.days)>=w.END or ref.first_minute!=clock.FIRST):
        raise ValueError('Different fund universe or cutoff')
    folder=w.path('analysis','reports',origin)
    record=w.verify(folder,origin)
    source=view.index_location(record['stock'])
    stock_meta=w.verify(source,record['stock'])
    if record['clock']!=clock.POLICY or storage.read(source/'spec.json')['input']['binding']!=binding:
        raise ValueError('Different member cohort')
    with (folder/'coverage.csv').open(encoding='utf-8-sig') as h:
        held={r['subject']:r for r in csv.DictReader(h) if r['kind']=='holdings'}
    if set(held)!={view.HOLD+s for s in info['symbols']}:
        raise ValueError('Missing stock group')
    for k,r in held.items():
        c=stock_meta['coverage'][k]
        if any(int(r[a])!=c[b] for a,b in [('score_days','score'),('train_days','days'),('plans','plans'),('prior34','prior34')]):
            raise ValueError('Change to held stocks')
    prior=storage.read(view.index_location(key)/'spec.json')['input']['excluded']
    spec=dict(protocol=RULE,input=dict(index=key,stock=origin,binding=binding,calendar=info['months'],
        components=record['files'],members=stock_meta['files']['order.npy']),code=w.pipeline._implementation(*CODE))
    meter=JobMeter()
    with study.track(w.scope(),'fit',spec) as trial,single_writer(w.path('training','locks',key,'joint-supply')):
        dest=w.path('analysis','reports',trial.key)
        made=storage.publish(dest,lambda tmp:build(tmp,trial.key,key,ref,info,themes,held,origin,prior,meter))
        receipt=w.verify(dest,trial.key)
        trial.result=dict(report=trial.key,summary=receipt['summary'],new_fits=0,
            new_bytes=storage.tree_bytes(dest) if made else 0,resources=w.guard(meter))
        w.emit('etf_support',attempt=trial.attempt,**trial.result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('index')
    p.add_argument('stocks')
    a=p.parse_args()
    execute(a.index,a.stocks)
