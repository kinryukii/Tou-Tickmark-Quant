"""Render one Chinese development memo from verified scores. No retraining."""
import argparse
from . import storage
from .t6_a2_plan import (FEATURES, code, keyed, check, require, seal, END)


def fmt(x,digits=2):
    return "—" if x is None else f"{x:,.{digits}f}"


def pct(x):
    return "—" if x is None else fmt(x*100)+"%"


def bracket(values,multiplier=1.,places=3):
    if values is None:
        return "样本不足"
    return "["+", ".join(fmt(v*multiplier,places) for v in values)+"]"


def verdict(comp):
    if not comp or not comp["ci95"]["10"]:
        return "证据不足"
    a,b=comp["ci95"]["10"]
    return "误差下降" if b<0 else ("误差上升" if a>0 else "区间跨零或含零")


def change(value):
    if value is None:
        return "未评分"
    if abs(value)<.005:
        return "持平"
    return ("降低" if value>0 else "增加")+fmt(abs(value))+"%"


def row(cells):
    return "| "+" | ".join(str(c) for c in cells)+" |"


def report(ev,freeze,training,result,score_file):
    v=ev["verification"]
    meta=ev["metadata"]
    m=ev["metrics"]
    base,price=m["baselines"]
    prob=m["probability"]
    q=m["quantiles"]
    fin=v["final"]
    p=meta["coverage"]["P"]
    strength=prob["calibrated"]
    qref=q["P"]
    parts=[]
    add=parts.append
    def table(cols,rows):
        add(row(cols))
        add(row(["---"]*len(cols)))
        for ls in rows:
            add(row(ls))
        add("")
    add("# T6 隔夜风险训练记录")
    add("")
    add("**T6 开发期评价**　按期限列出样本覆盖与模型对照。"
        "评价只来自每折当时尚未参与拟合的日期。全量模型只验收能否重新载入和预测。")
    add("")
    add(f"- 主线的 32 项量价指标覆盖 {p['one']['assets']} 只股票，{p['one']['rows']:,} 条次日样本。"
        f"五日风险有 {p['five']['assets']} 只、{p['five']['rows']:,} 条。")
    add(f"- 次日分位数的 L2 模型相对历史经验分位数，平均损失{change(qref['reduction_pct'])}，"
        f"配对结论为{verdict(qref)}。")
    d=q["D"]
    test=m["pairs"]
    add(f"- P 加上本股隔夜风险及 SPY 后得到 D。相对同一历史基准，D 的平均分位数损失{change(d['reduction_pct'])}，"
        f"配对差值 95% 区间为 {bracket(d['ci95']['10'],1.e4)} bp。"
        f"单独考察大盘信息的增量，D 相对 A 的误差{change(test['q_D-A']['reduction_pct'])}。")
    add(f"- 在相同的 {test['q_C-D']['rows']:,} 个股票日上，加入行业与暴露的 C 相对 D 的误差"
        f"{change(test['q_C-D']['reduction_pct'])}，{verdict(test['q_C-D'])}。"
        f"额外加入共享指标的 G 相对 C 的误差{change(test['q_G-C']['reduction_pct'])}，{verdict(test['q_G-C'])}。")
    add(f"- 校准逻辑回归相对简单概率基准，Brier 误差{change(strength['reduction_pct'])}，"
        f"配对结论为{verdict(strength)}。每日预警前 10% 的事件召回率为 {pct(strength['recall'])}，"
        f"同日等量随机预期为 {pct(strength['uniform'])}。")
    add(f"- 对同一个逻辑模型，校准只改变概率水平，保留当日排名。"
        f"校准后相对校准前的误差{change(test['calibrated-p_P']['reduction_pct'])}。"
        f"单用个股历史频率作风险排名的召回率为 {pct(prob['stock']['recall'])}。")
    add("- 仅用于开发期评估，不能据此推断组合或实盘表现。")
    add("")
    add("## 1　历史样本与数据限制")
    add("")
    add(f"使用 {meta['first']} 至 {meta['last']} 的 {meta['decision_dates']:,} 个交易日、"
        f"{meta['quarters']} 期公开 13F 前 300 名，包含 {meta['eligible']['assets']:,} 个证券标识、"
        f"{meta['eligible']['rows']:,} 个候选股票日。E 有 {meta['empirical']['rows']:,} 个可计算锚点。"
        "所有日期和标签截止于 2026 年之前，按交易日历的常规收盘后五分钟作为日线研究时钟。")
    add("")
    table(["特征组","列","可计算股票日","次日股票数","次日样本","五日股票数","五日样本"],
        [[name,len(FEATURES[name]),fmt(g["predict"]["rows"],0),g["one"]["assets"],fmt(g["one"]["rows"],0),
          g["five"]["assets"],fmt(g["five"]["rows"],0)] for name,g in meta["coverage"].items() if name in FEATURES])
    add("P 使用旧 US TECH A2 的 32 个量价公式。A 加入隔夜波动、收盘波动、下行波动、历史暴跌频率与最差跳空。"
        "B 再加行业。C 加入行业、大盘和分离后的市场及行业暴露。D 是 A 加大盘。F 单用 T3 增强 34 列。"
        "G 在 C 上加入 F，去除重叠的 1、5、20、60 日收益与 20 日波动共五列。各组按自身可用历史训练，增量按相同股票日评分。")
    add("")
    add("成交量均值和成交额均值先按原公式计算，再除以该股过去 120 日对应均值。"
        "其余量价特征沿用原公式。限制同证券、同来源、同报价单位，跨无法确认的分红和拆股重新积累窗口。"
        "历史复权行情无法证明前一晚即时发布，也不能复原当年的 moomoo 前复权快照。"
        f"沿用项目允许的有界日线分区重新登记了 {meta['source_revisions']} 个内容哈希与旧目录不同的文件。")
    add("")
    names=dict(no_whole_session_observation="缺少完整交易日行情",duplicate="重复",identifier_or_source="身份或来源",
               unverified_basis="价格口径未核实",action_coverage="公司行动凭据不足",missing_close="收盘缺失",
               no_contiguous_121_closes="不足 121 个连续可比收盘价",volume_history="成交量历史不足",
               gap_history="隔夜历史不足",volume_denominator="成交量分母无效",ready="合格")
    table(["候选股票日的状态","数量"],[[names[k],fmt(n,0)] for k,n in meta["reasons"].items() if n])
    add("### 每天实际能覆盖多少只")
    add("")
    add("按当年全部交易日计算，缺历史的交易日以零计入。年度去重股数与同一天能预警的数量分别列示。")
    add("")
    table(["年份","交易日","有信号日","超过 50 只的天数","每日中位","单日最多","次日股票数","次日行数","五日股票数","五日行数"],
          [[yr if yr!="all" else "全部",c["sessions"],c["usable"],c["more_than_50"],fmt(c["median"],1),
            c["maximum"],c["one_names"],fmt(c["one_rows"],0),c["five_names"],fmt(c["five_rows"],0)]
           for yr,c in meta["availability"].items()])
    add("## 2　五轮优化与冻结")
    add("")
    add("2015、2016、2017 年各做一次内层向前验证。每次从最早合格日期开始扩展，"
        "剔除到下一折开始仍未成熟的标签。标准化只在训练行估计。日期等权，日内股票等权。"
        "下表各列越小越好。分位数损失的单位是基点，概率误差使用 Brier 分数。")
    add("")
    table(["轮次","分位 λ","逻辑 λ","L1 占比","树深／树数","学习率","最小叶样本","衰减","L2 分位","树分位",
           "校准逻辑","Elastic Net","树概率","EWMA 分位","条件跌幅"],
        [[r["round"],r["penalty"],r["logistic"],r["l1_ratio"],f"{r['depth']}／{r['trees']}",
          r["learning_rate"],r["min_leaf"],r["ewma_decay"]]+[
            fmt(z[k]["loss"]*factor,n) if z[k]["loss"] is not None else "—"
            for k,factor,n in (("linear_q",1e4,4),("tree_q",1e4,4),("logistic",1,7),("elastic",1,7),
                               ("binary",1,7),("ewma",1e4,4),("severity",1e4,4))]
         for item in freeze["rounds"] for r,z in [(item["recipe"],item["metrics"])]])
    tasks=dict(logistic="校准逻辑",elastic="Elastic Net",binary="树概率",linear_q="L2 分位",
               tree_q="树分位",ewma="EWMA",severity="条件跌幅")
    add("冻结轮次为"+"、".join(tasks[k]+f"第 {r['round']} 轮" for k,r in freeze["chosen"].items())+"。"
        "共享特征组沿用 P 的选择。相同的分位数惩罚复用已有权重。"
        f"简单基准选定为 {base} 和 {price}。五轮共用同一内层历史，不能算五份独立证据。")
    add("")
    add("## 3　向前验证")
    add("")
    add(f"2018 年开始每 20 个交易日划一折。共 {v['counts']['outer_folds']} 折，"
        f"{v['nonempty_outer']} 折有 32 项输入。无合格输入的时间段不产生模型预测。"
        f"完整保留 {m['rows']:,} 个预测，其中次日可评分 {m['gap_rows']:,} 个，五日可评分 {m['five_rows']:,} 个。"
        "改善百分比为基准损失减模型损失再除以基准损失，正值较好。区间表示模型减基准的损失差，负值较好。"
        "使用交易日配对、10 日循环分块、2,000 次重采样。5 日、20 日敏感性及五种不重叠起点见评分明细。"
        "多模型探索未作多重比较校正。")
    add("")
    add("### 次日低开与高开")
    add("")
    add("E 为最近 120 日的 Q05、Q90、Q95。L2 和浅层树预测相对 E 的偏移，分位数交叉后升序重排。"
        "每行基准都限制在该行相同的可评分股票日。cascade 为按 C、B、A、E 顺序回退的组合。")
    add("")
    table(["方法","股票日","损失 bp","E 损失 bp","改善 %","差值 95% 区间 bp","Q05 覆盖","Q90 覆盖","Q95 覆盖","重排"],
        [[k,fmt(g["rows"],0),fmt(g["loss"]*1.e4,4),fmt(g["reference"]*1.e4,4),fmt(g["reduction_pct"]),
          bracket(g["ci95"]["10"],1.e4)]+[pct(g["quantiles"][str(t)]["coverage"]) for t in (.05,.9,.95)]
          +[pct(g["crossing_rate"])] for k in ("E","EWMA","P","tree_P","A","B","C","D","cascade","F","G","tree_F","tree_G")
          for g in [q.get(k)] if g])
    add("三线文件中的 S、U、H 为相对昨收的小数偏移。S 对应低开触发，U 对应高开暂缓，H 对应回落解除上限。"
        "价格判断为开盘小于等于 S 触发、严格高于 U 暂缓。解除还需要当时可用的卖一价和数量。"
        "只交付历史比例，绝对可报价线、实际卖出、恢复买入和止损收益均未验证。")
    add("")
    add("按各组可评分样本比较 P 与 D。")
    add("")
    table(["比较","5 日块","10 日块","20 日块","五种不重叠起点的改善率"],
          [[label]+[bracket(g["ci95"][str(k)],1e4) for k in (5,10,20)]+
           [" / ".join(fmt(t["reduction_pct"])+"%" if t else "—" for t in g["phases"])]
           for label,g in (("P 相对 E",q["P"]),("D 相对 E",q["D"]),("D 相对 A",test["q_D-A"]))])
    add("### 五日内至少一次隔夜低开 5%")
    add("")
    add("average 为当时训练历史中按日期等权的发生率。stock 由本股最近 120 日单日发生率换算。"
        "校准只拟合此前已成熟的折外预测截距。风险名单在看到标签之前产生，每天选向上取整的 10%，"
        "相同分数按证券标识排序。固定常数的排序受标识顺序影响，用同日等量随机选择作为排序基准。")
    add("")
    table(["方法","股票日","Brier","改善 %","误差差值 95% 区间","预测均值","实际发生率","前 10% 召回","等量随机"],
        [[k,fmt(g["rows"],0),fmt(g["loss"],7),fmt(g["reduction_pct"]),bracket(g["ci95"]["10"],1,7),
          pct(g["expected"]),pct(g["observed"]),pct(g["recall"]),pct(g["uniform"])]
         for k in ("average","stock","p_P","calibrated","elastic_P","tree_P","p_A","p_B","p_C","p_D",
                   "p_F","p_G","elastic_F","elastic_G","tree_F","tree_G")
         for g in [prob.get(k)] if g])
    add("按实际暴跌的证券和日期去重，单次暴跌可以对应多个提前预警机会。下表仅覆盖至少一个完整五日窗口。")
    add("")
    table(["方法","不同事件","曾预警","事件召回率","预警命中率","按日期加权的召回率减随机 95% 区间，百分点"],
        [[k,g["distinct"]["events"],g["distinct"]["warned"],pct(g["distinct"]["recall"]),pct(g["precision"]),
          bracket(g["recall_minus_uniform_ci"]["10"],100,2)]
          for k in ("stock","p_P","calibrated","elastic_P","tree_P","p_C","p_G") for g in [prob.get(k)] if g])
    add("### 共同覆盖与逐年稳定性")
    add("")
    table(["增量比较","共同股票日","损失改善 %","10 日块判断"],
        [[k,fmt(g["rows"],0),fmt(g["reduction_pct"]),verdict(g)] for k,g in m["pairs"].items() if g])
    add("前缀 q 表示次日分位数，p 表示五日风险。差异同时反映各组可用训练历史和特征集的变化。")
    add("")
    table(["年份","次日行数","P 分位改善 %","D 分位改善 %","树分位改善 %","五日行数","校准逻辑改善 %","树概率改善 %","逻辑召回","随机召回"],
        [[year,fmt(g["q_P"]["rows"],0),fmt(g["q_P"]["reduction_pct"]),fmt(g["q_D"]["reduction_pct"]),fmt(g["q_tree_P"]["reduction_pct"]),
          fmt(g["calibrated"]["rows"],0),fmt(g["calibrated"]["reduction_pct"]),fmt(g["tree_P"]["reduction_pct"]),
          pct(g["calibrated"].get("recall")),pct(g["calibrated"].get("uniform"))] for year,g in m["yearly"].items()
          if g["q_P"] and g["calibrated"]])
    table(["分层","P 次日行数","P 改善 %","D 改善 %","D 损失 bp","D 同样本基准 bp"],
          [[name,fmt(g["q_P"]["rows"],0),fmt(g["q_P"]["reduction_pct"]),fmt(g["q_D"]["reduction_pct"]),
            fmt(g["q_D"]["loss"]*1.e4,3),fmt(g["q_D"]["reference"]*1.e4,3)]
           for k,name in (("before_2025","2018 至 2024"),("exposed_2025","2025 已暴露"),
              ("industry","有行业代理"),("no_industry","无行业代理"),("high_vol","个股跳空波动至少 2%"),
              ("low_vol","个股跳空波动低于 2%"),("market_shock","当日跳空中位数绝对值至少 2%"),
              ("stock_shock","个股与中位数之差绝对值至少 5%"))
           for g in [m["cohorts"][k]] if g["q_D"]])
    add("最后两项使用事后实现值，仅作误差归因。")
    add("")
    add("### 条件跌幅与再次暴跌")
    add("")
    se=m["severity"]
    if se:
        add(f"在实际发生急跌的 {se['rows']:,} 个五日窗口中，预测最大隔夜跌幅的条件 Q50、Q90。"
            f"L2 平均损失相对经验分位数{change(se['reduction_pct'])}，"
            f"差值区间 {bracket(se['ci95']['10'],1e4)} bp。")
        add("")
    if m["recurrence"]:
        add("单股发生 5% 大幅低开后，当天收盘作为观察起点。每股五日观察窗不重叠。"
            "离散时间模型预测再次大幅低开的累计风险，与此前同类观察窗口的发生率比较。")
        add("")
        table(["未来交易日","窗口","复发","预测概率","实际频率","Brier 改善 %","判断"],
            [[k,g["score"]["rows"],g["events"],pct(g["expected"]),pct(g["observed"]),
              fmt(g["score"]["reduction_pct"]),verdict(g["score"])] for k,g in m["recurrence"].items()])
    else:
        add("再次急跌模型未达到预设支持门槛。")
    add("### 解释限制")
    add("")
    add("缺完整行情、分红、换码、退市及缺报价会改变样本构成。连续 121 日要求可能降低分红股和新进名单股票的覆盖。"
        "解读各组结果时需核对共同样本覆盖和缺失原因。"
        "不能由预测误差推断卖出后净值、ES95、错误止损成本或最优买回时间。正式测试仍封存。")
    add("")
    add("## 4　复核入口")
    add("")
    add(f"数值核验。最大分位数原始与对偶目标差为 {v['max_duality_gap']:.3g}，"
        f"上限 2e-6。全量模型使用的最后一个次日预测起点是 {p['one']['last']}，"
        f"五日预测起点是 {p['five']['last']}，成熟日期分别为 {fin['support']['P']['overnight']['mature_through']} "
        f"和 {fin['support']['P']['probability']['mature_through']}。")
    add("")
    add(f"训练计算各单元合计 {v['training_seconds']:.1f} 秒，进程峰值工作集 {v['peak_working_set']/1048576:.1f} MiB。"
        "时间不含外部等待。训练、预测和共享样本的占用分别为 "+
        "、".join(fmt(ev["bytes"][k]/1048576,1)+" MiB" for k in ("training","predictions","projection"))+"。")
    add("")
    panel=keyed("results","panel",ev["panel"])
    for title,path in (("共享样本索引",panel/"index.json"),("冻结参数",training/"frozen/choices.json"),("全量权重",training/"final/weights.json.gz"),
                       ("分折索引",training/"complete/manifest.json"),("逐折预测目录",result),
                       ("完整评分及各分层区间",score_file)):
        add(f"- [{title}](<{path.as_posix()}>)")
    add("")
    add("每个分折的 predictions.npz 中，row 指向共享样本 universe.parquet 的 eligible_row。"
        "按 day 和 asset_id 查询同目录 index.json 的 days、calendar、assets 和 rosters，可还原信号时间、"
        "下一交易日开盘、五日终点、证券标识与 13F 名单。越过截止日的目标保持缺失。"
        "q_ 向量依次为 Q05、Q90、Q95，line_ 依次为 S、U、H 相对昨收的偏移。"
        "未满足特征或训练支持要求的直接预测保留缺失，具体原因由样本状态和每折支持回执提供。")
    add("")
    add(f"训练身份为 `{ev['run']}`。样本身份为 `{ev['panel']}`。")
    return "\n".join(parts)+"\n"


def publish(key):
    folder=keyed("results","evaluation",key)
    check(folder,key=key)
    ev=storage.read(folder/"evaluation.json")
    require(ev["cutoff"]==END and ev["verification"]["passed"],"Not verified development scores")
    run=ev["run"]
    out=keyed("training","runs",run)
    rs=keyed("results","oof",run)
    require(check(out/"frozen")["digest"]==ev["protocol"]["fit_identity"]["freeze"],"Choices changed")
    freeze=storage.read(out/"frozen/choices.json")
    ident=storage.digest(dict(evaluation=key,report=code("t6_a2_report")))
    path=keyed("analysis","evaluation",ident)
    def build(tmp):
        memo=report(ev,freeze,out,rs,folder/"evaluation.json")
        (tmp/"T6.md").write_text(memo,encoding="utf-8")
        seal(tmp,dict(key=ident,evaluation=key,run=run))
    fresh=storage.publish(path,build)
    check(path,key=ident,evaluation=key,run=run)
    print("report",path/"T6.md","new",fresh)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key")
    publish(cli.parse_args().key)
