"""Chinese research report from the signed paired comparison and accounting audit."""
import argparse
import csv
from . import storage,t6_bar_verify as audit
from .t6_bar_protocol import (END,require,check,seal,root,modules,EXIT,ENTRY,RESET,FEES,HORIZONS,WATCH)

LABELS=dict(hold="继续持有",fixed5="固定低开 5%",ewma2="两倍近期波动",legacy5q10="历史五日下行 Q10",
            now="立即买入",wait10="等 10 分钟",wait30="等 30 分钟",skip_high="异常高开当天放弃",
            immediate="立即恢复资格",wait1="等 1 日",wait3="等 3 日",wait5="等 5 日",
            vol="个股波动回落",risk="五日风险下降",joint="个股、行业、大盘共同恢复")
TASKS=dict(stop="止损",legacy="历史五日线对照",buy="全部买单",high="模型判定高开",core="恢复资格",joint="恢复资格共同样本")


def label(k,group):
    if k=="model":
        return "模型止损 S" if group in ("stop","legacy") else "模型 U、H"
    if k=="history":
        return "历史隔夜 Q05" if group in ("stop","legacy") else "历史 Q95、Q90"
    return LABELS[k]


def number(v,precision=2):
    return "—" if v is None else f"{v:,.{precision}f}"


def pp(v,precision=2):
    return "—" if v is None else f"{v*100:.{precision}f}%"


def bounds(pair):
    return "—" if pair is None else "［"+"，".join(number(z) for z in pair)+"］"


def cases(s):
    for h in HORIZONS:
        for f in FEES:
            yield "stop",h,f,EXIT[:5],s["stop"][str(h)]["fees"][str(f)]
        yield "legacy",h,5,EXIT,s["stop"][str(h)]["legacy"]
    for f in FEES:
        yield "buy",1,f,ENTRY,s["buy"]["fees"][str(f)]
        yield "high",1,f,ENTRY,s["buy"]["on_model_hits"][str(f)]
    for cohort,arms in (("core",RESET[:6]),("joint",RESET)):
        for h in (*HORIZONS,WATCH):
            for f in FEES:
                yield cohort,h,f,arms,s["reset"]["horizons"][str(h)][cohort][str(f)]


def exports(tmp,results):
    h=["实验","分段","期限(交易日)","单边费用bp","策略","对照","样本","股票","日期","指标",
       "均值bp","尾部损失bp","平均改善bp","平均改善下界","平均改善上界","尾部改善bp","尾部改善下界",
       "尾部改善上界","止损率","买入完成率","重新入场率","再次卖出率","平均离场日"]
    tags=dict(full_day="全天完整",as_traded="日线未复权标记",base_stream="基础分钟流",
              aligned_close="分钟换算收盘与日收盘相差不超过 1%")
    def row(task,part,days,f,method,sub):
        m=sub["arms"][method]
        ref=sub["reference"]
        c=m["comparisons"][ref]
        ci=c.get("ci",{}).get("10") or [None,None]
        tail=c.get("tail_ci") or [None,None]
        buying=task in ("buy","high")
        return [TASKS[task],tags.get(part,part),days,f,label(method,task),label(ref,task),sub["rows"],
                sub["assets"],sub["dates"],"买入成本" if buying else "净损益",
                (-1 if buying else 1)*m["value"],m["es"],m["gain"],*ci,m["tail_gain"],*tail,
                *[m.get(k) for k in ("trigger","completion","reentered","repeat","days_out")]]
    written={}
    for file,split in (("comparison.csv",False),("by_year_and_source.csv",True)):
        n=0
        with (tmp/file).open("w",encoding="utf-8-sig",newline="") as out:
            w=csv.writer(out)
            w.writerow(h)
            for task,days,f,models,all_scores in cases(results):
                if not all_scores:
                    continue
                parts=all_scores.get("split",{}) if split else {"全部":all_scores}
                for part,sub in parts.items():
                    if sub:
                        for model in models:
                            w.writerow(row(task,part,days,f,model,sub))
                            n+=1
        written[file]=n
    return written


def link(title,dest):
    require(dest.exists(),"Unresolved report reference")
    return "["+title+"](<"+dest.as_posix()+">)"


def render(spec,s,rec):
    audit_dir=root("results","audit",spec)
    detail=root("results","evaluation",rec["spec"]["result"])
    key=s["spec"]["fit_identity"]["key"]
    paths=root("results","paths",key)
    run=root("training","runs",key)
    base=storage.read(run/"design/spec.json")
    res=storage.read(paths/"complete/receipt.json")
    pilot=storage.read(run/"measurement/profile.json")
    stop=s["stop"];buy=s["buy"];reset=s["reset"]
    primary=stop["5"]["fees"]["5"]
    opening=buy["fees"]["5"]
    high=buy["on_model_hits"]["5"]
    recovery=reset["horizons"][str(WATCH)]
    broad=recovery["core"]["5"];joint=recovery["joint"]["5"]
    hc=buy["trade_cases"]["model"]
    a=primary["arms"]
    rr=broad["arms"]
    out=[]
    def say(*lines):
        out.extend([*lines,""])
    def table(head,rows):
        def fmt(row):
            require(len(row)==len(head),"Bad report row")
            return "| "+" | ".join(map(str,row))+" |"
        say(fmt(head),fmt(["---"]*len(head)),*[fmt(row) for row in rows])
    def delta(q,arm,ref=None):
        z=q["arms"][arm]["comparisons"][ref or q["reference"]]
        return (number(z["gain"]),bounds(z.get("ci",{}).get("10")),number(z["tail_gain"]),bounds(z.get("tail_ci")))
    def entry(n):
        return a[n]["es"]/10000.
    def outcome(kind,q,keys):
        cost=kind in ("high","buy")
        rate="completion" if cost else ("trigger" if kind=="stop" else "reentered")
        header=["策略","平均成本" if cost else "平均净损益","尾部损失",
                "买入率" if cost else ("触发率" if kind=="stop" else "重入率"),
                "平均改善","95% 区间","尾部改善","95% 区间"]
        rows=[]
        for name in keys:
            z=q["arms"][name]
            rows.append([label(name,kind),number(z["value"]*(-1 if cost else 1)),number(z["es"]),
                         pp(z.get(rate)),*delta(q,name)])
        table(header,rows)
    say("# T6 止损、高开保护与熔断恢复实验",
        "开发历史模拟 · 2018–2025 折外预测 · 每次一股 · 主比较单边 5 个基点",
        f"**止损**　持有至第五个收盘时，最差 5% 情况的平均损失为 {pp(entry('hold'))}。模型止损后为 {pp(entry('model'))}，个股历史隔夜分位线为 {pp(entry('history'))}。",
        f"**买入**　共 {high['rows']:,} 笔，未成交 {hc['unfilled']:,} 笔。平均成本差（等待减直接买入）为 {number(-high['arms']['model']['gain'])} 个基点。",
        f"**再入场**　共 {broad['rows']:,} 笔，尾部改善为 {number(rr['vol']['tail_gain']/100)} 个百分点。重新入场 {rr['vol']['reentered_count']} 笔。",
        "仅用于已暴露的开发期比较，不能作为独立测试或实盘证据。",
        "[三项实验与费用明细](comparison.csv) · [分年度和来源检查](by_year_and_source.csv) · "+
        link("逐行机会表",detail/"opportunities.parquet")+" · "+link("重新入场轨迹",detail/"reentry.parquet"))
    say("## 怎么读这些数字",
        "除百分数与行数外，表内金额统一用基点表示，100 个基点为 1 个百分点。先对同日证券等权，再对有样本的交易日等权。命中笔数和未成交笔数是原始计数，表内比例使用日期权重。",
        "平均改善和尾部改善为正表示优于对照。尾部损失取净损益最低 5% 的平均损失，买单则取成本最高 5% 的平均成本。尾部改善为对照的尾部损失减去候选的尾部损失。按交易日历进行 2,000 次配对循环分块抽样，主块长 10 日，区间为 95%。5 日和 20 日的平均改善区间、五个起始相位保留在完整评分中。",
        "各实验在相同股票和日期配对。不同样本或持有期的金额不能直接相减。年度、来源与策略对照较多，未做多重检验校正。结果仅衡量一股模拟，未计算资金限制、利息、税后账户及复利。")
    say("## 一、持仓的隔夜止损",
        f"主表有 {primary['rows']:,} 个股票日，覆盖 {primary['assets']} 只股票、{primary['dates']} 个日期。各方案从前收持有一股，以第五个交易日收盘为共同终点。止损只观察次日开盘，开盘价等于或低于 S 时在下一分钟开价卖出，之后持有现金。未触发的样本继续持有。对照为全程持有。",
        "简单线分别为低开 5%、20 日收盘收益指数加权均方根的两倍（衰减 0.94）和过去 120 个交易日内个股隔夜跳空的历史 Q05。模型使用已冻结的共享 D 的 S 线，含原登记的无效下尾回退。")
    outcome("stop",primary,EXIT[:5])
    table(["终点","共同股票日","模型实际触发","相对持有平均改善","尾部改善"],
          [[h,stop[str(h)]["population"]["rows"],stop[str(h)]["trade_cases"]["model"]["count"],
            number(z["gain"]),number(z["tail_gain"])] for h in HORIZONS
           for z in [stop[str(h)]["fees"]["5"]["arms"]["model"]]])
    c=stop["5"]["trade_cases"]["model"]
    d=delta(primary,"model","history")
    older=stop["5"]["legacy"]
    item=older["arms"]["legacy5q10"]
    say(f"在模型实际触发的 {c['count']:,} 个案例中，开盘平均越过止损线 {number(c['gap_over_line_bp'])} 个基点。相对一直持有，避免继续下跌贡献 {number(c['saved_fall'])} 个基点，错过反弹及卖出费用造成 {number(c['missed_rebound'])} 个基点的负贡献，合计 {number(c['gain'])} 个基点。判断依据为计费后的终值差。",
        f"直接比较模型 S 与个股历史 Q05，平均改善 {d[0]} 个基点，区间 {d[1]}。尾部改善 {d[2]} 个基点，区间 {d[3]}。",
        f"另按项目契约对照历史五日下行 Q10，使用该价位检查隔夜开盘。使用最近 60 个已成熟的五日最低价窗口，至少 20 个有效。{older['rows']:,} 个匹配样本的平均净损益为 {number(item['value'])}，尾部损失为 {number(item['es'])}。")
    say("## 二、待买单的高开保护",
        f"每天为每只股票建立一股标准买单。{opening['rows']:,} 笔有完整分钟行情，涉及 {opening['assets']} 只股票。开盘严格超过 U 才暂停，之后挂 H 上限，当日首个不高于 H 的允许分钟开价视为成交。分钟内的最低价触及上限无法单独确认买入。普通买单在开盘后第一分钟结束后的开价买入，等待策略在这一时刻后另等 10 或 30 分钟。异常时当日放弃使用与模型一致的 U。",
        "成本按相对于立即买入的首个可用价格计算，实际成交按成交价加费用，没买到用当日收盘价计算机会成本。没买到后下跌可带来负成本。立即买入的成本始终为该笔手续费。")
    outcome("buy",opening,ENTRY)
    say(f"### 只看模型 U 线触发的 {high['rows']:,} 笔高开订单",
        "按同一组高开事件再比较全部策略。此处只对有高开事件的日期等权，且同日分母缩小，所以平均改善可能与全体买单方向不同。")
    outcome("high",high,ENTRY)
    say(f"等待回落实际买到 {hc['count']-hc['unfilled']} 笔，成交时点中位数为开盘后 {number(hc['median_fill_minute'],0)} 分钟。按所有高开案例分摊，未成交后继续上涨产生 {number(hc['lost_rally_bp'])} 个基点的机会损失，随后下跌节省 {number(hc['avoided_loss_bp'])} 个基点。")

    say("## 三、熔断解除与重新入场",
        f"从 {reset['raw_hits']:,} 次模型触线出发，每股按时间取第一个事件并锁定到之后第 10 个交易日。锁定在检查后续行情完整度之前完成。得到 {reset['after_lock']:,} 个不重叠事件，{reset['all_days']:,} 个具备相应决策序列，{reset['clean']:,} 个有连续日线及可比股价单位。最终 {broad['rows']:,} 个具备入场与退出时点所需的首两根分钟线，覆盖 {broad['assets']} 只股票。",
        "触发后卖出一股，收盘判断能否恢复资格，最早下一交易日模拟重新买入一股。固定观察期会跳过指定数量的完整后续交易日。未持有时遇到新触发会取消冲突买单、重新计时，持有时遇到新触发则再次卖出。每次卖出和买入均收费。此处用一股新单模拟恢复资格后的选择，隔离了高开规则的影响。真实重新入场仍由 T7 另行评估。",
        "个股波动回落要求 20 日收益波动回到最近一次触发前的水平。风险下降要求共享 P 的五日急跌预测低于触发当天收盘的预测，用它作为止损后再次下跌的滚动风险代理。共同恢复还要求可核验的同一行业和 SPY 的隔夜波动均回到触发前水平。行业不可核验时不得自动解除。",
        "以下是触发后第 10 个交易日的结果。均计入首次低开及止损损失，以触发前收为分母。对照为立即恢复资格。")
    outcome("core",broad,RESET[:6])
    table(["规则","重入案例数","重入后再次卖出","重入日中位数","平均空仓日","避免损失贡献","错过收益贡献"],
          [[label(k,"core"),v["reentered_count"],v["repeat_count"],number(v["median_entry"],0),
            number(v["days_out"]),number(v["avoided_bp"]),number(v["missed_bp"])]
           for k in RESET[:6] for v in [rr[k]]])
    say("两种贡献分别是相对立即恢复的路径净差额的正部及负部绝对值，已计入重复买卖和费用。重入后再次卖出按案例去重。未重入也计入分母，持仓天数减少会降低再触发机会。",
        f"在同一批事件中，全程持有的平均净损益为 {number(broad['no_stop'])} 个基点，卖出后不再买入为 {number(broad['no_reentry'])} 个基点。波动回落规则为 {number(rr['vol']['value'])} 个基点。")
    if joint:
        say(f"### 七种规则都能比较的 {joint['rows']:,} 个案例",
            f"仅保留整个观察窗口均有同一行业与大盘风险数据的案例，覆盖 {joint['assets']} 只股票。这个条件只用于事后对齐，不进入当天的恢复决定。联合规则与其他规则必须在这一小表内比较。")
        outcome("joint",joint,RESET)
        jv=joint["arms"]["joint"]
        say(f"共同样本中有 {jv['reentered_count']} 笔重新入场。对照范围为 {broad['rows']} 笔。")
    say("## 四、费用、年份与缺失检验",
        "以下各列均为相对本实验基准的平均改善，正数越大越好。对照依次为继续持有、直接买入和立即恢复资格。")
    table(["单边费率","模型止损","模型高开保护（全体）","模型高开保护（触发）","个股波动恢复","共同恢复（小样本）"],
          [[f,*[number(q["arms"][k]["gain"]) if q else "—" for q,k in
             ((stop["5"]["fees"][str(f)],"model"),(buy["fees"][str(f)],"model"),
              (buy["on_model_hits"][str(f)],"model"),(recovery["core"][str(f)],"vol"),
              (recovery["joint"][str(f)],"joint"))]] for f in FEES])
    def cell(q,part,name):
        x=q["split"].get(part)
        return number(x["arms"][name]["gain"]) if x else "—"
    periods={str(y):str(y) for y in range(2018,2026)}
    periods.update(base_stream="仅基础分钟流",as_traded="日线未复权标记",aligned_close="换算收盘差不超过 1%")
    table(["事件年份或分组","模型止损","模型高开保护（全体）","波动恢复","共同恢复（小样本）"],
          [[name,cell(primary,p,"model"),cell(opening,p,"model"),cell(broad,p,"vol"),
            cell(joint,p,"joint") if joint else "—"] for p,name in periods.items()])
    say("这里只是开发诊断，未根据年份或成绩更换规则。分组明细见 CSV，表内空白表示无可比组或未计算该项区间。",
        "## 五、数据、算法与资源",
        f"原有 {s['rows']:,} 行折外预测中，{s['coverage']['known']['rows']:,} 行具备有效次日跳空，{s['coverage']['minutes']['rows']:,} 行有分钟资料。止损只需开盘两根数据及相应日线终点。高开等待则要求当天完整，避免把缺行情当成没有回落。{s['coverage']['as_traded_and_complete']['rows']:,} 行同时具备未复权日线标记和全天分钟线。",
        "主模型沿用共享 40 特征分位回归 D。五日风险信号沿用共享 32 特征逻辑回归 P。用 NumPy 批量计算止损价，逐日扫描预置上限后首个可以成交的分钟开价，再用持仓状态机跟踪复买、撤回和再次触发。按来源文件归组，先执行最重批次并复用结果，三种费率从同一组交易价格和数量计算。",
        "假设日线开盘在正式开盘时可见、分钟结束后数据即可用，忽略价差、深度及排队，按一股全额成交。把日内分钟开价除以当天首根分钟开价，再乘当日日线开盘价，统一到该股票日线的股价口径。只用已确认连续同单位、无未解决公司行动的区间。首次发布和修订轨迹未逐笔证明，来源目录的历史选源也可能带有事后信息。主分析固定目录内的流优先级，不按获利或全天完整度换源。缺失不补价。")
    meter=res["resources"]
    review=rec["evidence"]
    def mem(v):
        return number(v/1048576,1)+" MiB"
    table(["环节","本次实测"],
          [["先导作业（含日线对齐与索引）",number(pilot["after"]["elapsed_s"])+" 秒"],
           ["先导分钟批次",f"{pilot['n']:,} 行，{number(pilot['seconds'])} 秒"],
           ["后续作业",f"{res['added']} 个新增批次，{res['concurrency']} 个并发读取线程，{number(meter['elapsed_s'])} 秒"],
           ["后续作业峰值工作集 / 峰值提交内存",mem(meter["process_peak_working_set_bytes"])+" / "+mem(meter["job_peak_commit_bytes"])],
           ["后续作业读 / 写计数",mem(meter["io_read_bytes"])+" / "+mem(meter["io_write_bytes"])],
           ["评分 / 复核耗时",number(s["meter"]["elapsed_s"])+" / "+number(rec["resources"]["elapsed_s"])+" 秒"],
           ["紧凑日线 / 成交投影",mem(res["daily_bytes"])+" / "+mem(res["tape_bytes"])],
           ["评分与交易明细",mem(storage.tree_bytes(detail))],
           ["复核",f"{review['raw_spots']} 个原始行情抽查，{review['arm_checks']} 组参数统计，{review['strategy_state_rows']:,} 条策略日状态"]])
    say("## 六、复核入口",
        " · ".join([link("冻结设计",run/"design/spec.json"),link("路径覆盖",paths/"complete/receipt.json"),
                    link("完整评分",detail/"scores.json"),link("核对记录",audit_dir/"review.json")]),
        "机会表中的 row 关联原折外预测。买入分钟偏移从零起算，−1 表示当日未成交，−2 表示资料不完整。重新入场表按首次触发样本和交易日排列，记录持仓、卖出、买入、取消和解除状态。没有稳定行业匹配的联合规则只作数据缺失诊断。")
    fence=chr(96)*3
    say(fence+"powershell",
        "python -B -m tickmark.t6_bar_runner pilot "+base["parent"],
        "python -B -m tickmark.t6_bar_runner run "+base["parent"]+" --workers 2",
        "python -B -m tickmark.t6_bar_score "+key,
        "python -B -m tickmark.t6_bar_verify "+rec["spec"]["result"],
        "python -B -m tickmark.t6_bar_report "+spec,fence)
    return "\n".join(out)


def run(key):
    audit_dir=root("results","audit",key)
    proof=check(audit_dir,key=key)
    rec=storage.read(audit_dir/"review.json")
    stamp,s,manifest=audit.binding(rec["spec"]["result"])
    require(storage.digest(stamp)==storage.digest(rec["spec"])==key and not manifest["formal"],"Unverified report")
    identity=dict(audit=key,receipt=proof["digest"],source=modules("report"))
    rid=storage.digest(identity)
    dest=root("analysis","reports",rid)
    def produce(tmp):
        counts=exports(tmp,s)
        content=render(key,s,rec)
        (tmp/"T6.md").write_text(content,encoding="utf-8")
        seal(tmp,dict(key=rid,identity=identity,rows=counts))
    new=storage.publish(dest,produce)
    receipt=check(dest,key=rid,identity=identity)
    print("report",dest,"new",new,"summary",receipt["fields"]["rows"],flush=True)
    return rid


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audit")
    run(cli.parse_args().audit)
