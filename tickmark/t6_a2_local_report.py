"""Reproducible Chinese analysis for an already verified independent T6 experiment."""
import argparse
from collections import Counter
from contextlib import closing
import json
import sqlite3

from . import storage, t6_a2_local_evaluate as scoring
from .t6_a2_local_plan import path,require,seal,check,deps,END,SCOPE,ROUND
from .t6_a2_local_bank import locations


GROUPS=dict(XLB="原材料",XLC="通信服务",XLE="能源",XLF="金融",XLI="工业",XLK="信息技术",
            XLP="必需消费",XLRE="房地产",XLU="公用事业",XLV="医疗保健",XLY="可选消费",
            ai_and_robotics="AI 与机器人",cloud="云计算",communications="通信技术",cybersecurity="网络安全",
            digital_infrastructure="数字基础设施",gaming="游戏",internet="互联网",semiconductors="半导体",
            software="软件")
ARMS=dict(F1="F1 原量价 32",F2="F2 量价与风险 37",F3="F3 再加 SPY 40",F4="F4 行业与暴露 49",
          F5="F5 增强特征 34",F6="F6 混合 78",F7="F7 细分 47",light="L2 为 0.01",
          recent="近 504 日",elastic="弹性网",tree="浅层 LightGBM",calibrated="截距校准",
          weak="L2 为 0.001",local_rate="组内历史频率")


def link(label,f):
    require(f.exists(),"Missing analysis reference")
    return "["+label+"](<"+f.as_posix()+">)"


def pct(z,n=2):
    return "—" if z is None else f"{100*z:.{n}f}%"


def red(s,n=2):
    return "—" if not s or s["reduction_pct"] is None else f'{s["reduction_pct"]:+.{n}f}%'


def ci(s):
    interval=s.get("ci95",{}).get("10") if s else None
    if not interval:
        return "—"
    return " 至 ".join(f"{z:+.3g}" for z in interval)


def count(s):
    return f'{s["rows"]:,}' if s else "—"


def cost(n):
    return f"{n/(1024**2):.2f}"


def retry_log(rid,first):
    # The existing development register is authoritative. Do not scan other studies.
    uri=(SCOPE/"research_trials.sqlite3").as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True,timeout=15)) as db:
        rows=db.execute("""SELECT id,result FROM attempts WHERE design_id=
                    (SELECT design_id FROM attempts WHERE id=?) AND id>? AND status='completed'
                    ORDER BY id LIMIT 3""",(first,first)).fetchall()
    for k,raw in rows:
        row=json.loads(raw)
        if row.get("key")==rid and all(row["added"][n]==0 for n in ("unit","decision","prediction")):
            require(not row["errors"] and not row["new_fits"],"Incomplete cache replay")
            return k,row
    return None,None


def render(dest,ev,loc,manifest,audit):
    info=storage.read(loc/"index.json")
    run=ev["run"]
    tr,rs=locations(run)
    first=storage.read(tr/"complete/first_run.json")
    profile=storage.read(tr/"measurement/profile.json")
    attempts,again=retry_log(run,first["attempt"])
    v=ev["coverage"]
    lev=ev["levels"]
    cc=ev["control"]
    sector,leaf,stock=[lev[k] for k in scoring.LEVELS]
    a=stock["summary"]
    parsed=storage.read(dest/"units.json")
    stats=audit["by_group"]
    dirs=dict(行业=sector,科技细分=leaf,个股=stock)
    shared=cc["shared"]
    mixed=lev["blend"]
    route=ev["spec"]["fit_identity"]["routing"]
    forecast=path("results","routing",route)
    decisions=path("training","routing",route)
    labels=path("results","verification",ev["spec"]["audit"])
    lines=[]
    def say(*items):
        lines.extend([str(x) for x in items]+[""])
    def table(head,rows):
        def row(vals):
            require(len(vals)==len(head),"Table column mismatch")
            return "| "+" | ".join(str(x) for x in vals)+" |"
        say(row(head),row(["---"]*len(head)),*(row(r) for r in rows))
    say("# T6 分行业、科技细分和个股独立训练",
        f"全池 {v['assets']:,} 个历史证券标识中，{v['stock_units']} 个有合格量价数据，{a['either']} 个至少拟合一个目标，{a['both']} 个两项都可拟合。"
        f" 具备至少 60 个可比日的个股中，隔夜 {a['q']['better60']}/{a['q']['scored60']}、五日 {a['p']['better60']}/{a['p']['scored60']} 优于 D。多组比较有偶然胜出的可能。",
        " · ".join([link("逐股选择表",dest/"stocks.csv"),link("行业与细分表",dest/"groups.csv"),
                     link("历史三线与概率",dest/"lines.csv.gz"),link("逐组评分",dest/"units.json"),
                     link("全量指标",dest/"evaluation.json")]),
        "所有结果均为已观察的历史开发比较，包括 2025 年。没有读取正式测试域。日线代理缺少报价、逐笔到达、真实计划、撤单与成交回放。没有最低可执行资金证据，当前无建议使用金额。")
    say("## 一、哪些数据实际进了模型",
        f"{v['first']} 至 {v['last']} 共 {v['days']:,} 个交易日，按当时公开的 13F 前 300 候选，共 {info['universe']:,} 个股票日。合格输入从 {v['first_active']} 开始，覆盖 {v['dates']:,} 日、{v['rows']:,} 行，占 {pct(v['rows']/info['universe'])}。"
        f"次日标签成熟 {v['one']:,} 行，完整五日标签 {v['five']:,} 行。{v['empty']} 个历史证券标识没有合格输入，仍在逐股表中。末日只有 {v['last_active']} 个合格标识。",
        "以 CUSIP 跟踪股票。代码是最后一次核验的历史别名，只供查表。每只股票使用各自最长的合格历史，无统一向后截短。原量价窗口要求连续 121 次收盘，未解决的拆股、分派、断档不能用陈旧价填补。",
        f"一级行业有 {v['sector_assets']} 个证券、{v['classified']:,} 个股票日，新增 {info['sector']['supplement']} 行来自时点匹配的 T3 单行业证据。科技细分只覆盖获准的 XLK 历史成员，有 {v['theme_assets']} 个证券、{v['theme_rows']:,} 个不重复股票日。按 N-PORT 持仓与 EDGAR 公开时钟逐日确认。未用当前分类回填其他行业或未证明的细分。",
        f"20 交易日滚动更新。外层从 2018 年开始，首个有效日 {v['outer_first']}，共 {v['outer_days']:,} 日、{v['outer_assets']} 个标识、{v['outer']:,} 行。每个时点的缩放、拟合、概率校准和选择均只用该组先前已成熟信息。隔夜标签要等 1 日，五日标签要等 5 日。最后一次拟合截至 2025 年末，未用其训练内表现计分。")
    table(["独立层级","逐一核查","隔夜拟合","五日拟合","两项均有","至少一项","条件幅度","再发概率"],
          [(k,x["units"],x["q"]["trained"],x["p"]["trained"],x["both"],x["either"],x["severity"],x["recovery"])
           for k,h in dirs.items() for x in [h["summary"]]])
    say("基础模型至少要有 60 个成熟决策日。隔夜还须上下尾各 10 日。五日须正负样本各至少 10 个，首次急跌分布在至少 3 个不同日期。只按行数判定会把同一次急跌的多个重叠窗口重复计算。"
        " 条件幅度需至少 250 日、20 个事件窗口和 10 个日期。再发模型须有 100 个非重叠窗口、20 次再发且覆盖 10 个日期。",
        "## 二、同一证券、同一决策日的比较",
        "下表正数表示降损，负数表示损失增加。隔夜用排序后 Q05、Q90、Q95 的平均分位损失，五日用至少一次低开 5% 的 Brier 均方误差。先在同日股票内等权，再按日期等权。每行只与相同观测上的基准比较。不同层覆盖不同，不能据此比较层间绝对风险。",
        "F1 使用用户指定的 32 项量价，对照相同输入的共享 P。F3 使用 40 项，对照共享 D。组内选择的候选各自独立拟合，候选须在以前至少 60 个成熟配对日优于本组 F3。没有证据时沿用本组 F3。")
    matrix=[]
    for k,h in dirs.items():
        s=h["summary"]
        for task,title in scoring.TASKS.items():
            f=h["variants"][task]["F1_vs_pooled_P"]
            m=h["selected"][task]
            matrix.append([k,title,s[task]["scored"],count(m),red(f),red(h["F3"][task]),red(m),ci(m)])
    table(["层级","目标","有评分组","配对行","F1 对 P","F3 对 D","组内选择对 D","所选损失差 95% 区间"],matrix)
    say("区间为候选减基准的原始损失差，负值较好。按交易日历循环分块抽样 2,000 次，主块长 10 日。5 日及 20 日敏感性和五种起始相位在全量指标中。区间未作大规模多重检验校正。细分允许多重归属，同一天同一股票按主题名顺序取首个可用预测汇总。特征比较的参照与该特征始终属于同一主题。")
    table(["全池对照","隔夜行","隔夜损失","对个股经验分位","五日行","五日 Brier","对全池历史频率"],
          [[k,count(h["q"]),f'{h["q"]["loss"]:.7f}',red(h["qE"]),count(h["p"]),f'{h["p"]["loss"]:.7f}',red(h["pAvg"])]
           for k,h in (("共享 P",cc["pooled32"]),("共享 D",shared),("逐股切换",lev["winner"]),("逐股混合",mixed))])
    say(f"共享 D 的三档经验覆盖率为 {'、'.join(pct(shared['q']['quantiles']['quantiles'][k]['coverage']) for k in ('0.05','0.9','0.95'))}。"
        f" 五日预测均值 {pct(shared['p']['predicted'])}，实际频率 {pct(shared['p']['observed'])}。P 对全池历史频率的降损为 {red(cc['pooled32']['pAvg'])}。")
    say("## 三、逐股切换与混合",
        "逐股切换只用此前已经发布并成熟的本股预测。在至少 60 个有效匹配日后，才允许选取历史损失低于 D 且当天仍有相应归属的独立组。混合方案给所选模型 n/(n+120) 的权重，其余给 D。未达条件的行完整保留 D。")
    table(["目标","行业行","细分行","个股行","沿用 D 行","切换对 D","混合对 D","混合仅看变动行"],
          [[title,x["routes"].get("sector",0),x["routes"].get("leaf",0),x["routes"].get("stock",0),x["routes"]["pooled"],
            red(lev["winner"][t],3),red(x,3),red(x["local_only"],3)] for t,title in scoring.TASKS.items() for x in [mixed[t]]])
    say("分配行含尚无对应标签的决策，评分只用已成熟行。逐股表的末日历史规则仅标注末日仍有合格行的股票。组内末次选择只是参数记录，不能当作当日仍有该股票、仍属该行业或可下单的证明。")
    table(["五日预警","按日等权召回","按日等权精确率","同股历史召回","随机同预算","去重命中 / 事件"],
          [[name,pct(h["model"]["recall"]),pct(h["model"]["precision"]),pct(h["stock"]["recall"]),pct(h["uniform"]),
              str(h["model"]["actual"]["warned"])+" / "+str(h["model"]["actual"]["events"])]
           for name,it in (("共享 P",cc["pooled32"]),("共享 D",shared),("逐股切换",lev["winner"]),("逐股混合",mixed))
           for h in [it["alerts"]]])
    say("至少两只可比股票才排名，先取当日风险最高的 10% 并向上取整，再按已成熟结果评分。去重口径按股票和真实冲击日统计，同一次低开被多个窗口预警也只算一次。")
    say("## 四、20 个行业与细分组")
    group_rows=[]
    for key in sorted((k for k in stats if not k.startswith("stock_")),key=lambda k:(k.startswith("leaf_"),k)):
        f=stats[key]["final"]
        g=info["groups"][key]
        tag=key.split("_",1)[1]
        group_rows.append([GROUPS[tag]+(" "+tag if key.startswith("sector_") else ""),g["assets"],g["one_dates"],
                           f["p"]["support"]["shock_dates"],*[(f[t]["chosen"] or {}).get("head","—") for t in ("q","p")],
                           red(parsed[key].get("q_selected")),red(parsed[key].get("p_selected"))])
    table(["组","证券数","隔夜日数","冲击日","隔夜末次","五日末次","隔夜对 D","五日对 D"],group_rows)
    say("比较各组的训练覆盖和相对 D 的差值，并结合样本量解读。")

    say("## 五、算法、速度和五轮比较",
        "每组单独估计标准化参数、系数与校准。分位模型拟合相对个股经验锚点的偏移，采用 L2 正则化分位损失。五日使用正则化逻辑回归，另比较弹性网与浅层树。基础版本用最长合格历史，近两年窗口只作为候选。")
    table(["轮次","主要变化","EWMA 衰减","波动缩放相对经验分位降损"],
          [[r["n"],title,r["decay"],red(cc["ewma"][str(r["decay"])])]
           for r,title in zip(ROUND,["32 与 40 项的强正则基准","特征对照、减小惩罚、弹性网","近 504 日与扩展窗",
                                     "深度 2 的 32 棵树和概率截距校准","更弱正则及按先前成熟预测选择"])])
    say("满 250 日才比较额外正则、弹性网与近期窗口，满 500 日才比较树。下表每个候选都只与同组同日的 F3 比。耗时为累计拟合秒数，覆盖量不同，不能直接当成相同样本量下的速度排名。历史频率和校准耗时不计入主模型列。")
    costs=Counter()
    for h in dirs.values():
        costs.update(h["summary"]["cost"])
    table(["候选","行业隔夜","行业五日","细分隔夜","细分五日","个股隔夜","个股五日","拟合秒"],
          [[title,*[red(h["variants"][t].get(tag)) for h in dirs.values() for t in ("q","p")],
            f"{costs[tag]:.1f}" if tag in costs else "—"] for tag,title in ARMS.items()])
    say(
        " 条件急跌幅度以超过阈值的样本拟合 Q50、Q90，对各组历史条件分位的降损依次为 "+
        "、".join(k+" "+red(h["risk"]["severity"]) for k,h in dirs.items())+"。")
    say("## 六、按年份与跳空情景核对",
        "情景只作事后归因，不能用来挑选当天模型。大盘、行业、主题跳空阈值为 2%。个股特异低开要求相对大盘与可核验行业或主题均低至少 5 个百分点，且相关代理未低开 2%。各情景可能重叠。")
    slices={str(x):str(x) for x in range(2018,2026)}
    slices.update(market_down="大盘低开",sector_down="行业低开",theme_down="主题低开",isolated_down="个股特异低开",
                  market_abs="大盘大幅跳空",sector_abs="行业大幅跳空",theme_abs="主题大幅跳空",
                  isolated_abs="个股特异大幅跳空",unclassified="行业待核")
    table(["样本","混合隔夜行","行业隔夜对 D","细分隔夜对 D","个股隔夜对 D","混合隔夜对 D","混合五日对 D"],
          [[title,count(v1["q"]),*[red(h["selected"]["slices"].get(k,{}).get("q")) for h in dirs.values()],
            red(v1["q"],3),red(v1["p"],3)]
           for k,title in slices.items() if k in mixed["slices"] for v1 in [mixed["slices"][k]]])
    say("## 七、资源和复核",
        f"按最大行业、最大主题及最大个股做代表折试跑，单进程峰值工作集 {cost(max(p['after']['process_peak_working_set_bytes'] for p in profile.values()))} MiB。"
        f"主作业共 {first['workers']} 个工作进程，每进程 1 个数学库线程。特征矩阵只读映射，按组逐一发布，空闲物理内存低于 11 亿字节时限制新任务提交。")
    r=first["resources"]
    table(["资源项","测量"],
          [["主训练墙钟时间",f"{first['wall_seconds']:.1f} 秒，不含先导和评分"],
           ["主训练各工作进程任务耗时之和",f"{sum(first['worker_seconds'].values()):.1f} 秒"],
           ["作业峰值提交内存",cost(r["job_peak_commit_bytes"])+" MiB"],
           ["主进程峰值工作集",cost(r["process_peak_working_set_bytes"])+" MiB"],
           ["主进程读 / 写计数",cost(r["io_read_bytes"])+" / "+cost(r["io_write_bytes"])+" MiB"],
           ["主训练权重、选择和回执",cost(storage.tree_bytes(tr))+" MiB"],
           ["逐组预测",cost(storage.tree_bytes(rs))+" MiB"],
           ["共享分类索引",cost(storage.tree_bytes(loc))+" MiB"],
           ["逐股选择与混合预测",cost(storage.tree_bytes(decisions)+storage.tree_bytes(forecast))+" MiB"],
           ["复验明细与评价交付",cost(storage.tree_bytes(labels)+storage.tree_bytes(dest))+" MiB"]])
    say(f"主运行 {len(first['errors'])} 个错误。重载 {audit['groups']} 个单元的参数，逐一核对训练标签、支持度、参数选择和校准，"
        f"检查 {sum(x['block_count'] for x in stats.values()):,} 个组及时点组合、{audit['certificates']:,} 个分位优化证书。"
        f"最大对偶间隙 {audit['max_gap']:.9g}，最大逻辑回归梯度误差 {audit['max_gradient']:.4g}。"
        f"重放 {sum(x['replay_rows'] for x in stats.values()):,} 个含重叠组的历史样本，{audit['outer']:,} 行外层逐股选择。")
    if again:
        say(f"复跑耗时 {again['wall_seconds']:.2f} 秒。"
            f"开发登记中主训练与复跑的记录号分别为 {first['attempt']} 和 {attempts}。")
    say("## 八、如何查表和复现",
        "逐股表用文本方式导入标识列可保留前导零。历史代码缺失时以 CUSIP 为准。空白降损表示没有同日可比标签或基准损失为零。"
        "三线文件中的 S、U、H 均为相对前收的收益率偏移，乘以对应报价单位前收前先加 1。S 为低开止损触发线，U 为高开暂缓线，H 为回落恢复上限。没有分位模型的行不补三线。五日概率可单独存在。",
        "决策钟为前一正常交易日收盘后 5 分钟，含提前收市。日线缺少完整首次发布时间证明，属于历史代理。"
        "S、U、H 的触线不代表实际成交。本次没有修改线上决策。",
        " · ".join([link("分组口径",loc/"sources.json"),link("训练设计",tr/"design/spec.json"),
                     link("权重与先导依赖",tr),link("训练回执",tr/"complete/first_run.json"),
                     link("逐组折外预测",rs),link("逐股规则",decisions/"rules.json"),
                     link("触发线与组合预测",forecast/"forecasts.npz"),link("复验明细",labels/"replay.json")]),
        "按下列次序调用项目模块，同一身份会校验并复用现有文件。")
    calls=[("data",ev["parent"]),("train","pilot "+ev["context"]),("train","run "+ev["context"]+" --workers 3"),
           ("selection",run),("verify",route),("evaluate",ev["spec"]["audit"]),("report",dest.name)]
    fence=chr(96)*3
    say(fence+"powershell",*["python -B -m tickmark.t6_a2_local_"+stem+" "+arg for stem,arg in calls],fence)
    return "\n".join(lines)


def report(key):
    dest=path("results","evaluation",key)
    receipt=check(dest,key=key)
    ev=storage.read(dest/"evaluation.json")
    spec,manifest,audit=scoring.eval_spec(ev["spec"]["audit"])
    require(storage.digest(spec)==key==storage.digest(ev["spec"]) and manifest["cutoff"]==END,"Stale assessment")
    loc=path("results","context",manifest["context"])
    check(loc,key=manifest["context"],cutoff=END)
    identity=dict(evaluation=key,receipt=receipt["digest"],code=deps("report"))
    doc=storage.digest(identity)
    folder=path("analysis","reports",doc)
    def create(tmp):
        content=render(dest,ev,loc,manifest,audit)
        (tmp/"T6.md").write_text(content,encoding="utf-8")
        seal(tmp,dict(key=doc,identity=identity))
    new=storage.publish(folder,create)
    r=check(folder,key=doc,identity=identity)
    print("report",doc,"new",new,"sha256",r["files"]["T6.md"],flush=True)
    return doc


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evaluation")
    report(cli.parse_args().evaluation)
