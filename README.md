# Tou Tickmark Quant

本项目按[现行 V1.1 任务书](docs/brief-v1.1.md)开发研究组件并评价策略。开发入口在本目录，数据、训练、结果、分析与正式测试各用独立同级目录。仅系统本体纳入 GitHub。目录用途及正式测试封存见[项目硬约束](AGENTS.md)。

**当前开发重点是[跑通基础理论账户](docs/target-contracts.md#开发顺序与验收)。** 固定基础方案，逐项启用 T1–T7 的研究成果。T8 追踪哪些决定和成交发生了变化，比较税后收益、回撤、换手、成本及资金效率。组件与完整组合分别验收，效果相近时优先保留跨期稳定的简单方案。见[整体设计与决策冲突用例](docs/target-contracts.md#从持仓复核到组合评价)。[现行 T3 账户对照](docs/target-contracts.md#本轮账户对照)仍只检验选股。开发前请核对[项目开发规范](AGENTS.md)。

## 使用

在 PowerShell 中检查基础数据交付。已配置的行业回测另用下方的预设命令核对。

```powershell
Set-Location -LiteralPath 'D:\Tou Tickmark Quant'
python -B -m tickmark status
```

`waiting_for_data` 表示真实输入尚待交付。状态检查只读清单和路径元数据。`manifest_ready` 表示开发分区已声明，随后训练入口会逐项核对分区摘要、价格口径、时钟和实际行。已看过的 A2 窗口维持原暴露状态。训练、调参、开发验证及历史融合权重使用的决策、目标及其成熟时间均须早于 2026-01-01，交付清单可再收紧边界。

T1 用各对象决策前已成熟的历史收益均值作为五日市场和行业主预测。原双频 Ridge、简单趋势和按条件启用的 Ridge 残差修正用于开发对照。`python -B -m tickmark registry --target T1` 查看两项标签、岭回归参数和比较基准。`python -B -m tickmark status --target T1` 检查双频冻结交付，`python -B -m tickmark train --target T1` 拟合并重载验证，`python -B -m tickmark acceptance --target T1` 用合成数据核对分块一致性及零增量重跑。历史快照训练用 `python -B -m tickmark train --target T1 --historical-replay`。双频对照取前一完整交易日的日线以及决策日收盘前最后 30 根成员分钟线，按已公开名册建池。主预测也使用标签有效的日线预热期。历史回执标记 `historical_bar_proxy`。

T1 市场环境研究用 `python -B -m tickmark.t1_market train --historical-snapshot <完整快照身份>`。按 SPY、QQQ 输出逐日市场状态、相似日及两状态跳跃模型结果。SPY 已观察会话为早期历史的排序代理，13F 广度在有成员证据的日期单独评价。相同完整快照和实现版本复用状态、模型与评分文件。将 `train` 换为 `status` 可仅核对输入元数据。

T2 最新行业观察入口为 `python -B -m tickmark train --target T2 --historical-replay --industry-observation`，用 `status` 核对历史准入范围。有多份 T1 快照时，使用 `--historical-snapshot <T1-SNAPSHOT-ID>` 指定完整身份。交付 ETF 状态、行业联动和领先性折外比较。行业状态和预测供消费端按决策日使用，后验标签和误差存于评价文件。主动行业倾斜保持关闭。只更新上游广度与尾盘交付时，`python -B -m tickmark.t2_etf_state --base-run <ETF-OBSERVATION-ID> --historical-snapshot <T1-SNAPSHOT-ID>` 发布状态增量并复用原日线模型；消费端可用 `tickmark.t2_etf_state.iter_state` 读取合并后的状态。训练前依次运行 `python -B -m tickmark.t2_etf benchmark --stage 0`、`--stage 1`、`--stage 2`，三阶段使用同一合成代表样本测量资源并校验结果。

T2 行业分组与动态相关由 `python -B -m tickmark train --target T2 --historical-replay --sector-structure --observation-run <ID> --historical-snapshot <ID>` 启动。可指定 `--state-refresh-run <ID>` 为分组加上最新成员广度。先依次运行 `python -B -m tickmark.t2_structure benchmark --stage 0`、`--stage 1`、`--stage 2`。比较行业分组与沿用旧分组，动态相关与冻结 Ledoit–Wolf、EWMA 和等权矩阵。

旧 ETF Ridge 的长历史日线复验入口为 `python -B -m tickmark train --target T2 --historical-replay --legacy-etf-daily-bridge`。五日目标与旧 ETF 模型一致，日线复验使用可验证的历史可用时点代理和同源成交额。结果按全历史与旧版共同样本分别评价。满足新增 25% 或至少 252 个合格决策日才启动拟合。

历史 ETF 轮动对照用行业日线和成分股收盘前 30 分钟行情预测五日行业相对母基准的总收益。`python -B -m tickmark registry --target T2` 查看 Ridge 参数与两个对照。`python -B -m tickmark status --target T2 --historical-replay` 核对历史输入，`python -B -m tickmark train --target T2 --historical-replay` 使用冻结的共用双频特征与 T2 标签训练。有多份 T1 快照时，训练命令可用 `--historical-snapshot` 指定完整快照身份。默认训练命令使用实测发布时间的交付契约。

T2 池内行业版本用 `python -B -m tickmark train --target T2 --historical-replay --pool-sector --t2-etf-run <T2-ETF-OOF-ID> --t3-run <T3-DAILY-OOF-ID>`。将 `train` 换为 `status` 可只核对数据与折外预测身份。用分层 Ridge 预测事先可定价的 13F 池内行业相对池基准的五日总收益。训练标签要求池和行业分别达到 95% 和 80% 的事后可评分权重，缺失成员按零相对池收益处理。对照组合仅使用成分收益齐全的五日样本。同一份 T3 折外预测用于固定行业预算、自然预算及 T2 倾斜对照。历史收益组合按独立五日持有期和两档往返成本计算。真实账户仍需完整成交、结算与公司行动交付。

常规 T3 日频交付通过准入后，从本目录启动开发拟合及比较

```powershell
python -B -m tickmark train
```

T3 盘中修正使用同一份日频交付和已冻结的分钟分区。用 `python -B -m tickmark registry --target T3` 或 `--target T3_INTRADAY` 查看已登记方法。运行 `python -B -m tickmark train --target T3_INTRADAY` 时，每个半小时复核点先用前一收盘可得的日频特征拟合该起点的折外预测，再训练分钟修正。冻结交付的查询和工程验收分别使用同一目标的 `status` 和 `acceptance` 命令。输入要求见[盘中 T3 交付](docs/data-contract.md#t3-盘中修正)。

历史回放使用 `python -B -m tickmark train --target T3 --historical-replay` 和 `python -B -m tickmark train --target T3_INTRADAY --historical-replay`。回放按交易所日历使用已完成的历史 bar，回执保存假设、数据版本和可评分覆盖。 滚动验证结束后，按有效且成熟的全部开发期样本生成终版模型，折外预测和终版模型各自保留回执。模拟与实盘的供应商可得时钟需在各自入口验证。

T5 拟用更广历史和细分行业资料从头研究跨日持仓，让同一时点的不同余仓方案复用基础预测，再从价值与风险推导保留量，另报本次和累计退出比例。对照包括直接预测退出比例、二档、三档和固定期限。先核对[扩训目标与现有缺口](docs/target-contracts.md#t5-分行业持仓复核与扩训目标)及[持仓交付契约](docs/data-contract.md#t5-持仓复核)。已有浅层提升树和固定期限对照可用 `python -B -m tickmark registry --target T5` 查询。`status --target T5` 检查交付，`acceptance --target T5` 仅检查合成工程路径。`train --target T5` 和带 `--historical-replay` 的历史入口各自使用已绑定的交付。旧整笔卖出与续持标签不能证明动态比例有效。

T4 分层重训用 `python -B -m tickmark registry --target T4` 查看 `opening_retrain`。按[普通订单成交时钟和分组](docs/target-contracts.md#t4-各行业科技细分与普通订单成交时间)使用[可恢复批次入口](tools/t4_tech_full.py)。普通交易日按美东时间 09:59 首判，正常最早 10:00 尝试成交，压力情形最早 10:01。

既有十分钟对照使用前一交易日已发布的日线和盘中已发布的分钟线，分买卖两侧估计立即执行的优势。`python -B -m tickmark train --target T4` 训练该对照，`python -B -m tickmark acceptance --target T4` 做合成验收。供数方在同一冻结清单中登记分钟资料的历史版本、钟点、发布延迟、价格与成交量口径，并引用原始分区。交付字段见[数据读取契约](tickmark/t4_data.py)，完整合成示例见[工程交付生成器](tickmark/t4_fixture.py)。

开发期历史回放可用 `python -B -m tickmark train --target T4 --historical-replay`。冻结清单记录分钟结束后的可见性缓冲、前一交易日日线的可用时间和归档修订局限。回放按月保存校验通过的样本投影。进程中断后可用同一命令复用已完成月份及训练折。

独立调整 A 在固定组合里的权重时运行

```powershell
python -B -m tickmark evaluate --scope development --weight-a 0.25
```

工程验收可随时单独重现

```powershell
python -B -m unittest discover -s tests
python -B -m tickmark acceptance
```

## 目标与正常入口

从项目根执行 `python -B -m tickmark registry --all` 可查当前软件注册的目标，再用 `registry --target <目标>` 查单项目登记规格。对下表的普通目标执行 `status --target <目标>` 或 `train --target <目标>`，分别核对开发交付或按契约运行。分支参数和专用入口见下表。

| 目标 | 研究职责与设计输出 | 现有入口或版本 |
|---|---|---|
| T1 市场 | SPY、QQQ 的五日自身与相对现金收益基准、市场环境，供判断新资金投入规模 | 回测用 `t12-backtest` 共用状态。独立研究保留 `T1` 和 `T1 --historical-replay --market-state --historical-snapshot <ID>` |
| T2 行业 | 一级行业相对 SPY 的强弱、科技 ETF 与主题相对 XLK 的排序及联动 | 回测用 `t12-backtest` 观察。研究用 `T2 --historical-replay --industry-observation`、`--sector-structure` 与[科技 V2](docs/target-contracts.md#t2-v2-科技细分共享训练和排序)，普通 `T2` 保留轮动对照 |
| T3 个股 | 在指定方向内给出合格候选和排名。现行账户预设每个主选行业仅提名首名 | `t3-long` 用于行业研究，`t3-backtest` 复用日频预测。`T3`、`T3_INTRADAY` 保留独立研究，历史挑战、排序与提名分别用 `--historical-replay` 搭配 `--challenger`、`--ranking-study` 或 `--nomination-review` |
| T4 成本估计与日内择时 | [估计成本并核对影子订单](docs/target-contracts.md#t4-与-t6-的执行边界)，只为已放行的普通交易择时。应急处置优先 | [日内组件](#日内订单与持仓复核)按分组、方向和放行量接收折外信号。[T4 V3 分行业重训与特征补全](docs/target-contracts.md#t4-v3-分行业重训与特征补全)。`opening_retrain` 和 `--target T4` 分别保留分层研究和十分钟对照 |
| T5 持仓复核与退出建议 | [先评价值与风险，再推导余仓](docs/target-contracts.md#t5-评价续持价值并提出退出建议)，更新建议不自动改变持仓目标 | `T5` 独立研究保留续持一天对照。账户可选 `t5_remaining_value_v1` 复核实际余仓 |
| T6 极端风险保护 | 研究止损、熔断后观察与恢复入场资格。高开暂缓及解除单独验证 | `python -B -m tickmark t6-gap status` 核对跳空研究准入，`t6-gap acceptance` 做合成验收，`t6-gap train` 用于开发拟合。`t6-lines --asset <CUSIP> --date YYYY-MM-DD` 查询历史双线。[隔夜三线研究](docs/target-contracts.md#t6-当前训练方案个股所属行业和大盘共同定线)的保护效果需订单证据 |
| T7 入场、配置与再平衡 | [分四步](docs/target-contracts.md#t7-先定方向预算再定实际股数)形成目标，研究边际分散价值、交易顺序和执行中的组合风险 | `T7` 现有入口发布权重，规划输入齐备时另发计划。[分层研究](tickmark/t7_hierarchy.py)单独核验。旧容量入口为 `T7_CAPACITY` |
| T8 两层评价与执行适配 | [分阶段验证策略与入选偏差](docs/target-contracts.md#t8-验证每一层的价值)，定位误差、评审版本，按本金确定投入金额、再平衡和余仓规则 | 默认 `T8` 离线比较已登记的 M4 回放。旧动作评分 v3、v2 分别用 `T8_ACTION_V3`、`T8_CAPACITY_V2` |

上表区分研究目标与当前软件入口。T1–T6 独立验收。T7 预先绑定应急规则，T6 触发时优先处理。T8 的账户规则须事前冻结，事后评价只用于后续版本。新设计不代表已接入模拟仓或实盘。实际接入以[数据交付与回放契约](docs/data-contract.md#t7-仓位计划与-t8-组合评价交付)及对应回执为准。M1–M5 分工与验收见[现行任务书](docs/brief-v1.1.md#1-执行顺序与验收)。

M4 从同一初始账户与冻结执行输入出发，在每个决策时点按该路径已确认的实仓、有效在途和可用现金调用 T7 的同一计划函数，记录计划、实际成交和账本。各路径随后独立演进。工程示例中，两个 `SHA` 分别替换为执行输入身份和 T7 发布身份，`ACCOUNT` 替换为该发布内的账户。

```powershell
python -B -m tickmark replay-position --scope engineering --execution-inputs SHA --position-run SHA --account-id ACCOUNT --variant fixed_equal --cost normal
```

用同域已准入的执行输入、相同决策截面与成本设定比较各变体。回放的 `plans.jsonl`、`trace.jsonl`、`journal.jsonl`、`curve.jsonl` 与 `contributions.json` 支持从计划核对成交、现金及税后净值。旧 T7 配权对照和本轮 T3 选股对照分别归因。学习型 T4、T5 的贡献需各自接入的配对路径。

**固定配置下的 T3 对照**

1. 先核对 [T3 预设](#t3-回测预设)，再核对绑定同一 T3 版本的 [T1、T2 共用预设](#t1t2-共用回测预设)。已有方案用完整标识查 `status`，无需重复配置。
2. 核对 T3 的 `signals_prepared` 和共用预设的 `t3_signals_prepared`。共用状态已生成时，T3 三条路径仍需独立准备。检查完整决策日历与各字段可用范围。
3. 用同一预算、T6 来源和执行输入匹配三份 T7 发布。T8 只替换 T3，按两条对照与两档成本核对四组配对结果。缺少默认清单时保持未绑定，旧回放仍按原版本解释。

### 日内订单与持仓复核

`python -B -m tickmark t4-backtest describe` 只显示接口和时钟。登记信息也可在 `registry --target T4` 的 `backtest_preset` 查看。该入口不读取行情，不拟合模型，不启动账户。

1. [T7 预算](tickmark/t7_position.py)可显式选择 `t12_direction_budget_v1`。T1 限制总仓，T2 分行业，科技子预算从 XLK 内部分配，T3 保留原提名。固定配置的 T3 对照继续使用原规则。
2. [T4 接口](tickmark/t4_backtest.py)使用 `bind_core(row, session, schema=..., member=..., source_id=...)`。运行 `python -B -m tickmark t4-backtest algorithms` 查看[分组和算法](tickmark/t4_v3_component.py)。普通批次在当前分钟按方向、数量和当时公开的成员信息选路。学习方法只使用调用方在内存提供的有效参数和已发布特征，缺参数按首个许可时点启动。已移除试验号和历史动作接入。详见[日内组件交付](docs/data-contract.md#日内组件交付)。
3. [持仓复核](tickmark/t7_review.py)区分实际持仓、建议余仓、组合目标与获批数量。T7 对已知成本、在途、现金和再平衡权限作最后核对。[M4](tickmark/m4_intraday.py)只处理已放行的订单，绑定的 T6 应急事件优先。
4. [T8](tickmark/t8_portfolio.py)保留固定开盘对照。日内路径使用同一套账户和成交量约束。报告分列模型触发、规则回退、批次、成交和未获批候选。字段见[交付约定](docs/data-contract.md#日内组件交付)。

### T6 个股隔夜保护回测预设

用 `python -B -m tickmark t6-backtest describe` 或 `python -B -m tickmark registry --target T6` 查看预设。两个入口都只读规则。原有回放仍使用原配置，启用 [T6 接口](tickmark/t6_backtest.py)须显式绑定。

1. 在 T4 名册行上调用 `History.bind`，按前收后五分钟可见的本股历史冻结次日止损线，并提供 T7 预先批准的数量和卖出限价。高开 Q95 和回落 Q90 只记录诊断，普通买单沿用 T4 时钟。
2. [M4 开盘检查](tickmark/t6_protection.py)只对正式开盘做一次判断，实际卖出由 T7 授权和分钟成交证据共同决定。处置后观察本股波动，解除后仍需一次独立的 T7 决策。
3. `t6_backtest.registrations` 从完整分钟路径生成 T8 配对登记。分别对照不新增止损、同线尽早恢复资格，另可显式传入共享 D 折外预测作比较。详见[交付与缺失处理](docs/data-contract.md#t6-隔夜保护交付)和[合成账户示例](tests/test_t6_backtest.py)。

逐股 Q05 与波动恢复的组合仍待历史组合回测。既有代理研究用 D 的触发事件检验恢复。2025 年继续按已暴露开发期处理。

### T1、T2 共用回测预设

先取得下节的 T3 预设标识。用同一历史快照对应的 T2 科技 V2 和一级行业观察版本配置共同输入。T1 主预测、零息美元现金口径、市场状态与 XLK 联动均从这些已登记的依赖校验。可在 `registry --target T1` 和 `registry --target T2` 的 `backtest_preset` 查看规则。

```powershell
python -B -m tickmark t12-backtest configure --t3-plan T3_PLAN_SHA --tech-run TECH_V2_SHA --industry-run INDUSTRY_OBSERVATION_SHA
python -B -m tickmark t12-backtest prepare --plan T12_PLAN_SHA
python -B -m tickmark t12-backtest status --plan T12_PLAN_SHA
python -B -m tickmark t12-backtest verify --plan T12_PLAN_SHA
```

`configure` 返回的 `plan` 即 T12_PLAN_SHA。配置和准备均按完整版本复用。训练域保存方案，结果域保存有界日度投影和回执，均限于已暴露的开发期。准备步骤不重训、不改仓位。每个 T3 决策时点均保留，状态最多回看一个交易日。SPY 和 QQQ 使用决策前已成熟的五日收益历史均值，缺少同日可见预测时保留空值，不以市场状态替代。

一级行业记录相对 SPY 的 20 日强弱。科技按相对 XLK 的五日分层共享预测排序，全池共享预测单列对照。基金与主题分别排序，主题各取一个固定锚，截面少于三项不排名。同分取平均名次，范围为 −1 到 1。联动按原发布的代码顺序读取 DCC 相关矩阵，缺失时无矩阵。T2 不启用主动倾斜，观察组保留 T3 原有资金规则。

`tickmark.t12_backtest.iter_days(project, plan)` 逐日读取，`verify` 查完整日历、覆盖和矩阵。T3 信号另行准备后，`t12_backtest.t7_rows` 按时点配对原 T7 请求与共同状态。T7 沿用本方案的 `sources`，并单独提供预算和 T6 来源。`t12_backtest.registrations` 为 T3 三条路径生成共用 T1、T2 的 T8 比较参数，不启动账户回放。

### T3 回测预设

`python -B -m tickmark registry --target T3` 的 `backtest_preset` 列出行业主选与独立观察组。通过项目入口按版本配置，不自动选择目录中最近的模型。

```powershell
python -B -m tickmark t3-backtest configure --daily-report DAILY_SHA --cash-supplement CASH_SHA --industry INDUSTRY_SHA
python -B -m tickmark t3-backtest status --plan PLAN_SHA
```

三个输入依次为日频评估版本、公司行动和行业证据版本。配置命令校验已登记的行业与主题来源，返回训练域中的只读方案标识和三条 T3 来源标识。重复配置复用同一文件。该命令不训练模型或生成订单，保留现有账户入口。`status` 分开显示预设和默认账户注册的状态。缺少数据根的有效 T7 或 T8 清单时，默认入口不从历史版本目录补选。

后续准备信号使用 `python -B -m tickmark t3-backtest prepare --plan PLAN_SHA`。该动作仅投影已保存的历史折外预测。主方案、8 项对照与 20 日强弱对照共用四个主选行业的合格股票池，每行业仅向 T7 提供首名分数，其他资产保留空分数。日常消费的两个对照均用 20 日强弱。同行不足两只时不排名，负分首名由 T7 留现。主题榜、盘中复核及去除特定股票的检查不影响账户。

完整账户回放另需相同截面的执行输入、同一 T7 预算及三份匹配的 T7 发布。`t3_backtest_delivery.t7_rows` 提供各路径的打分输入，`t3_backtest.registrations` 按两条基准和两档成本生成原生 T8 配对参数。仅更换 T3，按已有 T8 与 M4 入口登记执行，成本只在账本计一次。此入口不启动正式测试或交易。

## 研究和账户口径

- 决策使用当时已公开的 13F 名单、行业和行情版本。T3 在收盘后形成信号，以次一交易日开盘为共同起点，以含入场日在内第五个交易日收盘为共同终点。个股、同行及其差额分别保留。成交回放使用原始成交价和单独的企业行动。
- Elastic Net 与浅层梯度提升树共用样本和向前验证折。相邻折之间剔除尚未成熟的训练标签。等权与学习权重读取已保存的折外预测。两个方法都产生过可区分预测、且已有成熟标签的历史决策日达到一个验证窗后，才学习权重。当前门槛为 20 个不同决策日，日与日等权，此前保持 50/50。预测可得而未来标签缺失的股票仍可进入当时的账户决策。
- 首项工程比较以 10 万美元为初始资金，正分股票等额配置，允许留现金。固定行业预算的对照在行业内配置。普通及高成本使用明确的成交代理，卖款按结算时钟可用。实时券商成交与费用校准要等真实委托数据。
- 模拟资本利得税按年度已实现净盈利计提 20%，亏损在年内冲抵。符合任务书口径的普通美国现金股息按 10% 预扣，其他分配显式指定税率。账户采用平均成本，支持碎股和部分成交。
- 账户证据包括逐个预测、目标股数、订单、成交、费用、税款、现金与净值。零信号、未成交和资金约束也保留。各账户的 contributions.json 按证券、发生时行业与市场归集美元贡献，并与税后净值变动核对。被动 ETF 无法成交、缺少期末标价或执行量时，报告列明不可评价的账户。报告提供配对覆盖、同行内排名、看涨与看跌误判、分折误差区间、正常与高成本的净值差额及案例索引。

## 防前视与过拟合

训练入口在读取首条观测前，把交付身份、特征、算法和参数、时间折、比较对象、费用及实现版本登记在对应训练目录的 `research_trials.sqlite3`。评价在读取标签和预测前登记权重。重跑同一设计复用身份，失败及中断尝试也保留。开发报告标出原定比较和探索性比较；重新查看同一段历史只增加尝试次数。登记范围限于本项目正常入口，经其他工具看过的窗口继续按已暴露处理。

T3 预先指定的主要预测比较为浅层提升树相对 Elastic Net 的绝对误差改善。先在同一决策日对两者均可评分的股票取均值，再对日期等权。报告列出逐折结果，以及从五个起始位置分别抽取互不重叠的五日标签后得到的结果。这五组属于同一段开发历史；报告同时保留覆盖率、成本和税后账户结果。程序不自动晋级回测赢家。

以后增加选特征或超参数搜索时，所有选择及预处理拟合均须留在每个外层验证段之前的内层向前窗口中。已经查看并用于改方案的外层结果只能作为开发证据。独立经济验证需要方案先冻结、再面对确实未参与选择的数据。2026 年窗口保持现行读取限制。

## 目录与接续

| 入口 | 用途 |
|---|---|
| [现行 V1.1 任务书](docs/brief-v1.1.md) | 工单 000–005、配对评价、实盘准入与最低资金；[V1.0 原文](docs/brief-v1.0.md) 留作历史依据 |
| [数据交付契约](docs/data-contract.md) | 真实数据的物理分区、准入字段和冻结命令 |
| [八项目标契约](docs/target-contracts.md) | 目标、时钟、标签和比较路径 |
| [项目硬约束](AGENTS.md) | 六个同级目录、正式测试封存、仅本体发布与防膨胀验收 |
| [运行配置](config/project.json) | 目录解析、开发边界、初始资金、折长 |
| `tickmark/`、`tests/` | 共通实现与回归检查 |
| `D:\Tou Tickmark Quant-RESULTS\engineering\acceptance.json` | 最近的合成全链路验收；由回执可找到分析目录内的报告 |
| `D:\Tou Tickmark Quant-TRAINING\development\` | 实际开发输入通过准入后，先登记试验，再读取观测。开发期预测与账本写入 RESULTS，报告写入 ANALYSIS |
| `D:\Tou Tickmark Quant-FORMAL-TEST\` | 正式测试专用封存域；开发命令不开放该域 |

行情和实验产物按配置独立存储。每次真实开发训练先检查该目标、该版本的交付状态。训练覆盖、折外评分及资金和阶段结论分别引用有身份的回执。布局变更前生成的 `var/` 属于历史合成档案，旧绝对路径供原回执查阅。

新克隆的仓库运行 `git config --local core.hooksPath .githooks` 启用本地钩子。`python -B tools/check_source_tree.py` 检查暂存树，`python -B tools/check_source_tree.py --history HEAD` 检查当前分支历史。GitHub 工作流复查进入远端的提交。

## 系统开发规范（初稿）

本节供修改 Tou Tickmark Quant 的开发者和评审者使用。它说明一次改动怎样从需求走到可核对的交付。项目硬约束以 [AGENTS.md](AGENTS.md) 为准，研究目标与阶段门槛见[现行任务书](docs/brief-v1.1.md)。初稿供讨论，不改变现行契约或作业授权。

### 1. 先写清楚要改变的行为

从一个实际入口出发，写明谁调用、提供什么输入、预期看到什么变化。修缺陷时给出可复现的最小情形。增加研究方法时明确它要改善哪一个决定、与谁比较。同步指出仍须兼容的调用方和既有产物。纯文档改动核对文字、引用和入口即可，验证范围随改动影响确定。

例如，要避免 T7 在部分成交后重复下单，可以用一个固定情形验收。原持仓 100 股，目标 60 股，已经卖出 15 股，还有 25 股卖单在途，此时新增卖单应为 0 股。实现与评审都能用这个例子核对行为。[目标契约](docs/target-contracts.md)

### 2. 确定规则由谁实现

| 改动 | 应修改的位置与复用边界 |
|---|---|
| 数据交付、字段或可见时间 | 先核对[数据交付契约](docs/data-contract.md)及对应读取入口。字段变更要交代单位、发布时间、缺失含义及对既有交付的影响。 |
| 目标、特征、标签或方法 | 按[目标契约](docs/target-contracts.md)找到负责该决定的组件。新方法复用同口径的样本、标签、折与评价入口。 |
| 账户仓位、执行时机或组合比较 | T7 生成持仓、现金和订单计划。T4 研究已定订单的执行时机。T8 接入冻结版本，使用共用账本进行配对回放与归因。到账、在途和成交处理应追溯到既有权威实现。 |
| 配置、缓存或产物格式 | 从[路径配置](config/project.json)和[目录解析实现](tickmark/layout.py)核对实际读写位置。标明变化影响哪些依赖，旧产物能否复用，以及不兼容时如何识别。 |

改动跨组件时，沿正常调用路径核对生产方、消费方、回执和相关测试。同一业务规则保留一个实现。若需改变公共口径，连同它所属的契约一起更新，使后来的人能查到新旧版本的区别。

### 3. 在作业入口落实读取和写入边界

- **工程验证**使用合成输入。首次写入前按配置解析落点，源码、数据、训练、正式测试、结果和分析各归其域。报告引用已有明细和回执，真实数据与实验结论留在相应私有域。
- **开发研究**在读取观测前登记目标、特征、参数、折及比较对象，评价前登记权重。输入在源端按获准日期、列和分区收窄，使用决策当时已发布的版本及已成熟的训练标签。训练、验证和所有选择严格早于 2026-01-01，更早冻结优先。保留失败与重试记录。看过结果再改方案时，将新比较标为探索。
- **正式测试**限具体作业获得明确授权并冻结输入、模型、策略和评价口径后执行。观测与目标限于 `[2026-01-01, 2027-01-01)`，既有暴露记录持续有效。普通开发入口不得枚举、读取或写入正式测试内容，正式结果不得回流调优。[正式测试封存与完整冻结要求](AGENTS.md)

### 4. 按改动可能造成的错误验收

| 涉及的行为 | 开发者应提供的证据 |
|---|---|
| 调整公共入口或业务规则 | 通过受影响的正常入口验证预期输出。触及项目硬边界时，再给一个应被拒绝的反例，核对拒绝发生在受限读取或错误发布之前。 |
| 改动时间对齐、特征或回放 | 用合成输入扰动未来价格、成分或标签，对比共同历史中的特征、预测、订单和成交。改变分钟分块大小时，核对样本、标签、订单与净值一致。 |
| 改动依赖、缓存或恢复 | 同输入、版本与配置重跑，核对新增基础拟合和重复正式负载均为零。只改融合权重时复用已有基础拟合。对中断恢复核对完整单元、依赖身份及原失败记录。 |
| 放大作业规模 | 先用代表折测耗时、读写量、作业及子进程内存峰值和磁盘增量，再据此确定并行度。超过已冻结预算时记录原因并停止扩量。 |

上例的 100 股减至 60 股可在仓库根用 `python -B -m unittest discover -s tests -p test_account.py -k full_switch_and_unsettled_sales -v` 复现。它逐项核对成交 15 股、在途 25 股，以及再次请求相同目标时没有新增订单。[账户回归](tests/test_account.py)

若改动位于 T7，还应沿计划和回放入口验证现金、在途订单与迟到确认。对应的文件可分别用 `python -B -m unittest discover -s tests -p test_t7_plan.py -v` 和 `python -B -m unittest discover -s tests -p test_t7_position_replay.py -v` 运行。[仓位计划回归](tests/test_t7_plan.py) · [仓位回放回归](tests/test_t7_position_replay.py)

### 5. 交付时说明证据能支持什么

交付说明应让下一位开发者找到受影响的入口、已验证的版本或配置、观察到的结果及仍未覆盖的范围。工程合成验收、开发期研究评价和正式测试分别报告。研究结论引用相应作业回执、基准和数据身份。源码提交前检查暂存树，推送前检查待推历史，命令见上文“目录与接续”。
