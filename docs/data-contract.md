# 工单 000/001 的数据交付与读取

首训以美股美元资产的日频 T3 为入口。数据生产方先按当时可见的信息交付行情、13F 股票池和历史行业基准。训练端从同一份冻结交付一次解析样本与账户报价。开发读取上界为调用方截止、交付冻结和 2026-01-01 三者的最早者，截止日当天排除。若另有更早的限制，调用方必须传入或在交付中记录该限制。

## 当前 D 盘数据

原生根目录为 `D:\Tou Tickmark Quant-DATA`。这次预检查了数据说明、目录、CSV 字段名，以及 2025 开发分区的 Parquet schema。真实观察值、持仓行、2026 分区和真实训练均未读取或运行。

- `13F名单/公开年份/报告季度.csv` 有 CUSIP、季度、排名、票数、代码、生效区间、持有人与 accession。沿用已公开名单，以季度和 CUSIP 连接。19 家申报全部公开后的下一常规时段才允许使用该名单。原始 Top 300 需要按冻结的研究池和交易池规则标记参与范围。缺行情、退市和换代码的证券须能追溯。
- `美股日线/交易年份/报告季度.parquet` 有开高低收、成交量、分红、拆股因子、来源与价格口径。已验证的 as_traded OHLCV 可直接挂接。vendor_split_adjusted 需要还原或替换为可验证的当时原始价格。历史行业、行业与基准指数行情、总收益起止水平、版本发布时间、正常/短市日历、开盘容量、结算时刻与实际分红税类/支付日由交付方按原始证据补齐。原先只有入选期间行情的证券还需选入前 60 日的点时历史。暂缺的历史会出现在覆盖报告。
- `美股分钟线/{syncster,yahoo}/year=YYYY/报告季度/CUSIP.parquet` 使用单来源、单证券的窗口读取。每日基础 T3 可独立使用日线。原生分钟资料中的供应商钟点标签、场所覆盖、复权和可得延迟，须依据供应商资料确认后才可用于执行或盘中特征。

## 首训物理交付

在数据根或独立版本数据目录建立 `training-input`。交付方选择完整且获准读取的开发分区。第一个和末个日期是该物理文件含有的最早、最晚观察日，第三个日期是最晚历史知识日。用较宽的保守上界可以；上界必须早于冻结日期。原生名单需计入有效区间末日。混期文件由持有相应权限的数据生产侧预先分开。名称中的 `__part01` 可省略，各表支持多个分区。

```text
training-input/
  calendar/2024-01-02_2024-12-31_2024-12-31.csv
  universe/2024-01-02_2024-12-31_2024-12-31.csv
  prices/2024-01-02_2024-12-31_2024-12-31__part01.parquet
  native_roster/  （可选，沿用安全分区内现有列）
  native_daily/   （可选，沿用安全分区内现有列）
```

从项目根执行下列命令。示例日期需要换成实际冻结的首末决策日。首日之前需至少 60 个完整交易日作回看，末日之后至少五个完整交易日作标签。若已有冻结规则早于示例，使用更早的截止日。

```powershell
python -B -m tickmark.data freeze 'D:\Tou Tickmark Quant-DATA' --first-decision 2024-04-01 --last-decision 2025-12-19 --cutoff 2026-01-01 --version t3-usd-v1
```

命令先校验所有候选文件的文件名界限，再仅对允许读取的分区生成 SHA256 和清单 `tickmark-delivery-v1.json`。对后于冻结日期的完整分区直接跳过；遇到跨界分区即报告需重新分区。版本里已有同一清单可以重跑；交付内容更新时须使用新的版本目录。preflight 仅确认目录、适用分区、文件存在和清单。读取样本时会逐文件验证摘要、逐行验证身份/时钟并核对企业行动。原生清查和冻结都不会训练模型。

## 规范字段

所有 UTC 时钟使用带时区 ISO 8601，交易日为纽约常规交易日期 `YYYY-MM-DD`。CSV 首行为列名。Parquet 使用相同列名；数据层只投影所需列。

| 表 | 每行及字段 | 口径 |
|---|---|---|
| calendar | session, open_at, close_at, decision_at | 一个实际美股交易日。首版收盘后 5 分钟决定。节假日和短市按当期日历。 |
| universe | asset, valid_from, valid_to, published_at, rank, sector, benchmark, trade_eligible, currency, source | 一条当时有效的股票池和行业版本。asset 是永久标识，以 CUSIP 对接现有名单。valid_to 包含当日。每个时点使用截至决策时已发布、当日有效的最新版本。历史行业或成员资格调整另留版本。同一资格事件可用稳定 membership_id 标识，默认按证券与 valid_from 分版；先解出当时已发布的修订，再判断有效期。原生 13F 若在发布日期当天开盘生效，需给出可核对的 native_release_at。训练池保留全部合格行，交易池用布尔标志，不由未来收益决定。USD 资产适用。 |
| prices | asset, session, published_at, open, close, volume, tri_open, tri_close, price_basis, currency, action_source | 每证券/交易日/版本。个股、历史行业的收益基准及计划用作账户对照的 SPY、QQQ 分别交付。open 与 close 是同口径真实未复权价格，price_basis 固定为 as_traded。volume 为当日实际股数。tri_open、tri_close 为可比尺度的税前总收益水平。两者可同时留空，提供下面的可推导条件。published_at 是该版本完整日线历史可得时刻。 |
| prices 的账户字段 | split_ratio, dividend_per_share, ex_at, pay_at, dividend_category, withholding_rate, settle_at, open_volume | 每旧股对应 split_ratio 新股。dividend_per_share 表示每拆股后股的现金分配。权益在除权日开盘确认，支付时才可用。分配非零必须有种类、适用税率（0–1）与支付时刻。无事件可用 1、0 及空时钟。settle_at 是成交款可用时刻。open_volume 是约定的开盘执行窗口内确有证据的成交量，无法证明时留空。 |
| 原生可选连接 | universe.native_quarter；prices.native_quarter | 前者按季度与 CUSIP 从 native_roster 核对排名和生效日期。后者按季度/CUSIP/交易日从 native_daily 导入未复权 OHLCV 中的 open、close、volume。补充行提供 PIT、基准、总收益和企业行动等字段。可对有原生依据和无原生依据的行分别填此键。 |

可直接交付原始开收盘、经核实的拆股/现金分配和稳定的 price_source，让同一个 prepare_t3 入口自动生成总收益水平。首个单一版本以首日开盘价作为尺度。此后只在相邻交易日、同一价格来源、企业行动有依据且前后完整日线在各自决策前可知时接续。遇到缺口、源切换或迟到/历史修订，应由供数方提供可与旧段比较的显式起止 TRI；无法证明连续性时会给出需要锚点的证券及日期。选择 us_ordinary_treaty 的现金股息必须同时填写 0.10 预扣率。

价格不得用前收盘、其他证券或高周期行情填洞。按版本还原后，同一交易日的总收益收盘/开盘比应匹配未复权收盘/开盘比。连续交易日开盘总收益按“拆股因子 ×（本期开盘价＋每新股毛分配）÷ 前收盘价”更新，分配在除权日开盘再投资。这项数值核对适用正价格、已知现金分配和拆股的首版交付，允许很小的报价舍入差。退市清算、非现金分配、跨币种资产等不能按此规则重建时保留原有股票池和缺失原因，独立处理该事件后方能评价完整账户路径。退市不能以零价构造可成交的订单。

## 标签、样本与账户报价

T3 特征在决策时刻按当时的最新版本取值，依次为 1/5/20/60 日总收益、近 5 日相对点时行业收益、近 20 日单日收益总体标准差、当日美元成交额相对前 20 日均值的变化、前收盘至当日开盘总收益。同行简单基准分数用近 20 日相对行业收益。特征缺一项时保留身份和理由。

日频 001 的入场为决策后下一开盘。标签以开盘当日计作第一个交易日，至第五交易日收盘，计算个股毛总收益减同期历史行业毛总收益，并同时留个股和行业自身的值。首次已发布观测计算实现值。end_at 为持有终点，label_available_at 为起止两端个股与行业数据全部可见的最早时刻。行情缺失时仍发出该日应有样本；label_missing_reason 和 missing_reason 分别对应未来实现和决策输入。训练折只接纳在折内已经成熟的标签。分块逐截面输出，历史回看与五日标签跨块保持连续。首版日线按允许的开发快照驻留内存，真实资源基线须待数据到位实测。

`prepare_t3(root, cutoff=..., block_size=32)` 返回 rows、market_tape。后者按观察时刻排序，实际日线已知时间单列 known_at。执行层只能消费获准的原始报价，开盘容量和企业行动单列。账户预测/选择仍按 known_at 截断。源数据无法提供开盘窗口量时，明确记录未知容量；不得把日成交量当开盘可交易量。

## 分钟窗口

```python
from tickmark.minutes import read_minutes

rows = read_minutes(minute_root, source="syncster", quarter="2024Q4", asset=cusip,
                    sessions=bounded_calendar, start=start_utc, end=end_utc,
                    bar_label=verified_label, clock_evidence=source_reference,
                    cutoff=development_cutoff, block_size=2048)
```

`bounded_calendar` 以 session 为键，值包含 open_at 和 close_at。`start` 与 `end` 是整分钟对齐的半开区间。物理交易年、Parquet 行组时钟和指定会话控制读取范围，投影 OHLCV、时钟与身份。没有分钟记录、已观测的零成交、凭独立交易所证据确认的整分钟停牌和正常成交分别返回 missing、zero、halt、observed。可用 halt_intervals 传入 (start_at,end_at,evidence)；报价与停牌证据冲突会报错。可选 publication_delay_seconds 仅在已证实时填写，缺省时 published_at 为空。供特征使用时指定 as_of、历史版本依据 vintage_evidence 和已核实的 publication_delay_seconds。停牌区间的第 4 项为通知发布时间；缺少该时刻的停牌证据限用于事后标签。数据提供方仍需证明实际分钟源的时间语义与可成交性。
