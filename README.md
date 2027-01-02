# 系统量化研究平台

[全市场与 5,348 股](reports/crossmarket/README.md) · [已有 crossmarket 横截面 ML](reports/crossmarket/MODELS.md) · [横截面 ML 选股（v6 约束）](docs/横截面机器学习选股研究.md) · [ML选股可视化](reports/ml.html) · [因子库增强：全A Alpha158与公告时点](docs/因子库增强_Alpha158与公告时点.md) · [ML v2 宽信息集](docs/横截面机器学习选股研究_v2_宽信息集.md) · [全因子导入与选强（691→30，ML v3）](docs/全因子导入与选强.md) · [fullA 复权修复与基线重跑](docs/fullA复权修复与基线重跑.md) · [信号增强：隔夜跳空/日内反转/量价](docs/信号增强_隔夜跳空与日内反转量价.md) · [混合增强与统一评估标准](docs/混合增强与统一评估标准.md) · [统一评估标准 JSON](reports/evaluation_standard_v1.json) · [分钟级执行回放扩展](docs/分钟级执行回放_扩展.md) · [前沿因子库升级 v1](docs/前沿因子库升级_v1.md) · [前沿因子预注册](docs/前沿因子库升级_预注册.md) · [基本面数据补全 v1](docs/基本面数据补全_v1.md) · [补全预注册](docs/基本面数据补全_预注册.md) · [质量因子强化 v1（负结果）](docs/质量因子强化_v1.md) · [accruals 信号增强 v1（负结果）](docs/accrual信号增强_v1.md) · [主线评估与优先级](docs/项目评估-fe8ad46.md) · [公告日期与收益到期](docs/公告与收益到期审计.md)

用 Python 3.12 安装 `python -m pip install -e ".[research,dev]"`，运行 `python scripts/check_research.py`。离线检查覆盖核心研究和 ETF 研究台。仅在外部私有归档缺失时单列七项归档检查（模块、类名、方法名与缺失原因均须精确匹配），`--require-archive` 要求全部通过。详见 [复现说明](docs/离线检查.md)。


> **软件栈标准（2026-12-24，2027-01-01 全因子导入，2027-01-02 复权修复/信号增强/月度与混合/统一评估标准）**：新研究统一入口为 `python -X utf8 -m quantlab.standard {verify,inventory,registry,factor-eval}`；运行审计用 `quantlab.core.RunContext`；因子治理见 `data_lake/factors/FACTOR_REGISTRY.json`（2027-01-01 为 923 条目录；可复现 691 个全 A 月度因子已导入审计、232 条未导入；生产白名单为空）与 `docs/量化库标准化_v1.md`；全栈分层/兼容边界见 `docs/软件栈标准化_v1.md`。**2027-01-01 发现 fullA_v2 把缺失 pctChg 当 −100% 复权，污染 ret_*/fwd_*；2027-01-02 构建最小修复面板 fullA_repair_v1：v6 季度高 25.07%（原 24.82%）、balanced 23.30%（原 22.97%），修复后 ML v1/v2/v3 仍全部低于 v6。信号增强将跳空/日内反转/量价三族聚合+正交化，增量 IC 0.020→0.0323，但纯信号组合 E2 high 仅 4.60%，远输 v6。在不能季度调仓的约束下改月度：E2 high 5.67%，仍远低于 v6 月度 25.14%；混合 H20 high 22.30%（−2.84pp）、H20 balanced 20.12%（+1.08pp），预注册 H1 未成立（H0）。统一评估标准 v1：因子 A 27（独立研究候选，非晋升）、策略 A 0、B 2、B0 4；所有策略无分钟执行验证，白名单仍空；前沿因子层另列 17 因子（A 0/B 2/C 4/D 11，F_all C；F10_high 日线 27.79% vs v6 月度 25.14%，t=1.63、纯 F_all −1.63%、无分钟/OOS；不晋升）。** 旧 `python -X utf8 -m quantlab ...` 入口与既有报告保持不变；`quantlab/deep/*` 为 legacy_trial（v3等失效）。


[沃尔核材单股净夏普](reports/timing/README.md) · [预案](docs/单股夏普预案.md) · [十档盘口对账](docs/十档盘口校验.md)

[沪深京分钟数据与日内查询](docs/分钟数据与复算.md) · 开盘观测、5 分钟路径、逐分钟市场统计与分期对照组

[行情演化与 T+1 仓位](docs/行情阶段.md) · [净值曲线与分阶段诊断](reports/phase/index.html) · `python -m quantlab phase`

[沃尔核材跨股预训练](docs/跨股预训练.md) · [七组模型与执行时机](reports/transfer/index.html) · `python -m quantlab transfer`

[论文方法与沪深实证](docs/论文方法与实证.md) · [61 篇论文与四组实验](reports/papers/index.html) · `python -m quantlab papers --help`

[多周期判断池与转折预警](docs/多周期判断池.md) · [交互评估](reports/evidence/index.html) · `python -m quantlab evidence --help`

[多窗口盘口深度学习](docs/盘口序列评价.md) · [交互评价表](reports/tape/index.html) · `python -m quantlab tape --help`

[多周期信号与盘口语言](docs/多周期与盘口.md) · [盘口回放和仓位结果](reports/signals/index.html) · `python -m quantlab signals --help`

[突破路径与多任务模型](docs/突破路径研究.md) · [分组检验](reports/breakout/index.html) · `python -m quantlab breakout --help`

[沪深日线扩样与沃尔核材复核](docs/扩样研究.md) · [结果图表](reports/expanded/index.html)

[经典形态图册与直接仓位模型](docs/经典形态与策略网络.md)

[沃尔核材 TCN + GRU 仓位实验](docs/沃尔核材深度学习.md)

[沃尔核材动态仓位](docs/沃尔核材动态仓位.md)

[沃尔核材 002130 逐笔成交研究](docs/沃尔核材逐笔研究.md)

[逐笔高级行为研究](docs/逐笔行为研究.md) · `python -m quantlab.behavior_test`

[五档盘口与历史样本](docs/五档盘口.md) · `python -m quantlab book --help`

[高频数据与成交明细](docs/高频数据.md) · 运行 `python -m quantlab hf --help` 查看用法。

近期研究见 [A 股日线纯多因子筛选与留出验证](docs/日线纯多因子研究.md)。运行 `python -m quantlab discover` 可复核本地日线样本。

> A 股 ETF 与核心个股的本地量化研究台：数据同步 → 多维评分 → 市场状态 → 规则化回测 → 因子 IC 诊断 → 离线研究报告；v0.2.0 新增全市场扫描（全 A 股 + 全市场 ETF 当前快照）、近实时监控台（收盘评分 + 盘中行情叠加）、参考组合决策台（雪球公开组合 · PIT 历史调仓系统分析 · 高增长高质量参考策略）、因子库/策略库（**219 因子/9 族/22 文献/5 策略**：23 内置 + Qlib Alpha158 158 + 文献经典 16 + Alpha101 22）与单股 CNN 实验（**002130 沃尔核材**，独立目录 `002130/`：日线实验 → 2026-12-21 晚 60 分钟修订 → **2026-12-22 用 Baostock 从最早可得 2020-01-02 延伸至 2026-12-21 的 5 分钟长历史最终版**（81,072根）`002130/intraday/5min/`，共 59 文件）。

| 项目 | 说明 |
|---|---|
| 版本 | `0.2.0`（`quantlab.__version__`） |
| 运行环境 | Python 3.12；Windows + PowerShell（命令行本身跨平台） |
| 研究对象 | 核心固定观察池：29 只 A 股 ETF、27 只核心个股（共 56 个标的）、5 个宽基指数，基准 510300 沪深300ETF；全市场扫描扩展：沪深北全部 A 股 + 全市场 ETF（当前快照 7,338 只）；实时监控：上述 7,338 只 + 6 个指数（腾讯批量行情轮询）；参考组合：雪球 `一舟轻渡_` 的「高成长价值先锋」ZH3443358（22 只）与「新质策略先锋」ZH3435885（18 只），去重 29 只股票 |
| 定位 | 本地研究与方法验证；**不连接券商、不产生交易指令、不是实盘系统**；实时监控仅为公开行情轮询叠加，不是交易所直连/逐笔或实时交易信号 |

平台分为四层：

- **核心研究系统**：固定 56 只观察池，包含可回测的历史评分、市场状态、两条周频策略、因子 IC 诊断与数据健康检查。
- **全市场扫描扩展（v0.2.0）**：全量名单 → 动态硬过滤 → 质量/估值行业中性初筛 → 候选历史深度评分，只做**当前快照筛选**，不做全市场多年回测。它共享市场状态与总收益价格口径，但样本、权重与分数**不可与核心观察池直接比较**。详见[全市场扫描扩展](#全市场扫描扩展)。
- **实时监控台（v0.2.0）**：`live` 启动本地服务，用腾讯批量行情轮询把最新价格/涨跌/成交额/量能叠加到最近收盘的静态综合分与评级上；页面 5 个标签页、每 2 秒读取 `/api/live`。盘中不重算综合分与历史因子，`live_strength` 只是临时相对观察分，不是交易信号。详见[实时监控台](#实时监控台)。
- **参考组合与决策台（v0.2.0）**：把雪球公开模拟组合「高成长价值先锋 ZH3443358」「新质策略先锋 ZH3435885」的持仓、主理人原话、历史调仓记录，与用户“**高增长高质量**”门槛（营收同比≥15%、净利同比≥20%、ROE 年化≥15%、毛利率≥20%）对齐；提供历史调仓前后 5/20/60 日收益与超额、同行业最多 3 只的高增长高质量候选短名单，以及**集中度触发器与复核清单**。进一步用**点时点（PIT）财报**系统复盘历史调仓（2024Q3–2026Q3 共 11 期、933 行），并把“PIT-GQ 筛选 + 涨多减仓/回撤加仓带 + 不追高 + 降级退出”做成**正式研究策略回测**（2025-03-03 起，85 只参考池，非全市场）。参考组合是雪球模拟组合，非真实交易；所有内容只是研究/条件判断，不是交易信号、目标价或荐股。详见[参考组合与决策台](#参考组合与决策台)与[历史调仓系统分析与高增长高质量参考策略](#历史调仓系统分析与高增长高质量参考策略)。

## 目录

- [项目定位](#项目定位)
- [核心功能](#核心功能)
- [目录结构](#目录结构)
- [环境要求与安装](#环境要求与安装)
- [快速开始](#快速开始)
- [数据源与本地复用](#数据源与本地复用)
- [评分框架](#评分框架)
- [市场状态与仓位系数](#市场状态与仓位系数)
- [回测规则](#回测规则)
- [全市场扫描扩展](#全市场扫描扩展)
- [实时监控台](#实时监控台)
- [参考组合与决策台](#参考组合与决策台)
- [历史调仓系统分析与高增长高质量参考策略](#历史调仓系统分析与高增长高质量参考策略)
- [因子库与策略库（219 因子 / Alpha158 / 文献经典 / 22 文献）](#因子库与策略库含-alpha101-扩展)
- [单股 CNN 实验：002130 沃尔核材](#单股-cnn-实验002130-沃尔核材)
- [策略配置说明](#策略配置说明)
- [报告产物](#报告产物)
- [常见问题](#常见问题)
- [免责声明](#免责声明)

## 项目定位

平台是一个**本地、可复现、口径透明**的 A 股量化研究工具，用来回答一个具体问题：在固定观察池内，把可解释的因子评分与市场环境约束结合起来，按规则每周调仓，历史上会得到什么样的风险收益特征？

- **ETF + 个股双资产**：ETF 用趋势、份额资金、风险、宏观四个维度；个股用质量、估值、趋势、资金、风险、宏观六个维度，权重按资产类型分别设定。
- **研究而非交易**：完成数据同步、多维评分、市场状态判断、规则化回测、因子 IC 诊断、数据健康检查与报告呈现。
- **固定观察池**：`config/universe.json` 中的 29 只 ETF、27 只个股仅用于方法验证，是人工选定的事后样本，存在选择偏差与幸存者偏差，结果不能外推到全市场（见 [方法论](docs/方法论.md)）。
- **全市场扫描扩展**：`fullmarket` 系列命令对沪深北全部 A 股与全市场 ETF 做当前快照的分层筛选与候选深度评分（当前快照 7,338 只名单，144 只股票 + 82 只 ETF 获得深度评分）。它是**筛选工具**而非全市场历史回测；覆盖全市场 ≠ 对全市场都做了历史回测。
- **实时监控**：`live` 只做公开行情轮询与叠加展示，适合观察收盘评分在盘中的表现；不重算综合分、不做自动交易、不提供逐笔/盘口；免费行情可能延迟或缺失。
- **参考组合**：`reference` 是**历史与当前公开数据的描述性分析 + 条件化复核工具**，不是荐股、跟投或收益承诺；“高增长高质量”是用户指定的筛选框架，非平台核心 56 池的综合评分；历史调仓统计非因果、样本小且重叠。
- **非实盘**：不对接券商、不生成委托、不承诺收益。任何分数、组合、回测、实时观察分都只是研究输出，不构成投资建议。
- **单股 CNN 实验**：`cnn --symbol 002130` 是独立文件夹 `002130/` 内的日线可行性实验（60日×38特征 1D-CNN → 未来5日收益）；用户指出“怎么可能是日线”后，先补 `002130/intraday/` 的 **60分钟修订**（Sina 免费分钟K线最多1,023根≈1年；`cnn-intraday`），随后先用用户本地 `D:\pycharm\00沃尔核材\TCN\sz.002130_5min_20260524_021345.csv` 做 5分钟长历史版（截至2026-05-22），再按“延伸到现在/从最早开始”用 **Baostock（adjustflag=2）从最早可得 2020-01-02 重抓至 2026-12-21（81,072根、1,689交易日、统一当前前复权）** 重训 **5分钟长历史最终版**（`cnn-5min`，`002130/intraday/5min/`）。三者均不是新评分维度、不进 `reports/`、不改变核心/参考策略；**最终版弱信号、高回撤、不能交易（延伸后较稳定：Spearman 0.0572、方向49.73%、MDD−40.62%；旧样本+14.24% vs +54.05%保留为不稳定历史）**；日线与60min保留作过程对照。

## 核心功能

| 能力 | 入口 | 说明 |
|---|---|---|
| 数据同步 | `sync` · `repair` · `refresh-prices` · `sync.py` | 观察池、指数、ETF/个股原始日线（含日涨跌幅）、财务、估值、ETF 份额；逐项落库并写 `sync_log`，单项失败不中止整轮同步；`repair` 补全缺失行情，`refresh-prices` 强制刷新并替换价格序列 |
| 多维评分 | `build` · `scoring.py` | 质量、估值、趋势、资金、风险、宏观六类维度；0–100 分、覆盖率、A/B/C/D/NR 评级与标签/风险提示 |
| 市场状态 | `build` · `scoring.py` | 沪深300 趋势、60 日动量、观察池均线宽度、波动率安全度合成 0–100 环境分；进攻/均衡/防御对应仓位系数 1.00 / 0.65 / 0.25 |
| 规则化回测 | `build` · `backtest.py` | 两条周频策略：ETF 多维轮动、个股多因子精选；T+1 收盘成交；含佣金、滑点、个股卖出印花税；全样本/样本内/样本外指标 |
| 因子 IC 诊断 | `build` · `diagnostics.py` | 周频 Spearman Rank IC，覆盖综合分、各维度与各因子；输出 ICIR、t 值、正 IC 占比、有效周数 |
| 全市场扫描（扩展） | `fullmarket sync/build/run` · `fullmarket.py`、`fullmarket_report.py` | 沪深北全部 A 股 + 全市场 ETF 的快照同步、动态过滤、行业中性初筛与候选历史深度评分；输出独立 HTML / Excel / JSON / CSV 共 6 个报告文件 |
| 实时监控（v0.2.0） | `live` / `live --once` · `realtime.py` | 腾讯批量行情轮询（5,583 股票 + 1,755 ETF + 6 指数）叠加最近收盘评分；5 标签页（实时总览 / 核心观察池 56 / 全市场候选 226 / 异动与榜单 / 实时口径）、异动提醒与轮询历史 |
| 参考组合与决策台（v0.2.0） | `reference build` · `reference.py` | 雪球两个公开模拟组合快照 + 历史调仓分析 + 用户「高增长高质量」门槛体检 + 候选池（严格通过 216 只 / 短名单 30 只）+ 集中度触发器/复核清单；决策台共 5 个报告（`reference build` 另同时生成调仓分析 4 + 参考策略 6，合计 15）；`live` 的 `/api/live` 另带 `reference`（29 只）实时行情 |
| 历史调仓系统分析与参考策略（v0.2.0） | `reference build` · `reference_adjustment.py`、`reference_strategy.py` | PIT 财报（公告日严格早于信号日）复盘 4 个桶（GQ/growth_only/quality_only/neither）的权重演化、调仓方向与案例；正式策略（PIT-GQ、Top10、同行业≤3、持有带 90–110%、不追高、次日收盘执行、含成本）输出 4 条净值曲线、当前 10 只信号与调仓历史；新增 10 个报告（调仓分析 4 + 策略 6） |
| 因子库与策略库（v0.2.0） | `library build` · `library.py`、`alpha158.py`、`classic_factors.py`、`alpha101.py` | 统一只读候选注册表：**219 因子/9 族/22 文献/5 策略**（23 内置 F101–F123 + Qlib Alpha158 158 个 Q158 + 文献经典 16 个 LIT + Alpha101 22 个 WQ）；权重口径、核心 IC、公式/方向、参考 PIT 角色；输出 `library.html` 等 **10 个报告**；Alpha158/经典/Alpha101 仅做 IC 诊断、**未进入任何评分权重/回测** |
| 单股 CNN 实验（v0.2.0） | `cnn` / `cnn-intraday` / `cnn-5min` · `cnn_stock.py`、`cnn_intraday.py`、`cnn_5min.py` | 沃尔核材 002130 独立研究文件夹 `002130/`（**59 文件**）：**日线版**（60日×38特征、15,297参数、3seed）；**60分钟修订**（`intraday/`，28特征×24根、9,041参数、3seed，仅1,023根）；**5分钟长历史最终版**（`intraday/5min/`，Baostock **2020-01-02~2026-12-21、81,072根/1,689交易日**、36特征×36根、15,105参数、5seed、cuDNN确定性）；严格时序切分/块IC/对照/成本后简单策略；**均仅可行性实验，不写 `reports/`、不改评分/策略；最终版弱信号、高回撤、不能交易** |
| 数据健康 | `health.py` · `status` | `build` 生成六项检查（含“最近一次主同步批次”，按 `as_of` 截断）与各标的行情新鲜度（写入 `data_health`）；`status` 打印表计数、同步摘要与最新评分概况 |
| 报告 | `build` / `fullmarket build` / `live --once` / `reference build` / `library build` · `reporting.py`、`excel_report.py`、`fullmarket_report.py`、`realtime.py`、`reference.py`、`reference_adjustment.py`、`reference_strategy.py`、`library.py`、`alpha158.py`、`classic_factors.py`、`alpha101.py` | 核心 13 + 全市场 6 + 实时 2 + 参考相关 15（决策台 5 + 调仓分析 4 + 策略 6）+ 因子/策略库 10，共 **46 个正式报告**（`002130/` 独立实验 59 个文件=日线21+intraday38 不计入；另 `data/realtime/history.jsonl` 为实时聚合历史）；另有 canonical 评价页 `wealth.html`（财富结构与制度风险）1 个 |
| 本地浏览 | `serve` / `live` | `serve` 为纯静态服务（无 `/api/live`，实时页仅显示离线快照）；`live` 同时服务整个 `reports/` 与 `/api/live`，默认 `http://127.0.0.1:8767/realtime.html`；核心/全市场/实时与参考组合页 topbar 互有“全市场扫描 / 实时监控 / 参考组合”入口 |

### 财富结构与制度风险评价层（canonical evaluation，不是 alpha）

从“指数收益 ≠ 普通股票收益 ≠ 投资者实际收益 ≠ 风险补偿”出发，系统新增独立评价层（不进入因子注册/白名单、不改生产策略）：

- **页面**：`wealth.html`（全局导航“财富结构”），展示市场广度、行业市值/成交集中度与“翻转”、领先行业切换、已有 L4 候选的市场结构切片、ERP/制度风险溢价、投资者 TWR/MWR、数据缺口；
- **A 层**：`quantlab/wealth/industry.py` 用日线重建全市场自由流通市值，计算 CW/EW/中位数/上涨占比/Top10 贡献（含日度 `top10_contrib`/`top10_share`）、行业 HHI/CR3、20 日成交 HHI、滚动状态/翻转、领先行业切换；**2027-01-01 修复 2020 年数据问题**：行业字段改用静态最新行业近似（每只股票取最新可得 PIT 行业 128 类；2 只缺失用证监会快照补），不再依赖会随财报公告日缺失的 `fullA_v2.industry`，96 个月覆盖率 93.6%–100%，逐月覆盖审计与 `sample_ok` 门禁写入 `industry_coverage_month_end.csv`；**A2 傅里叶周期/补偿探索**：`quantlab/wealth/cycles.py` 做日历日/缺口/月长/趋势/窗泄漏/多重检验/日历效应补偿；结论为补偿后无 BH-FDR 显著峰、仅弱周/双周日历邻近峰，不是择时信号（`docs/市场结构傅里叶周期与补偿_探索.md`）；
- **指标评估**：`quantlab/wealth/indicator_eval.py` 把 13 个 PIT 因子中性 IC 与已有 L4 候选收益按集中度/广度状态切片，并把 HHI 等状态指标作为候选信号做 IC、BH 与 6 个月区块重抽；当前 HHI_mcap 的名义预测力未通过区块重抽，不能当择时信号；
- **B 层**：`quantlab/wealth/erp.py` 提供 `E/P−rf`、E/P 价格/盈利精确桥接、已实现 ERP 工具；`quantlab/wealth/institutional.py` 提供 A-H 溢价工具；**当前缺 10Y 国债/全收益/PIT-TTM/A-H/执法数据，ERP 与制度风险溢价不报数值**；
- **C 层**：`quantlab/wealth/investor.py` 提供 TWR、MWR（XIRR）、behavior gap、收益分布；**账户/申赎数据未入库，未报投资者收益中位数**；
- **D 层**：M2、ETF/平准、居民资产属于独立宏观/政策层，等数据；
- **F 层**：交易基础设施/公平性（托管、接入、增值行情、券商通道、零售执行成本、时延套利、制度使命）；工具 `quantlab/wealth/fairness.py` 与数据契约已接入，本地无消息级/时延数据，不报时延套利占比；
- **G 层**：货币流动性 vs 资本流动性/耐心资本（险资/养老金等长期持仓、净买入、分红+回购−股权融资、久期/考核/偿付能力）；工具 `quantlab/wealth/capital.py` 与契约已接入，本地缺险资分项/净买入/分红融资/M2，不报资本流动性数值；
- **H 层**：市场供给与“四大力量”（IPO、减持、增发/再融资、解禁、做空/退市分开）；工具 `quantlab/wealth/supply.py` 与契约已接入，本地缺发行/减持/再融资/解禁/反向机制数据，不把“尚未大规模”当永久支撑；
- **治理/复跑**：`python -X utf8 -m quantlab.wealth`；`python -X utf8 -m quantlab.standard site` 会重建该页并纳入全局导航；`reports/wealth/layer_status.json` 记录输入契约与缺口；`reports/wealth/INDUSTRY_CONCENTRATION.md` 是 A 层完整报告；
- **文献/架构参考**：`docs/财富与制度风险_文献与架构参考.md`（Qlib、GIPS、市场广度/集中度、法律制度与权益成本、A-H、财富再分配等）。

### 数据新鲜度与自动补数

- **问题与修复**：旧页面曾停在 2026-12-22、数据湖停在 2026-12-21；根因是旧 `ingest_daily` 跳过已完成代码、缺少增量补数、页面截止日硬编码，且 4 个旧入口 Python 文件为 UTF-16 编码导致 `python -m quantlab` 无法运行。现已修复编码、新增全 A 增量抓取（checkpoint+去重+低并发顺序模式）、`quantlab.refresh` 全链路刷新与动态截止日；
- **结果（2027-01-01）**：目标日 2026-12-31；旧平台/全市场/`daily_bars`/`fullA_v2`/`float_mcap`/财富面板/仪表盘主日期全部对齐；`daily_bars` 9,012,385 行 / 5,470 只 / 1,941 交易日，应有 5,470 只、缺失 0；强制全量复跑 18 步 errors=0、stale_keys=[]；仪表盘内嵌数据健康与多条件卡同步到 12-31（TCN 研究卡保留 AS OF 12-22 快照）；
- **已知限制**：12-30 严格公告日（`notice_date+1`）修复后，Eastmoney 的“最新公告日期”对历史报告常为最新重述日，重建使 2019–2020 的 EP/ROE TTM 覆盖为空、`data_quality_gate.json` 报 coverage cliff；需补原始公告日才能恢复早期覆盖，不能用回填掩盖（详见 `docs/TTM前视审计_2026-12-24.md` §6）；
- **A 层口径限制**：行业分类是静态最新近似（历史分类变更不回溯），2019 年映射覆盖率 93.6%，早期 HHI 绝对水平为近似值；覆盖率 <80% 或 <1,000 只的月份会自动清空 HHI，不再展示“单只股票的集中度”；
- **入口**：`python -X utf8 -m quantlab.refresh status`（数据新鲜度）；`python -X utf8 -m quantlab.refresh run`（旧平台+全市场+数据湖+fullA_v2+财富页全量刷新）；
- **自动任务**：`scripts/daily_refresh.ps1`、`scripts/register_daily_refresh.ps1`；已注册工作日 17:30 收盘任务 + 每日 08:30 补漏；幂等，已是最新日期则跳过；
- **状态**：`reports/data_freshness.json` 记录目标日与各存储最新日；`logs/daily_refresh.log` 记录每一步；详见 `docs/数据补全与自动刷新.md`。

### 复合强化策略 v4（分层重建，2027-01-01）

旧 GQ/TCN v2/v4/旧因子复合已被 TTM/Alpha183 审计和严格公告日重建推翻；按“整体感知、层次感知”和**年度/季度变化**重新建立分层复合策略（`quantlab/pipeline/composite_enhance_v4.py`）：

- **修订（2027-01-01）**：审计发现三处实现错误——FDR 条件 `&`/`>=` 优先级错误、BH q 值还原时重复映射、持有期未来收益被 `eligible_ic` 过滤后错误置 0——均已修复并重跑；**PR #77 原来的 +32.52%/7.29% 等数字作废**。同日又修正多周期收益口径（旧月末 fwd_20 连乘→日 fwd_1 复利的精确区间总收益），**上一版 v4/v5/v6 多周期数字全部作废**。修正后每期只选 2–5 个通过 FDR 的因子（hybrid 3–5 个），季度选因子+季度调仓仍是样本内最好。
- **层次**：L0 制度/供给/长期资本背景（G/H 数据缺失，不编造信号）→ L1 A 层市场状态（HS300 趋势 + 全 A breadth20）→ L2 五大家族候选、每族最多取一个通过 FDR 的最优因子、状态条件化 → L3 top300 float_mcap 大盘代理池、top50、市值加权、单票≤5%/行业≤20%、每行业≤10 只 → L4 F 成本 7.5/12.5bp + 2×压力（按信号日收盘，精确区间总收益，非严格 T+1）→ L5 2023 段/2024–2026 后验/6 变体 trial/DSR。
- **三种节奏**：年度选因子+年度调仓、**年度选因子+季度调仓（原设计主候选，修正后不是样本最优）**、季度选因子+季度调仓（修正后样本内最优）；各自有 base 与 enhanced（风险暴露 1.0/0.75/0.5）两版。
- **修正后结果**：样本内最好 `quarterly/base` 2023Q1–2026Q4 累计 **+21.83%**、年化 5.06%、Sharpe 0.39、期末回撤 −6.15%；相对 HS300 季均 +0.85%（t=0.50，区块重抽 p=0.607）。原设计主候选 `annual_update_quarterly/base` 累计 **+14.50%**、年化 3.44%、Sharpe 0.26、期末回撤 −9.10%、相对 HS300 季均 +0.43%（t=0.22，p=0.831），2023 段 −0.53% vs HS300 −11.38%。同期 HS300 +2.95%、同池 top300 等权 +4.35%。**不显著、无干净 OOS、2024 贡献大、部分家族方向为负向训练结果、DSR=0（16 季变体）；不进白名单、不改生产。** 完整口径、修订说明与下一步见 `docs/复合强化策略_v4_系统重建.md`，结果文件 `reports/composite_enhance_v4.json`、`reports/composite_enhance_v4_trades.csv`、`reports/composite_enhance_v4_selections.csv`；因子页/标准台已接入。更高年化的多周期版本见下段 v5。

### 复合强化策略 v5（多周期高年化，2027-01-01）

在 v4 分层骨架上，按“周期不一定是 1–12 个月”和“要一个年化高的”继续做多周期增强（`quantlab/pipeline/composite_enhance_v5.py`）：

- **修订（2027-01-01）**：与 v4 共享的三处错误一并修复（FDR 优先级、BH q 映射、前向收益过滤）；**初版 27.23%/22.89%、上一版 24.75%/23.54% 等数字均作废**。同日改为日 fwd_1 复利的精确区间总收益并重算月度路径；以下为修正后结果（季度高年化月度路径回撤 −7.36%、期末 −7.17%）。
- **改了什么**：因子族收窄为 **value + low_risk**（每族最多 3 个通过 FDR 的因子、等权、原始 IC、不做行业中性；每期实际选 4–6 个）；年度选因子；top300 float_mcap 大盘代理、top30、市值加权；两档集中度 **high（单票≤10%、行业≤50%，每行业≤15 只）** 与 **balanced（单票≤5%、行业≤20%，每行业≤6 只）**；覆盖 1M/3M/6M/12M/24M；不做权益择时（exposure 恒 1.0），A 状态仅用于因子选择与分段归因。
- **高年化候选 `quarterly_high`**：2023Q1–2026Q4 累计 **+105.46%**、年化 **19.72%**、Sharpe **1.40**、期末回撤 **−7.17%**、月度路径回撤 **−7.36%**；同期 HS300 +2.95%、同池 top300 等权 +4.35%；相对 HS300 季均 +4.27%（t=1.67，区块重抽 p=0.062），相对池 +4.18%（t=1.54）；2×成本后累计 +101.75%。
- **均衡候选 `quarterly_balanced`**：累计 **+104.80%**、年化 **19.63%**、Sharpe 1.27、期末回撤 **−5.66%**、月度路径回撤 **−6.74%**；相对 HS300 季均 +4.28%（t=1.81，p=0.066）。修正后高年化只比均衡高约 0.09pp，且高年化回撤更大，集中度上升没有换来有意义的补偿。
- **多周期**：高年化档年化 monthly 18.57% / quarterly 19.72% / semi_annual 17.47% / annual 18.26% / two_year 15.66%；均衡档 15.19% / 19.63% / 19.00% / 17.23% / 13.13%。annual 仅 4 点、two_year 仅 2 点，不构成稳健性证明；annual/two_year 的期末回撤 0% 是假象，月度路径回撤分别为 −12.83%/−8.61%（high）与 −14.30%/−18.77%（balanced）。
- **收益来源与代价**：主要是价值+低波（银行/金融/防御）多年度风格周期；高年化档银行平均 **41.5%**（9.4%–50%）、金融合计 53.4%，均衡档银行 18.6%、金融 34.4%；2024 年贡献最大（high +44.76%）；2023 段只有 4 个季度且设计受全样本影响；2024–2026 是后验，无干净 OOS；DSR 0.001/0；2022/2023 各选 4 个因子且全部 q≤0.10，2024/2025 无因子通过（家族 fallback，6 个，q 0.265–0.880）；短于 1 个月的周期在 A2 傅里叶审计中没有稳健结论。执行按信号日收盘（精确区间总收益，非严格 T+1）；修正后缺失为 0；静态行业、top300 代理、无涨跌停/停牌/冲击/容量、HS300 为价格指数。
- **定性**：**研究候选、非已验证 alpha、不进白名单、不改生产**。完整数据、周期矩阵、集中度与失效条件见 `docs/复合强化策略_v5_多周期与高年化.md`；结果文件 `reports/composite_enhance_v5.json`、`reports/composite_enhance_v5_trades.csv`、`reports/composite_enhance_v5_selections.csv`；因子页/标准台已接入。
- **可视化**：`reports/composite_enhance_v5.html`（首页/全站导航“v5多周期”）展示月度净值、月度路径回撤与 HS300 对比、1M–24M 周期年化/回撤矩阵、分年收益、银行/金融行业暴露、最新持仓、因子选择历史与验证边界；静态预览 `reports/composite_enhance_v5_preview.png`；由 `python -X utf8 -m quantlab.standard v5viz` 生成，`standard site` 自动重建。

### 复合强化策略 v6（集中度增强，2027-01-01）

回应“全面提升收益率”：**因子引擎与 v5 完全相同**（value+low_risk、每族最多 3 个通过 FDR 的因子、年度重选、同一 FDR/成本/调仓日），只系统测试投资组合构造——股票池 top300→**top250**、high 单票/行业 10/50→**20/80**、balanced 5/20→**10/35**；60 组构造网格已披露，**没有使用杠杆**。**2027-01-01 口径修正：**旧版把月末 fwd_20 连乘当多周期收益，旧 31.10%/27.07% 已作废；以下为日 fwd_1 精确区间总收益重算后的结果。

- **季度高年化 `quarterly_high`**：2023Q1–2026Q4 累计 **+142.76%**、年化 **24.82%**、Sharpe 1.77、月度路径回撤 **−6.06%**（期末 −5.66%）；v5 high 为 19.72% / −7.36%，**Δ+5.10pp**；相对 HS300 季均 +5.36%（t=1.95，boot p=0.013）；2×成本后 +138.81%；分年 **2023 +18.07%、2024 +47.26%、2025 +21.64%、2026 +14.78%**。
- **季度均衡增强 `quarterly_balanced`**：累计 **+128.67%**、年化 **22.97%**、Sharpe 1.44、月度路径回撤 **−5.94%**；v5 balanced 为 19.63% / −6.74%，**Δ+3.34pp**；相对 HS300 季均 +5.02%（t=1.96，p=0.023）。
- **全面性**：5 个周期 × 2 档共 10 个 v6 变体年化全部高于 v5 对应变体：high 23.80/24.82/23.38/24.51/20.20%（1M/3M/6M/12M/24M），balanced 17.42/22.97/22.87/20.41/16.04%。路径回撤除 `two_year_high` 从 −8.61% 变为 −12.15% 外，其余 9 个改善；分年上 high 每年都提高，balanced 2024 为 47.15% vs v5 47.35%，基本持平、略低 0.20pp。
- **代价**：这是**集中度换收益**，不是新 alpha。高年化档平均银行 **55.5%**、金融 **64.9%**（v5 high 41.5%/53.4%），最大单票 20%/行业 80%；均衡增强档银行 31.3%、金融 47.7%，最大单票 10%/行业 35%。没有杠杆；2023 段仍只有 4 季且设计受全样本影响；2024 仍贡献最大；无干净 OOS。
- **不稳健**：DSR 用 70 trials（10 变体 + 60 网格）季度档 **0.000**；仅按 10 变体计高年化季度 DSR 0.013。60 网格 + 邻域/因子频率/加权敏感性仍有明显选择偏差；修正后网格最高为 u220/25-90 约 26.29%，v6 未取最高点。**研究候选、不进白名单、不改生产**。
- **部分调仓/缓冲带研究**：回应“不是所有都要调”，测试了 weekly/monthly/quarterly review、缓冲带 B、只换掉出者（权重保留）与目标权重再平衡。结论：缓冲带能明显降低高频全重建的换手并提高其净收益（周频全重建 20.75% → B=45 target 27.07%），但 B=45 是孤立峰值且回撤更大；纯 partial 不重置权重更差；修正口径下没有稳健超过季度主策略的更高频方案。详见 `docs/复合强化策略_部分调仓与缓冲带.md`、脚本 `scripts/composite_buffer_study.py`、结果 `reports/composite_enhance_buffer.json`。
- **更高频过渡/部分调仓研究**：回应“更高频过渡部分调仓，因为实际上是择时”。季度目标拆分到未来 N 个交易日：N=2–5 年化 **25.6%–25.8%**（即时 24.80%），成本/换手几乎不变；但延迟启动变差（N=10 延迟 20 天 22.58%），平衡档 N=20 低于即时（22.66% vs 22.94%）；部分调仓 α<1 只对噪声大的周频 full 有帮助（23.00% vs 20.75%），缓冲带 B45/B60/B35 都是 α=1 最好。**结论：没有高度可靠/可外推的择时信号。** 分批执行只是执行价格摊平，不是择时 alpha；v5/v6 的 A 层市场状态只用于因子条件化与归因，exposure 恒为 1.0，不做仓位择时；平台旧核心评分体系另有环境分→仓位系数（1.0/0.65/0.25），但属于旧研究台、旧策略回测弱（ETF 轮动 CAGR −6.82%、个股多因子 +3.76%）且未验证，不能算高度可靠择时信号；早前短周期/傅里叶检查也没有稳健的 <1M 可交易周期。详见 `docs/复合强化策略_高频过渡与部分调仓.md`、结果 `reports/composite_enhance_transition.json`、脚本 `scripts/composite_buffer_study.py transition`。
- **横截面机器学习选股研究（v6 约束，2027-01-01）**：**先更正：平台并非没有学习型研究，已有 crossmarket 横截面 ML（2020–2026；Ridge/LightGBM/门控网络/排名融合；融合组合成本/容量后年化 16.08%、Sharpe 0.701）。** 本轮在 v6 同一 top250/top30/市值权重/行业上限/季度调仓/成本下，对比 Ridge、HistGradientBoosting、MLP 和等权排名融合；ML 月度 OOS IC 为正（GBDT 0.096、Ridge 0.085、融合 0.084、MLP 0.033），但 8 个 ML 策略全部低于同档 v6：预注册主比较 fusion_high 年化 **14.46%** vs v6 high **24.82%**；事后最好的 GBDT high 18.90%，仍少 5.92pp（2024–2026 累计 111.13% vs v6 105.60%，但 2023 年 −5.34% vs +18.07%）；均衡档 ML 2.34%–10.59% vs v6 22.97%。DSR(8) 0.000–0.001；2027 保留为前瞻检验。详见 `docs/横截面机器学习选股研究.md`、预注册 `docs/横截面机器学习选股研究_预注册.md`、结果 `reports/ml_selection_study.json`。可视化 `reports/ml.html`（首页/全站导航“ML选股”，静态预览 `reports/ml_selection_preview.png`）；由 `python -X utf8 -m quantlab.standard mlviz` 生成，`standard site` 自动重建。
- **因子库增强 + 横截面 ML v2（更宽信息集，2027-01-01）**：回应“还有因子库增强”。新增 **全 A 月度 Alpha158 158 项 + 公告时点 6 项**（`data_lake/factors/fullA_ext_v1/`；截断审计通过；2020–2026-11 全 A 月度审计）。158 项 Alpha158 中 **117 项**通过预注册候选规则，但控制既有 32 因子后的增量 IC 均值 −0.0016；公告时点 **0/6** 候选；注册表 917→923、白名单仍空。ML v2 按预注册在每折 trailing 24m top250 IC 上每子族取 5 个 Alpha158（共 29 个）+ 6 公告 + 32 既有 + size = 68 特征；**预注册主比较 fusion_high 年化 12.60% vs v6 high 24.82%**；GBDT 9.20%、Ridge 10.77%、MLP −3.59%；8 个策略全部低于 v6，也全部低于 v1（fusion 14.46%、GBDT 18.90%）。月度 IC 部分上升（Ridge 0.1074、融合 0.0886）但仍未转化为组合超额；DSR 全 0。详见 `docs/因子库增强_Alpha158与公告时点.md`、`docs/横截面机器学习选股研究_v2_宽信息集.md`、`reports/factor_library_ext_v1.json`、`reports/ml_selection_ext_study.json`；不晋升、不改 v6。
- **全因子导入与选强（691→30，ML v3，2027-01-01）**：回应“导入全部因子然后选强”。923 条目录中可复现的 **691 个**全 A 月度因子全部接入：既有 32 + Alpha158 158 + 公告 6 + **Alpha360 360** + **用户 Alpha/PV 107** + **Alpha101 22** + **派生 6**；其余 **232 条**（缺公式/数据 199、经典 16 核心池口径、旧平台 15、Alpha17 未审计、Alpha183 禁用）未导入并逐条登记。Alpha360/Alpha101/派生 6 的 5 股×2 cutoff 截断重算通过；用户引用既有样例审计。候选规则（覆盖≥80%、|IC|≥0.01、BH q≤0.10、两子期同号）过 **613/691**，但规则太宽、候选≠强；增量 IC 最高为 gap_open_20 +0.0197（t=5.32）、VWAP0 +0.0185、OPEN0 +0.0184。**ML v3** 按预注册每折用 trailing 24 个已到期训练月 top250、|IC| 排序 + 平均相关去重，最多 30 个 + size；四折均未 fallback、共 82 个唯一因子。预注册主比较 **fusion_high 年化 10.47% vs v6 high 24.82%**；GBDT 18.74%（事后最好，仍少 6.08pp）、Ridge 12.02%、MLP −2.87%；**8 个策略全部低于 v6**；均衡档最好 GBDT 15.13% vs v6 22.97%。选强基本按 |IC| 走，增量 IC top20 仅 wq014 入选；平均去重过弱；月度 IC（Ridge 0.0753、GBDT 0.0722、融合 0.0738）仍低于 v2。**重大数据缺陷：fullA_v2 把缺失 pctChg 当 −100% 复权，审计样本 ret_250 < −50% 有 14,932 行；既有 6 个 ret_* 因子带缺陷，新因子/派生6已修正，v6/ML v3 的既有 32 因子仍受影响。** 不晋升、不改 v6；详见 `docs/全因子导入与选强.md`、`reports/all_factor_audit_v1.json`、`reports/ml_selection_all_study.json`。
- **fullA 复权修复与基线重跑（2027-01-02）**：针对 fullA_v2 缺失 pctChg 被 `greatest(1+NULL/100,1e-6)` 当成 −100% 复权的问题，构建最小修复面板 `fullA_repair_v1`（本地，仅替换 ret_1/5/20/60/120/250 与 fwd_1/5/20/t1，用 `coalesce(pctChg,0)`；38 个非替换列哈希一致；9,012,385 行）。验证：fwd_1<−50% 全样本 12,246→89（剩余 89 行为 ineligible 的真实次日极端变动），eligible 月末 fwd_1<−50% 123→0；审计样本 ret_250<−50% 14,932→6,351、ret_20 815→80。**v6 修复后：quarterly_high 25.07%（原 24.82%，+0.25pp）、quarterly_balanced 23.30%（原 22.97%，+0.33pp），top30 名单/权重逐季不变；2023 年分别 18.07%→19.03%、18.17%→19.44%，2024–2026 不变。** 修复后 ML：v1 fusion/GBDT 15.04%/16.38%，v2 13.96%/15.97%，v3 14.86%/18.76%；**8 个策略仍全部低于同口径 v6**；691 审计候选 613→612（PV_volume_change_5 掉出），增量 IC 强项仍是 gap_open_20/OPEN0/VWAP0。不晋升、不改 v6、白名单仍空；已发布 fullA_v2 结果保留为带缺陷历史基线。详见 `docs/fullA复权修复与基线重跑.md`、`reports/fullA_repair_v6.json`、`reports/all_factor_audit_repair_v1.json`。
- **信号增强：隔夜跳空/日内反转/量价（2027-01-02）**：把 `gap_open_20`、`PV_open_gap_1`、`OPEN0`、`VWAP0`、`SUMP20`、`wq006`、`wq014`、`Alpha136`、`Alpha42`、`Alpha54` 与 4 个新日线增强信号（`gap_vol_adj_20`、`gap_persistence_20`、`intraday_weak_20`、`open_vol_corr_20`）做三族聚合、近重复去重、对既有 32 因子+size 的正交化。**主端点信号层成功：E2 增量 IC 0.0323（t=6.64，早期 0.0290/晚期 0.0348）> 原始等权 0.0230、仅正交化 0.0271、族聚合未正交化 0.0270、上一轮最佳单因子 0.0196；4 新信号 5 股×2 cutoff 因果重算通过（max_abs 5e-15）。** 但**纯信号组合失败**：v6 同构造下 E2 high 4.60%/balanced 3.20%（E1 9.62%/7.88%）vs v6 25.07%/23.30%；换手 1.66、回撤 −28%、DSR 全 0。结论：信号独立性变强，但直接做 top30 策略远不如 v6；下一步应预注册 v6+E2 叠加/ML v4 特征集成。详见 `docs/信号增强_隔夜跳空与日内反转量价.md`、`reports/signal_enhance_study.json`。
- **月度信号重跑（不能按季度，2027-01-02）**：只把调仓频率从季度改为月度（48 期；信号/权重/正交化/池/成本不变；v6 月度基准 25.14%/19.04% 核对 0 差异）。E2 high 年化 **5.67%**（季度 4.60%）、月度胜率 **50.0%**（季度 37.5%）、中位数 +0.02%（季度 −0.92%），但 PF 1.34、盈亏比 1.34、MDD −25.53%、2023/2026 仍为负，仍低于 v6 月度 19.47pp；E1 high 9.40%、B0_raw high 15.17%；信号策略月度总成本 7.85%–8.58%（v6 4.04%）；DSR（8/110）全 0（trial 102→110 为计数更正）。详见 `docs/混合增强与统一评估标准.md`、`reports/signal_enhance_monthly_study.json`。
- **混合增强 v6×E2（月度，2027-01-02）**：`Hybrid_w=(1−w)·rank(v6)+w·rank(E2)`，w=10/20/30%，主候选 H20。**H20 high 22.30% vs v6 25.14%（−2.84pp；Sharpe 1.27 vs 1.37；胜率 66.7% vs 62.5%；PF 3.31 vs 3.62；MDD −10.24% vs −8.48%；2×成本 20.64%）**；**H20 balanced 20.12% vs 19.04%（+1.08pp）**；H10 high 25.12%（−0.02pp，Sharpe 1.43）、H10 balanced 20.16%（+1.12pp）；H30 两档均低于 v6。w=0 的全部 48 月 picks 相同、最大权重差 0、年化复现 25.14%/19.04%。预注册 H1 不成立（H0）；不调 w、不改 v6；DSR（6/116）全 0。详见 `docs/混合增强与统一评估标准.md`、`reports/hybrid_enhance_study.json`。
- **统一评估标准 v1（2027-01-02）**：因子 691 个：G1 577、G2 37、A 级独立研究候选 **27**、S 0（G1 很宽，独立增量才是约束；A 含重复项，未做全两两去重）；策略 50 个：A **0**、B 2（H10/H20 balanced）、B0 4（v6 基准）、C 44；P1 6、P2 21、P3 0、P4 0；**无晋升、白名单仍空**。新增 P4 分钟执行附加门槛：当前完整 P4 仍 0/50，42 个策略已有截至 2026-11-30 的聚焦分钟部分证据（月度 47/48、季度 15 完整季+Q4 部分）；v6 季度对账 27.16%/25.23% vs Codex 27.19%/25.25%，H20 high 24.55% vs v6 月度 high 28.95%（−4.40pp），H20 balanced 22.41% vs 21.33%（+1.08pp），H10 high 28.35% vs 28.95%（−0.60pp），全部 ML/信号仍低于同频 v6；完整 16 季/48 月仍不可得，不能晋升。Codex 快照 `reports/minute_evidence_v1.json`，本轮聚焦回放 `reports/minute_focus_study.json`。Codex #101（美股→A股10:00参考时钟）、#102（严格停牌/收益窗口）与 #100（归档检查）已合入 main，但 #102 严格面板未应用到本轮结果，也不能替代 A 股分钟执行回放。详见 `docs/混合增强与统一评估标准.md`、`reports/evaluation_standard_v1.json`、`reports/evaluation_standard_v1_strategies.csv`。2027-01-02 另增**独立前沿因子层**（17 因子 A 0/B 2/C 4/D 11；F_all C；F_passed 未构造；F10_high 日线 27.79% vs v6 月度 25.14%，t=1.63、纯 F_all −1.63%、无分钟/OOS，不晋升）；不改上述 691/50 计数，详见 `docs/前沿因子库升级_v1.md`。
- **分钟级现金账本扩展（2027-01-02）**：`python -X utf8 -m quantlab.pipeline.minute_focus_replay --scope all --workers 4` 从外部固定 1 分钟档案按行组抽取 451 只目标、990 个交易日、174 个分片（0 失败、5.34m 有效分钟行），复用 v5 现金账本回放 42 个精确策略（H10/H20/H30 6 + 信号月度 8 + 修复后 ML 24 + v6 4），并对 18 个主比较追加 2×费用/1% 参与率压力。结果：v6 季度对账 27.16%/25.23% vs Codex 27.19%/25.25%；H20 high 24.55% vs v6 月度 high 28.95%（−4.40pp）、H20 balanced 22.41% vs 21.33%（+1.08pp）、H10 high 28.35% vs 28.95%（−0.60pp）、H10 balanced 22.50% vs 21.33%（+1.17pp）；全部修复后 ML 与信号仍低于同频 v6。月度 47/48、季度 15 完整季 + Q4 部分（档案只到 2026-12-10），**42 个策略为 P4 部分证据、完整 P4 仍 0/50，无晋升、白名单空**；2×费用/1% 参与率下 36 个压力账户全部为正。报告 `docs/分钟级执行回放_扩展.md`、`reports/minute_focus_study.json`、`minute_focus_results.csv`、`minute_focus_compare.csv`、`minute_focus_vs_v6.csv`。
- **前沿因子库升级 v1（2027-01-02）**：按预注册将 17 个隔夜/日内、量价与市场残差风险因子做成独立因果月度面板（83 月、351,223 eligible 行；截断复算最大差异 7.1e-15），与全 691 因子逐月去重，并做既有 32+规模 / 再加前 30 增量因子双重控制。结果：**A 0、B 2（`F_intraday_ret_20`、`F_ivol_market_20`）、C 4、D 11**；新颖性 15/17；`F_all` 原始 IC +0.0339、t 3.04 但 G2a t 0.80、G2b t −0.80，评级 C；`F_passed` 未构造。`F10_high`（10% `F_all` 叠加 v6 月度）日线收盘近似 **27.79% vs v6 月度 25.14%（+2.65pp；Sharpe 1.53 vs 1.37；MDD −6.39% vs −8.48%；2×成本 26.46% vs 23.88%）**，按事前 CAGR+Sharpe 规则通过；但月度差 t=1.63、纯 `F_all` **−1.63%/MDD −49.90%**、`F_all` 不独立、DSR 0、无 2027 OOS、无分钟 replay；F10 日线不能与 v6 月度分钟 28.95% 直接比较。**不晋升、不改 v6、不改 691/50 计数、白名单空**。报告 `docs/前沿因子库升级_v1.md`、预注册 `docs/前沿因子库升级_预注册.md`、结果 `reports/frontier_factor_study.json`、`reports/frontier_portfolio_study.json`；论文库 61→85 篇。
- **基本面数据补全 v1（2027-01-02）**：`python -X utf8 -m quantlab.pit_finance_ext --stage fetch --workers 3`（31 季度×3 表，93/93 成功）→ `--stage curate` → `python -X utf8 -m quantlab.pipeline.pit_fill --stage audit`。补齐全 A 资产负债表 **151,399** 行、现金流 **154,763** 行、已实施分红 **28,041** 条（均 31 季、2019Q1–2026Q3）；5 个 PIT 因子 **A 1（`accruals`）、B 0、C 2、D 2**；`accruals` 是独立研究候选，不是策略、不晋升；`dividend_yield`/`payout_ratio` 为 C，`asset_growth`/`debt_ratio` 为 D。**SUE、真实 float_mktcap、历史 PIT 行业、44 只退市、严格 first-release PIT 仍缺**；既有 691/50、v6、白名单不变。报告 `docs/基本面数据补全_v1.md`、预注册 `docs/基本面数据补全_预注册.md`、结果 `reports/pit_fill_study.json`、`reports/pit_fill_audit.csv`。
- **质量因子强化 v1（2027-01-02，负结果）**：针对当前最强 v6 value+low_risk 簇，吸收 Novy-Marx (2013)、Fama-French (2015)、Cooper-Gulen-Ion (2024)、Thomas-Zhang (2002)、Piotroski (2000) 等顶刊机制，构建 6 个质量/盈利/投资分解因子并审计：全部 **D**；`F_quality` D（IC +0.0081、t 0.77）；Q10_high 22.43% vs v6 25.14%（−2.71pp）；Cycle 2 探索 accruals tilt A10_high 24.35%（−0.79pp）、core quality C10_high 22.91%（−2.23pp），仅 C10_balanced +0.34pp（t 0.21，噪声）；DSR（4/130）全 0。**v6 仍最强；最强簇没有被系统性增强；不晋升、不改 691/50、白名单空。** 报告 `docs/质量因子强化_v1.md`、预注册 `docs/质量因子强化_预注册.md` / `_v2_预注册.md`、结果 `reports/quality_v2_study.json`、`reports/quality_cycle2_portfolio_study.json`；论文库 85→90 篇。
- **accruals 信号增强 v1（2027-01-02，负结果）**：围绕唯一 A 级新因子 `accruals` 做 TTM、年度（平均资产）、每股/账面、应计/营收四个构造增强并独立重审：**A 2（`accruals_ps`、`accruals_sales`）/ B 0 / C 0 / D 2（`accruals_ttm`、`accruals_annual`）**；TTM/Annual 受现金流公告日滞后与早期覆盖不足拖累（早期覆盖 58.98%/26.90%）。四个 10% v6 月度 high tilt 全部失败：TTM10 22.99% vs 25.14%（−2.15pp）、Annual10 −5.01pp、PS10 −6.77pp、Sales10 −8.39pp；DSR（4/134）全 0；w=0 精确复现；原始 A10_high 24.35%（−0.79pp）仍是最好的 accrual tilt 且同样未过。**A 级因子≠组合增量；v6 仍最强；不晋升、不改 691/50、白名单空。** 报告 `docs/accrual信号增强_v1.md`、预注册 `docs/accrual信号增强_预注册.md`、结果 `reports/accrual_enhance_study.json`、`reports/accrual_enhance_portfolio_study.json`。
- **调仓可视化**：`reports/rebalance.html`（首页/全站导航“调仓可视化”）：v6 季度主策略逐季换手/换入只数时间线、频率×缓冲带收益矩阵、年化 vs 年化换手散点、partial vs target、2023–24/2025–26 分年对照，以及“更高频过渡：分批执行与部分调仓”一节；静态预览 `reports/rebalance_preview.png`；由 `python -X utf8 -m quantlab.standard rebalanceviz` 生成，`standard site` 自动重建（当前 16 页）。
- **文件**：报告 `docs/复合强化策略_v6_集中度增强.md`；结果 `reports/composite_enhance_v6.json`、`_trades.csv`、`_selections.csv`；可视化 `reports/composite_enhance_v6.html`（导航“v6集中增强”，静态预览 `reports/composite_enhance_v6_preview.png`）；由 `python -X utf8 -m quantlab.pipeline.composite_enhance_v6` 与 `python -X utf8 -m quantlab.standard v6viz` 重建。

## 目录结构

```text
系统量化研究平台/
├─ 002130/                  # 沃尔核材单股 CNN 独立研究文件夹：日线 21 + intraday 38（60min 18 + 5min 14 + 6 数据）= 59 文件，不计入 reports/docs
│  ├─ intraday/             # 分钟级过程：Sina 60min 18 文件（data 6/models 3/reports 5/figures 2/README/config）
│  │  ├─ data/              # 6 个 5min 相关数据：002130_5min_long_2020_2026.csv（Baostock全量81,072根）、002130_5min_baostock_20200102_20261221.csv（原始全量）、002130_5min_user_20200102_20260522.csv（旧用户原档）、baostock_002130_5min_20260525_20261221.csv（补抓段）、features_5min_long.csv（36特征×81,072根）、002130_1min_20260522.csv（单日240根）
│  │  └─ 5min/              # 5分钟长历史最终版 14 文件（README/config、models 5、reports 5、figures 2）
├─ config/
│  ├─ universe.json          # 核心固定观察池：29 只 ETF、27 只个股、5 个指数、基准与状态指数
│  ├─ strategy.json          # 核心评分权重、市场状态、回测、同步与报告参数
│  ├─ fullmarket.json        # 全市场扫描：过滤阈值、初筛/深度权重、ETF 纳入/排除关键词、报告展示条数
│  ├─ reference_portfolio.json # 参考组合配置：雪球组合、用户高增长高质量门槛、集中度阈值
│  ├─ reference_strategy.json  # 参考策略配置：PIT门槛、Top10/行业≤3、持有带90–110%、不追高、成本
│  └─ factor_literature.json  # 22 条因子文献记录：引用/链接/主题/核心结论/映射/警告（library 读取）
├─ data/
│  ├─ quant.db               # 本地 SQLite：核心表 + 全市场 fm_market / fm_history / fm_scores / fm_sync_log / fm_meta
│  ├─ realtime/
│  │  └─ history.jsonl       # 实时轮询聚合历史（每次轮询的广度/行情时间/异动数；滚动截断）
│  └─ reference/             # 参考组合本地数据（6 个文件；reference build 离线读取）
│     ├─ xq_zh3443358_portfolio_2026-12-21.json  # 高成长价值先锋快照（22 只持仓/权重/主理人原话）
│     ├─ xq_zh3443358_rebalances.json            # 高成长价值先锋 334 条唯一调仓事件
│     ├─ xq_zh3435885_portfolio_2026-12-21.json  # 新质策略先锋快照（18 只）
│     ├─ xq_zh3435885_rebalances.json            # 新质策略先锋 155 条唯一调仓事件
│     ├─ ref_daily_prices.csv                    # 85 只股票复权日线（85,283 行，2022-09-15 ~ 2026-12-21）
│     └─ ref_fundamentals_history.csv             # 85 只 PIT 财报（2024Q3–2026Q3，11 期，933 行）
├─ quantlab/
│  ├─ __init__.py            # 版本号（0.2.0）
│  ├─ __main__.py            # python -m quantlab 入口，调用 cli.main
│  ├─ cli.py                 # sync / build / pipeline / repair / refresh-prices / fullmarket / live / reference / library / serve / status
│  ├─ config.py              # 配置加载、项目路径、观察池与 fullmarket.json 读取
│  ├─ db.py                  # 核心 SQLite 表结构、upsert、同步日志（含 pct_chg 列自动迁移）
│  ├─ utils.py               # JSON 安全转换、百分比格式化等
│  ├─ sync.py                # 核心数据同步编排（东财 → 腾讯原始价 + 新浪复权事件备用链）
│  ├─ scoring.py             # 总收益价格指数、因子面板、准入、维度分、综合分、市场状态与目标权重
│  ├─ backtest.py            # 周频回测、资金记账、成本与绩效指标（总收益口径）
│  ├─ diagnostics.py         # 周频 Rank IC 诊断
│  ├─ health.py              # 核心数据健康检查与新鲜度
│  ├─ reporting.py           # 核心报告数据组装，生成 HTML / Markdown / JSON / CSV
│  ├─ excel_report.py        # 生成 研究日报.xlsx
│  ├─ fullmarket.py          # 全市场名单/快照/过滤/初筛/候选历史/深度评分与 fm_* 表
│  ├─ fullmarket_report.py   # 全市场报告：full_market.html、全市场扫描.xlsx、JSON/CSV、数据质量检查
│  ├─ realtime.py            # 实时监控引擎：腾讯批量行情轮询、静态评分叠加、live_strength、异动、/api/live
│  ├─ reference.py           # 参考组合：高增长高质量体检、历史调仓统计、候选池、集中度触发器、参考报告
│  ├─ reference_adjustment.py # PIT 历史调仓系统分析：4桶权重/资金流/阶段/案例/生命周期 → 4 个报告
│  ├─ reference_strategy.py  # 高增长高质量参考策略回测：PIT筛选、持有带、成本、净值与信号 → 6 个报告
│  ├─ library.py             # 统一因子库/策略库：219因子/9族/22文献/5策略、权重/IC/公式、library.html
│  ├─ alpha101.py            # Alpha101 首批 22 个公式化因子本地近似实现 + 股票/ETF 分域 IC
│  ├─ alpha158.py            # Qlib Alpha158 全 158 个量价特征本地近似实现 + 股票/ETF 分域 IC
│  ├─ classic_factors.py     # 文献经典 16（LIT-01–LIT-16）：PIT财务/估值与价量/风险/流动性 + IC
│  ├─ cnn_stock.py           # 日线 CNN 实验（002130）：38特征×60日、3seed、时序切分、策略回测 → 独立 002130/
│  ├─ cnn_intraday.py        # 分钟级修订（002130）：Sina 5/15/30/60分钟K线、60min 28特征×24根、9041参数、3seed → 002130/intraday/
│  ├─ cnn_5min.py            # 5分钟长历史最终版（002130）：Baostock 2020-01-02~2026-12-21 共81,072根、36特征×36根、15,105参数、5seed → 002130/intraday/5min/
│  └─ providers/
│     ├─ __init__.py
│     ├─ eastmoney.py        # 东方财富公开行情（原始价/涨跌幅/成交额）与数据中心接口
│     ├─ tencent.py          # 腾讯未复权原始价备用源 + 全市场批量行情（qt.gtimg.cn）
│     ├─ sina.py             # 新浪复权事件（ETF 份额折算重复事件归并到除权日）+ 新浪 K 线/ETF 列表
│     ├─ fullmarket.py       # 沪深北交易所名单、新浪 ETF 列表、东财快照、腾讯批量行情、ETF 分类
│     ├─ local_etf.py        # 复用 A股ETF研究/etf-market.sqlite
│     └─ shares.py           # 上交所/深交所 ETF 份额官方披露接口
├─ templates/
│  ├─ dashboard.html.j2      # 核心自包含离线仪表盘（顶部含“全市场扫描 ↗”“实时监控”“参考组合”“因子库”入口）
│  ├─ full_market.html.j2    # 全市场扫描自包含离线仪表盘（顶部含“实时监控”“参考组合”入口）
│  ├─ realtime.html.j2       # 实时监控自包含仪表盘模板（5 标签；/api/live 轮询 + 离线快照兜底）
│  ├─ reference.html.j2      # 参考组合决策台模板（含“策略回测”入口；/api/live reference 叠加）
│  ├─ reference_strategy.html.j2 # 参考策略页模板（总览对比/净值曲线/当前信号/调仓历史/最近信号/规则局限）
│  └─ library.html.j2        # 因子库/策略库页面模板（9族筛选/搜索、219因子、文献/Alpha158/Alpha101专区、5策略卡、限制）
├─ scripts/
│  ├─ run_daily.ps1          # 一键运行 pipeline；支持 -Offline、-FullMarket、-AsOf
│  └─ serve.ps1              # 启动本地服务；支持 -Port、-NoBrowser
├─ tests/
│  ├─ test_scoring.py        # 因子/评分/环境等核心口径
│  ├─ test_backtest.py       # 回测、成本、样本内外边界复合等
│  ├─ test_adjustments.py    # 总收益指数、新浪复权事件与重复份额折算
│  ├─ test_fullmarket.py     # 全市场报告期、ETF 分类、行业中性、历史因子等
│  ├─ test_realtime.py       # 实时行情叠加、live_strength、异动、行情状态、回归
│  ├─ test_reference.py      # 高增长高质量标签、集中度触发器、初日建仓剔除/远期收益
│  ├─ test_reference_strategy.py # PIT防未来函数、分数/行业上限选股、成本与现金记账
│  ├─ test_alpha101.py       # Alpha101 公式子集与股票/ETF 分域 IC 回归
│  ├─ test_alpha158.py       # Alpha158 158 个表达式/IC/结构回归
│  ├─ test_library.py        # 因子库 219 条/9 族/22 文献/编号、5 策略条目与只读口径
│  └─ test_cnn_stock.py      # CNN 前向形状/参数量、回归指标/块IC、回测1日滞后与成本
├─ docs/
│  ├─ 方法论.md              # 公式、时间对齐、回测会计、IC、全市场扫描与局限性
│  ├─ 缺陷审计与修复.md      # 本轮缺陷、修复、验证与仍未解决的方法局限
│  ├─ 参考组合分析.md        # 两个雪球组合的快照、门槛体检、历史调仓统计与决策辅助（专题分析）
│  ├─ 历史调仓系统分析.md    # PIT 财报复盘、桶/阶段/案例、系统性 findings 与策略化（专题分析）
│  ├─ 当前持仓调整建议.md    # 上一轮用户持仓调整专题（参考）
│  ├─ 因子库文献笔记.md      # 22 篇因子文献：规范引用/链接/核心结论/本库映射/警告（新）
│  ├─ dashboard_overview.png # 核心仪表盘预览截图
│  ├─ full_market_overview.png # 全市场扫描仪表盘预览截图
│  ├─ realtime_overview.png  # 实时监控台预览截图
│  ├─ reference_overview.png # 参考组合决策台预览截图
│  ├─ reference_strategy_overview.png # 参考策略页预览截图
│  ├─ library_overview.png   # 因子库与策略库预览截图
│  ├─ xueqiu_zh3443358_top.png     # 雪球「高成长价值先锋」页面证据截图
│  ├─ xueqiu_zh3435885_top.png     # 雪球「新质策略先锋」页面证据截图
│  └─ xueqiu_zh3435885_history.png # 雪球「新质策略先锋」历史调仓证据截图
├─ reports/                  # 核心 13 + 全市场 6 + 实时 2 + 参考相关 15 + 因子/策略库 10 = 46 个正式报告
├─ requirements.txt
└─ README.md
```

`data/quant.db` 由 `sync` / `fullmarket sync` 创建或更新；核心 13 个报告由 `build` 生成，全市场 6 个报告由 `fullmarket build`（或 `fullmarket run`）生成，实时 2 个报告（`realtime.html`、`rt_snapshot.json`）由 `live --once` / `live` 生成，**参考组合相关 15 个报告由 `reference build` 离线一次生成**（决策台 5 + 历史调仓分析 4 + 参考策略 6），**因子/策略库 10 个报告由 `library build` 生成**；实时轮询聚合历史写 `data/realtime/history.jsonl`。`data/reference/` 的 6 个原始文件来自雪球公开组合页面的本地落盘快照与 PIT 财报历史（雪球快照需登录访问；参考组合是模拟组合），不由 `sync` 更新。数据库与报告均可重建（本地 ETF 研究库与雪球原始快照除外）。

## 环境要求与安装

- **Python 3.12**（开发与验证环境为 3.12.0）。
- 依赖见 `requirements.txt`：`numpy>=1.26`、`pandas>=2.1`、`requests>=2.31`、`jinja2>=3.1`、`openpyxl>=3.1`；SQLite、HTTP 服务、命令行与测试使用标准库。
- **单股 CNN 实验（可选）**另需 `torch`、`scikit-learn`、`matplotlib`，见 `002130/requirements-cnn.txt`；不装不影响核心/全市场/实时/参考/因子库构建与其余测试。`quantlab cnn` / `cnn-intraday` / `cnn-5min` 首次运行会检查依赖并提示。`cnn-intraday --refresh` 需联网访问新浪分钟K线接口；不带 `--refresh` 只用 `002130/intraday/data/` 已保存文件；**`cnn-5min` 不联网，只读用户本地长历史数据（`002130/intraday/data/`）**。
- 在线同步需要访问东方财富、腾讯行情、新浪财经复权事件（备用链）与沪深交易所公开接口；全市场扫描另需访问上交所/深交所/北交所官网、新浪 ETF 列表与 K 线、腾讯批量行情（`qt.gtimg.cn`）及东方财富数据中心；实时监控台轮询腾讯批量行情（`qt.gtimg.cn`，5,583 股票 + 1,755 ETF + 6 指数）。参考组合 `reference build` **不联网**：读取 `data/reference/` 本地雪球快照 + 本地 `fm_market` / `index_daily`；更新雪球快照需另行登录抓取并写回该目录（当前快照抓取时间 2026-12-21T21:03:36+08:00）。查看已生成报告不需要外网（`live` 实时刷新需要）。
- PowerShell 脚本要求 `python` 在 `PATH` 中；若激活虚拟环境后无法直接调用 `python`，改用 `.\.venv\Scripts\python.exe`。

```powershell
cd E:\变现\系统量化研究平台

# 建议使用虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

若 PowerShell 禁止执行激活脚本，可仅对当前窗口放开后重试，或跳过激活直接调用虚拟环境解释器：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
# 或者：.\.venv\Scripts\python.exe -X utf8 -m quantlab pipeline
```

> 本 README 的命令均假设当前目录是项目根目录，且 `python` 指向已安装依赖的 Python 3.12。
> Windows 下建议加 `-X utf8`，避免控制台输出中文时出现编码错误。

## 快速开始

### 1. 首次运行：在线同步并生成全部报告

```powershell
python -X utf8 -m quantlab pipeline
```

在线模式下 `pipeline` 等价于 `sync` + `build`：先联网更新数据，再用本地数据库计算评分、市场状态、研究组合、回测、IC 与全部报告。首次运行涉及约 56 个标的的日线（未复权原始价 + 日涨跌幅）、27 只个股的财务与估值分页数据、最近 25 个交易日的交易所 ETF 份额刷新，视网络与限流情况需要数分钟。

- 同步单项失败不会中止整轮：失败写入 `sync_log`，已有数据保留，`pipeline` 会提示并继续用最近一次成功快照构建；有失败时 `sync` 单独运行会返回退出码 `2`。
- 中断或限流后可稍后重跑 `pipeline`；所有写入均按主键 upsert，可安全重入。
- 完成后终端会打印报告摘要与 `reports/` 输出清单。常用产物见[报告产物](#报告产物)。
- 如需在一次命令中同时更新全市场扫描，使用 `python -X utf8 -m quantlab pipeline --full-market`（见[全市场扫描（扩展）](#5-全市场扫描扩展)）。

### 2. 启动本地研究台

```powershell
python -X utf8 -m quantlab serve --port 8765
```

脚本会启动仅监听本机的静态服务（默认 `127.0.0.1:8765`），打印并自动打开 `http://127.0.0.1:8765/dashboard.html`。按 `Ctrl+C` 停止。

```powershell
# 不自动打开浏览器
python -X utf8 -m quantlab serve --port 8765 --no-browser

# 端口被占用时换端口；需要局域网访问时显式指定 host
python -X utf8 -m quantlab serve --host 127.0.0.1 --port 8766
```

`reports/dashboard.html` 为单文件、数据内嵌、CSS/JS 内联的离线页面，也可不启服务直接用浏览器打开（`serve` 只是提供更稳定的访问方式）。主仪表盘顶部的“**全市场扫描 ↗**”入口打开同目录的 `full_market.html`（需先用 `fullmarket build` 生成），另有“实时监控”入口打开 `realtime.html`；`serve` 同时提供这些静态文件，但**不提供 `/api/live`**（实时页会退化为内嵌离线快照）。`serve` 会在 `dashboard.html` 不存在时报错，请先执行 `build` 或 `pipeline`。

### 3. 分步运行与日常命令

```powershell
python -X utf8 -m quantlab sync        # 联网更新数据
python -X utf8 -m quantlab build       # 用本地数据库重建核心报告（不联网）
python -X utf8 -m quantlab status      # 查看数据库计数、同步摘要与最新评分概况
```

| 命令 | 是否联网 | 作用 |
|---|---|---|
| `python -X utf8 -m quantlab sync` | 是 | 同步数据到 `data/quant.db`；有失败时退出码 2 |
| `python -X utf8 -m quantlab sync --offline` | 否 | 不发起任何 HTTP 请求，仅复用本地数据与本地研究库回退 |
| `python -X utf8 -m quantlab build` | 否 | 从本地库计算核心评分、回测、IC 并写出 13 个核心报告 |
| `python -X utf8 -m quantlab pipeline` | 是 | `sync` + `build` 一键更新（核心 13 个报告） |
| `python -X utf8 -m quantlab pipeline --offline` | 否 | 跳过网络同步，直接用现有数据库（或本地研究库回退）构建 |
| `python -X utf8 -m quantlab pipeline --full-market` | 是 | 核心 `sync` + `build` 完成后，再执行全市场 `sync` + `build`；与 `--offline` 同用时会跳过全市场并提示 |
| `python -X utf8 -m quantlab repair [--as-of YYYY-MM-DD]` | 是 | 仅补全缺失或不完整的日线行情（东财原始价优先，腾讯原始价+新浪复权事件回退）；仍失败时退出码 2 |
| `python -X utf8 -m quantlab refresh-prices [--as-of YYYY-MM-DD] [--source auto\|tencent]` | 是 | 仅强制刷新指数与个股/ETF 日线并替换原序列；`auto`=东财优先，`tencent`=直接使用备用链 |
| `python -X utf8 -m quantlab fullmarket sync [--as-of D] [--skip-history] [--refresh-history] [--stock-deep N] [--etf-deep N]` | 是 | 全市场：同步全量名单/快照、动态过滤与初筛，抓取并校验候选历史（`fm_*` 表） |
| `python -X utf8 -m quantlab fullmarket build [--as-of D]` | 否 | 按已存全市场快照计算深度评分，生成 6 个全市场报告 |
| `python -X utf8 -m quantlab fullmarket run [同 sync 选项]` | 是 | 全市场 `sync` + `build` 一键运行 |
| `python -X utf8 -m quantlab live [--port 8767] [--host 127.0.0.1] [--interval 15] [--no-browser]` | 是 | 启动实时监控台：轮询腾讯批量行情，提供整个 `reports/` 静态服务 + `/api/live`；页面每 2 秒刷新 |
| `python -X utf8 -m quantlab live --once` | 是 | 拉取一次实时快照，生成 `realtime.html` 与 `rt_snapshot.json` 后退出（追加 `history.jsonl`） |
| `python -X utf8 -m quantlab reference build [--as-of 2026-12-21]` | 否 | 离线读取 `data/reference/` 6 个本地文件与 `fm_market`/`index_daily`，一次生成 **15 个参考相关报告**：决策台 5 + PIT 历史调仓分析 4 + 参考策略 6（`reference.html`、`reference_strategy.html` 等） |
| `python -X utf8 -m quantlab library build [--as-of 2026-12-21]` | 否 | 读取本地核心/全市场报告、配置、文献与诊断，生成因子/策略库 **10 个报告**（`library.html/json`、`factor_library.csv`、`strategy_library.csv`、`alpha101_library.json`、`alpha101_ic.csv`、`alpha158_library.json`、`alpha158_ic.csv`、`classic_factors_library.json`、`classic_factors_ic.csv`）；不重算评分/回测 |
| `python -X utf8 -m quantlab cnn --symbol 002130 --as-of 2026-12-21 [--window 60 --horizon 5 --epochs 80 --seeds 42,202,777] [--device auto\|cpu\|cuda]` | 读本地 `quant.db`（不联网同步） | 单股 CNN 实验：读本地行情/估值/PIT 财报/沪深300，写独立 `002130/`（data/models/reports/figures/config）；**不写 `quant.db`、不写/覆盖 `reports/`**；默认 002130，耗时约 15 秒（CUDA） |
| `python -X utf8 -m quantlab cnn-intraday --symbol 002130 --scale 60 [--window 24 --horizon 4 --epochs 80 --seeds 42,202,777] [--device auto\|cpu\|cuda] [--refresh]` | `--refresh` 联网新浪分钟K线；否则读本地 `002130/intraday/data/` | **分钟级修订**：Sina 免费分钟K线每周期最多1,023根；`--scale` 5/15/30/60（60min≈1年，5min≈21交易日）；只写 `002130/intraday/`（18文件）；**不写 `quant.db`、不写/覆盖 `reports/`** |
| `python -X utf8 -m quantlab cnn-5min --symbol 002130 [--epochs 30 --seeds 42,202,777,1234,2026] [--window 36 --horizon 6 --device auto\|cpu\|cuda]` | 否（读 Baostock 统一前复权长历史） | **5分钟长历史最终版（延伸至2026-12-21）**：读 `002130/intraday/data/002130_5min_long_2020_2026.csv`（Baostock全量 **81,072根/1,689交易日**，2020-01-02~2026-12-21）与 PV 因子；只写 `002130/intraday/5min/`（14文件）；**不写 `quant.db`、不写/覆盖 `reports/`**；默认 seeds 3 个（最终结果显式传5个） |
| `python -X utf8 -m quantlab serve [--port 8765] [--host 127.0.0.1] [--no-browser]` | 否 | 本地纯静态服务查看研究台（无 `/api/live`，实时页仅显示离线快照） |
| `python -X utf8 -m quantlab status` | 否 | 数据库计数、同步元数据、最近同步错误/警告、最新评分日与综合分前三 |

### 4. 常用选项

**`--as-of YYYY-MM-DD`（`sync` / `build` / `pipeline` / `repair` / `refresh-prices` / `fullmarket sync|build|run` / `reference build` 均支持）**

按指定日期回溯研究与同步。`build --as-of` 只使用该日及以前的数据，并对该日之前可得的最近评估日生成快照、组合、回测与 IC；`sync --as-of` 把联网抓取截止到该日。建议填写交易日；非交易日会自然使用此前最近交易日。`build --as-of` 不会删除数据库中更晚的记录，之后仍可改回最新日期重建。

全市场命令的 `--as-of` 用于确定快照交易日：同步时解析到不晚于该日、且东方财富估值快照存在数据的最新工作日（最多回看 15 天）；`fullmarket build --as-of` 只有在与已存快照交易日一致时才生效，不一致会提示并沿用已存快照（要换日期请先 `fullmarket sync --as-of`）。全市场 `build` 不联网。

`reference build --as-of` 默认 `2026-12-21`：以该日截断 `data/reference/ref_daily_prices.csv` 的行情与 `index_daily` 基准，并使用当前 `fm_market` 的基本面快照与 `index_daily` 计算；`reference build` 本身不联网，也不会重新抓取雪球组合数据。

```powershell
python -X utf8 -m quantlab pipeline --as-of 2026-11-20
# 或：数据已同步，仅重建该日报告
python -X utf8 -m quantlab build --as-of 2026-11-20
```

**`--offline`（`sync` / `pipeline`；`fullmarket` 无此选项）**

完全不发起 HTTP 请求。`sync --offline` 仍会把 `config/universe.json` 的观察池元数据与本地 `A股ETF研究/etf-market.sqlite` 中的 ETF 历史份额写入数据库，并且仅对**尚无任何价格记录**的 ETF 用本地日线回退（仅收盘价、未复权、无 `pct_chg`，收益不含分红）；不抓取指数、财务、估值与最新份额，也不覆盖已有行情序列。因此：

- 已有完整 `data/quant.db` 时，推荐直接 `build` 重建报告（本身不联网）；`pipeline --offline` 等价于“跳过网络 + build”。
- 空库仅靠离线模式无法获得沪深300（000300）指数行情，`build` 会报“缺少市场状态指数 000300 的行情”；请先在线运行一次 `sync`。
- `--as-of` 的回放只是在同一份数据库上截断，不能复原当时的数据快照或财务首次披露值，详见方法论。
- 全市场扫描没有 `--offline`：`fullmarket sync` 必须联网；已有快照时可直接运行 `fullmarket build`（不联网）。`pipeline --offline --full-market` 会跳过全市场并给出提示。

**`--no-refresh-shares`（`sync` / `pipeline`）**

仅跳过“最近约 25 个交易日”的沪深交易所 ETF 份额刷新；本地研究库中的全部历史份额仍会复用。交易所接口限流、超时或维护时可加此选项先完成其余数据的同步。

```powershell
python -X utf8 -m quantlab pipeline --no-refresh-shares
```

**`repair`（补全缺失行情）**

当个别标的日线因限流/中断而缺失或未更新到最新交易日时，可用 `repair` 只补这些标的：先用东方财富**未复权原始价**（含官方日涨跌幅与实际成交额）补全；仍不可用时回退腾讯未复权原始价 + 新浪复权事件合成总收益涨跌幅（更慢、更多重试）。它不触碰财务、估值、份额，也不重抓已经完整的行情；补全时整段替换该标的 `[price_start, as_of]` 内的价格行。

```powershell
python -X utf8 -m quantlab repair
python -X utf8 -m quantlab repair --as-of 2026-11-20
```

判断标准：该标的在 `prices_daily` 无记录，或最新日期早于 000300 指数的最新日期。存在失败时退出码为 2；完成后 `sync_meta.last_price_repair_at` 记录时间。主流程 `sync` 也会对不完整的行情自动做一次限速重试（见“行情来源与备用链”）。

**`refresh-prices`（强制刷新价格序列）**

用于价格口径升级（例如从旧版“加算前复权”迁移到“原始价 + 日涨跌幅”）或怀疑日线有误时：强制重抓 5 个指数与 56 个标的的日线，并整段替换 `[index_start / price_start, as_of]` 内的价格；不触碰财务、估值与份额。`--source auto`（默认）先走东方财富未复权原始价（含官方涨跌幅与实际成交额），失败则回退腾讯原始价 + 新浪复权事件；`--source tencent` 直接走备用链。备用链下会按日期沿用此前缓存的东方财富实际成交额，缺失日期用“未复权收盘价 × 成交量 × 100”估算。

```powershell
python -X utf8 -m quantlab refresh-prices
python -X utf8 -m quantlab refresh-prices --as-of 2026-11-20 --source tencent
```

完成后 `sync_meta.price_sources` 更新；无失败时才写 `last_price_refresh_at`，有失败时只写 `last_price_refresh_partial_at`（并写 `last_price_refresh_attempt_at`），退出码为 2。`refresh-prices` 与 `sync` 的主流程共用同一套行情来源与备用链，腾讯+新浪回退同样保留缓存的东财实际成交额。

### 5. 全市场扫描（扩展）

```powershell
# 一键：全市场名单/快照/候选历史 → 深度评分 → 6 个全市场报告
python -X utf8 -m quantlab fullmarket run

# 分步执行
python -X utf8 -m quantlab fullmarket sync
python -X utf8 -m quantlab fullmarket build

# 核心 + 全市场一次完成（仅在线；--offline 时会跳过全市场并提示）
python -X utf8 -m quantlab pipeline --full-market
```

首次 `fullmarket run` 会拉取沪深北全部 A 股（当前快照 5,583 只）与新浪 ETF 全量列表（1,755 只）的估值、财报与批量行情快照，并为约 231 只深度候选（145 只股票 + 86 只 ETF）抓取最近约 1,023 个交易日的历史；请求量显著大于核心 `pipeline`，视网络与限流情况需要更长时间。全市场 `build` 不联网、可重复运行：按已存快照重算评分并覆盖 6 个全市场报告。

- `fullmarket sync --as-of YYYY-MM-DD`：按指定日期确定快照交易日（不晚于该日的最新估值快照日）。
- `--refresh-history`：强制重抓全部深度候选历史；默认复用已缓存且满足“≥250 条、最新日等于快照日”的候选历史。
- `--skip-history`：仅刷新快照与初筛、不抓候选历史（**仅调试**；深度评分需要历史，缺少历史会使候选在深度校验中退出）。
- `--stock-deep N` / `--etf-deep N`：临时覆盖 `config/fullmarket.json` 的深度候选数量；会改变候选池、覆盖率与分数，仅建议用于敏感性研究或调试。
- `fullmarket build --as-of`：仅当日期与已存快照一致时生效；不一致会提示并沿用已存快照。
- `fullmarket sync` / `run` 存在失败时退出码为 2；首轮腾讯行情缺失会按 100 只小批补抓一次，仍缺失的标的记为“行情抓取缺失”（不当作停牌）并写入 `quotes_bulk` error 日志与失败计数。当前快照 5,583/5,583 股票行情完整。

全市场扫描的覆盖口径、分层漏斗、评分权重与当前快照结果见[全市场扫描扩展](#全市场扫描扩展)；命令细节与数据源见[方法论 · 全市场扫描扩展](docs/方法论.md)。

### 6. 实时监控台

```powershell
# 启动实时监控：拉取首轮全市场行情，然后按行情时段自动轮询
python -X utf8 -m quantlab live

# 只生成一次实时快照（reports/realtime.html + reports/rt_snapshot.json）后退出
python -X utf8 -m quantlab live --once

# 换端口 / 不自动打开浏览器 / 调整交易时段轮询间隔（默认 15 秒）
python -X utf8 -m quantlab live --port 8767 --host 127.0.0.1 --interval 15 --no-browser
```

`live` 启动后先拉一轮腾讯批量行情（5,583 只股票 + 1,755 只 ETF + 6 个指数，首次约 4 秒），再启动本地 HTTP 服务：既提供整个 `reports/` 的静态文件，也提供 `/api/live`。`realtime.html` 每 2 秒无刷新读取 `/api/live`；服务端交易时段默认每 15 秒轮询一次，午休/非交易时段自动放慢到至少 60 秒（`--interval` 可调交易时段间隔，最小 2 秒）。页面 5 个标签：**实时总览 / 核心观察池 56 / 全市场候选 226 / 异动与榜单 / 实时口径**；核心主仪表盘与全市场扫描 topbar 均有“实时监控”入口。

- `live --once`：只抓一轮、写 `reports/realtime.html` 与 `reports/rt_snapshot.json`（并追加 `data/realtime/history.jsonl`）后退出，不启动服务。
- 经 `live` 服务访问时页面通过 `/api/live` 自动刷新；用 `serve`（纯静态，无 `/api/live`）打开时，实时页退化为内嵌离线快照并显示“重连中”；直接 `file://` 打开则不发起请求，只显示内嵌快照。
- `live` 没有 `--as-of` 与 `--offline`：每次轮询实时拉取腾讯行情；它读取最近收盘的 `report_data.json` / `full_market_summary.json` 作为静态评分，不修改这些静态报告。
- 当前实测：行情源时间 **16:15:00**、状态 **已收盘**（行情时间可能晚于收盘）；全市场股票 5,583 只（涨 4,714 / 跌 776 / 平 93），核心 56 + 全市场候选 226，`quote_errors=0`，单轮轮询约 3.65 秒。实时字段、异动规则与限制见[实时监控台](#实时监控台)与方法论第 14 节。

### 7. 参考组合、历史调仓系统分析与参考策略

```powershell
# 离线一次重建 15 个参考相关报告：决策台 5 + PIT 调仓分析 4 + 参考策略 6
python -X utf8 -m quantlab reference build --as-of 2026-12-21

# 启动实时服务：/api/live 的 reference（29 只）+ reference_meta 可给参考组合页叠行情
python -X utf8 -m quantlab live
```

`reference build` **不联网**：读取 `data/reference/` 的 6 个本地文件（两个组合快照、两份调仓事件、`ref_daily_prices.csv`、PIT 财报历史 `ref_fundamentals_history.csv`）与本地 `quant.db` 的 `fm_market`、`index_daily`，一次生成三组共 **15 个参考相关报告**：① 决策台 5（`reference.html`、`reference_analysis.json`、`reference_holdings.csv`、`reference_candidates.csv`、`reference_trades.csv`）；② PIT 历史调仓分析 4（`reference_adjustment_analysis.json`、`reference_adjustment_trades.csv`、`reference_weight_history.csv`、`reference_lifecycle.csv`）；③ 参考策略 6（`reference_strategy.html`、`reference_strategy.json`、`reference_strategy_equity.csv`、`reference_strategy_holdings.csv`、`reference_strategy_trades.csv`、`reference_strategy_rebalances.csv`）。当前数据快照日 **2026-12-21**（最新法定报告期 2026-09-30；雪球快照抓取 2026-12-21T21:03:36+08:00）：高成长 22 只、新质 18 只、去重 29 只；事件 334 / 155 条；严格通过门槛 216 只、短名单 30 只；PIT 财报 85 只 × 11 期（2024Q3–2026Q3）= 933 行。更新雪球持仓/调仓需重新登录抓取并写回 `data/reference/`；PIT 财报历史需另行抓取写回；`live` 只叠加 29 只参考持仓的实时行情，不更新组合权重、事件、策略信号或 `reference_analysis.json`。完整分析见 [docs/参考组合分析.md](docs/参考组合分析.md)、[docs/历史调仓系统分析.md](docs/历史调仓系统分析.md)与[方法论第 15–16 节](docs/方法论.md)。

### 8. 因子库与策略库（含 Alpha101 扩展）

```powershell
# 离线重建因子/策略库 10 个报告（219因子/9族/22文献/5策略）
python -X utf8 -m quantlab library build --as-of 2026-12-21
```

`library build` **不联网、不重算评分或回测**：读取现有 `report_data.json`（核心因子 IC/策略）、`full_market_summary.json`、`config/strategy.json`、`config/fullmarket.json`、`config/reference_strategy.json`、`config/factor_literature.json` 与本地行情（含 Alpha158/Alpha101/经典16 的 IC 与覆盖率计算），写出 **10 个库报告**：`library.html`、`library.json`、`factor_library.csv`（219 行/26 列）、`strategy_library.csv`（5 行/19 列）、`alpha101_library.json` + `alpha101_ic.csv`（44 行）、`alpha158_library.json` + `alpha158_ic.csv`（316 行）、`classic_factors_library.json` + `classic_factors_ic.csv`（22 行）。当前统一库口径：**219 因子/9 族/22 文献/5 策略** = 23 内置（F101–F123；质量6/估值3/趋势4/资金6/风险3/宏观1）+ **Qlib Alpha158 158**（Q158-001–Q158-158）+ **文献经典 16**（LIT-01–LIT-16）+ **Alpha101 22**（WQ001–WQ023、WQ101）；**只有 23 个内置因子进入评分；Alpha158/经典16/Alpha101 仅 IC 诊断，未进入任何评分权重/回测**。详见[因子库与策略库（含 Alpha101 扩展）](#因子库与策略库含-alpha101-扩展)、[docs/因子库文献笔记.md](docs/因子库文献笔记.md)与[方法论第 17 节](docs/方法论.md)。

### 9. 单股 CNN 实验（002130 沃尔核材）

```powershell
# 独立目录 002130/：60日×38特征 1D-CNN → 未来5日收益；3seed 集成、严格时序切分
python -X utf8 -m quantlab cnn --symbol 002130 --as-of 2026-12-21 --window 60 --horizon 5 --epochs 80 --seeds 42,202,777

# 可选：--device cpu / cuda / auto（默认 auto）；首次需 torch、scikit-learn、matplotlib
python -m pip install -r .\002130\requirements-cnn.txt
```

该命令**只写 `002130/`**（data/reports/models/figures/config；覆盖该目录的本实验产物），不写 `quant.db`、不修改 `reports/` 或任何评分/策略；其它核心池个股会写到各自 `<symbol>/` 目录，目前仅完整验证 002130。**这是一次可行性实验，不是可靠预测/交易模型**：测试 Spearman 0.110、方向 52.4%、R² −0.023、块IC 0.117（t=1.14 不显著）；简单多/现金策略测试 −19.82%（买入持有 −41.50%、沪深300 +5.62%）。完整方法、结果表、限制与文件索引见[单股 CNN 实验：002130 沃尔核材](#单股-cnn-实验002130-沃尔核材)与 [002130/README.md](002130/README.md)。

#### 9.1 分钟级修订（2026-12-21 晚）：60分钟 CNN

用户指出“怎么可能是日线”后，保留日线版作**频率对照**，并在 `002130/intraday/` 补做真正的分钟级修订（**60分钟K线**，不是 tick）：

```powershell
# 分钟级修订：Sina 60分钟K线 1023 根（≈1年，256交易日×4根/日）→ 24根窗口 → 未来4根
python -X utf8 -m quantlab cnn-intraday --symbol 002130 --scale 60 --refresh
# 仅用已保存数据、不重新抓取时去掉 --refresh；可选 --scale 5/15/30/60 --window 24 --horizon 4 --epochs 80 --seeds 42,202,777
```

**数据长度限制（关键）**：新浪公开接口每周期最多约 **1,023 根**——5分钟仅 2026-11-20~12-21（约21交易日）、15分钟约3个月、30分钟约6个月、**60分钟 2025-12-02~2026-12-21（约1年≈256交易日×4根/日）**；东财/Baostock 本机不可达。**这不是“多年5m/1m/tick CNN”**，60分钟也仍是 4 根/日、看不到盘口/逐笔/集合竞价。本次用 60分钟：28特征×24根窗口、**9,041 参数**、3 seed；train/val/test = 528/260/207（2025-12-10~2026-06-30 / 2026-07-01~09-30 / 2026-10-08~12-18）。

**结果**：测试 **Spearman 0.0072**、方向 **47.83%**、R² **−0.0104**；块IC **−0.0196（t=−0.14，不显著）**；seed IC 0.0024/−0.0128/0.0453（最佳 epoch 仅 2–3，几乎学不动）；Ridge 验证 0.1401→测试 0.0405；4根动量测试 −0.1522。简单多/现金策略（每4根、t+1根收盘执行、7.5bp买/12.5bp卖）：**−4.81%** vs 买入持有 **−11.88%** vs 沪深300 **−8.09%**；暴露 43.6%、切换4次、最大回撤 −14.08%、Sharpe −0.37。**数据跑通但基本无预测力；比买入持有少亏不是选时能力，不能当可靠模型/交易依据**。详细说明与文件索引见 [002130/intraday/README.md](002130/intraday/README.md)，方法见[方法论第 18.10 节](docs/方法论.md#1810-分钟级修订2026-12-21-晚)。 随后已用 Baostock 2020–2026 长历史完成 **5分钟长历史最终版**（见 9.2 与 §18.11）。

#### 9.2 5分钟长历史最终版（2026-12-22，延伸到 2026-12-21）：Baostock 2020 最早可得 → 现在

用户要求“延伸到现在”“从可以获得的最早的开始”后，用 **Baostock（adjustflag=2 前复权）** 探测：2017–2019 及更早均 **0 行**，**2020-01-02 是最早可得**；重抓 **2020-01-02~2026-12-21 全量 81,072 根 5 分钟K线、1,689 交易日**，统一为**当前前复权**（用户原文件截至2026-05-22 为旧前复权，历史价差约0.9%，统一用 Baostock 全量避免拼接假跳空；旧用户文件另存 `002130_5min_user_20200102_20260522.csv`）。重训 5分钟 CNN（同36特征/36根窗口/6根30分钟标签/15,105参数/5seed）：train/val/**test=46,525/11,616/22,889**（2025-01-02~2026-12-21）。`002130/` 现 **59 文件**（日线21 + intraday38：60min 18 + 5min 14 + 6 数据文件）；`reports` 46、`docs` 15、`tests` 50 不变。

```powershell
# 5分钟长历史最终版（延伸至 2026-12-21；读 Baostock 全量统一前复权本地文件，不联网）
python -X utf8 -m quantlab cnn-5min --symbol 002130 --epochs 30 --seeds 42,202,777,1234,2026
# 默认 --window 36 --horizon 6；也支持 --device auto|cpu|cuda
```

**结果（测试 n=22,889，2025-01-02~2026-12-21）**：Spearman **0.0572**、Pearson 0.0919、方向 **49.73%**、R² **0.0072**；块IC（每6根，n=3,815）**0.0571（t=3.53，名义显著但未多重检验）**；5 seed 测试 IC 0.0444/0.0520/0.0354/0.0483/0.0585；**Ridge 0.0456 低于 CNN**、方向 51.02% 略高；4根动量 0.0125。CNN 多/现金策略 **+21.60%**（CAGR10.89%、MDD−40.62%、vol31.16%、Sharpe0.49、切换557、暴露44.2%）vs Ridge −23.44% vs 买入持有 −44.57% vs 沪深300 +4.37%；**延伸后较 2026-05 版更稳定（cuDNN确定性、重复一致），但方向<50%、IC仅0.057、回撤−40.62%、波动31.16% → 仍不能当可靠模型/交易策略**；此前截至2026-05的 +14.24% vs +54.05% 保留为不稳定历史说明。详见 [002130/intraday/5min/README.md](002130/intraday/5min/README.md) 与下方「5分钟长历史最终版」。

### 10. PowerShell 脚本

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_daily.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\run_daily.ps1 -FullMarket
powershell -ExecutionPolicy Bypass -File .\scripts\run_daily.ps1 -Offline -AsOf 2026-11-20
powershell -ExecutionPolicy Bypass -File .\scripts\run_daily.ps1 -FullMarket -AsOf 2026-11-20
powershell -ExecutionPolicy Bypass -File .\scripts\serve.ps1 -Port 8765
powershell -ExecutionPolicy Bypass -File .\scripts\serve.ps1 -Port 8765 -NoBrowser
```

`run_daily.ps1` 在工作目录切换至项目根后调用 `python -X utf8 -m quantlab pipeline`；`-Offline` 加 `--offline`、`-FullMarket` 加 `--full-market`、`-AsOf YYYY-MM-DD` 加 `--as-of`（`-Offline -FullMarket` 同用时会跳过全市场并提示）。`serve.ps1` 调用 `serve`。平台本身不带常驻定时器，可用 Windows 任务计划程序按交易日调用 `run_daily.ps1`；`live` 是交互式长驻服务，不放入 `run_daily.ps1`，需要实时观察时单独启动。

### 11. 运行测试

```powershell
python -X utf8 -m unittest discover -s tests -v
```

测试使用标准库 `unittest`，不额外依赖 pytest。当前共 **50 项**测试全部通过（`Ran 50 tests ... OK`，实际运行输出为准），覆盖评分、回测（含样本内外边界复合）、总收益价格指数、新浪复权事件（含 ETF 重复份额折算）、全市场报告期/ETF 分类/行业中性评分/历史因子、实时行情叠加/live_strength/异动/行情状态与代码前导零、参考组合门槛标签、集中度触发公式、初日建仓剔除与远期收益、参考策略 PIT 防未来函数/行业上限选股/成本与现金记账，Alpha101 公式子集/分域 IC、Alpha158 158 个表达式/结构/IC、因子库 219 条/9 族/22 文献/5 策略，以及 CNN 前向形状/参数量、回归指标/块IC、回测1日滞后与成本等。

## 数据源与本地复用

核心系统与全市场扫描的数据都落在 `data/quant.db`（核心表与全市场 `fm_*` 表互不覆盖）。核心 `sync` / `pipeline` / `repair` / `refresh-prices` 与全市场 `fullmarket sync` / `run` 会联网；核心 `build` 与全市场 `fullmarket build` 只读本地数据库。实时监控不写入 `quant.db`：每次轮询的聚合摘要追加到 `data/realtime/history.jsonl`，最新快照写 `reports/rt_snapshot.json`。全市场的数据源、漏斗与覆盖口径见[全市场扫描扩展](#全市场扫描扩展)与[方法论第 13 节](docs/方法论.md)；实时口径见[实时监控台](#实时监控台)与[方法论第 14 节](docs/方法论.md)。

| 数据 | 接口 / 来源 | 范围与频率 | 落库表 |
|---|---|---|---|
| 观察池元数据 | `config/universe.json` | 29 只 ETF、27 只个股、5 个指数、基准 | `instruments` |
| 指数日线 | 东方财富 `push2his` K 线（`adjust=0`，不复权）；失败时腾讯 `ifzq` 未复权指数日线 | 000300、000905、000852、399006、000001；`index_start` 2019-01-01 起 | `index_daily`（`source=eastmoney_push2his` / `tencent_ifzq`） |
| ETF / 个股日线 | 东方财富 `push2his` **未复权原始 K 线**（`adjust=0`，含官方除权日调整的日涨跌幅 `pct_chg` 与实际成交额）；失败时腾讯未复权原始价 + 新浪复权事件合成总收益涨跌幅 | 56 个标的；`price_start` 2019-01-01 起；日频 | `prices_daily`（`close` 为未复权原始价，`pct_chg` 为日涨跌幅%，`adj_type=raw`，来源记 `source`） |
| 新浪复权事件（备用） | 个股 `qfq.js` 乘数因子 `f`；ETF `hfq.js` 份额折算因子 `s` 与累计现金分红 `u`；仅东财行情不可用时与腾讯原始价配套；份额因子重复事件会归并到除权日（见下） | 全历史事件，按需抓取 | 不单独落表；用于合成 `pct_chg` |
| 个股财务 | 东方财富数据中心：业绩报表 `RPT_LICO_FN_CPD`、资产负债表 `RPT_DMSK_FN_BALANCE`、现金流量表 `RPT_DMSK_FN_CASHFLOW` | 27 只个股；`fundamental_start` 2018-01-01 起；按公告日对齐 | `fundamentals` |
| 个股估值 | 东方财富数据中心 `RPT_VALUEANALYSIS_DET`：PE_TTM、PB_MRQ、PS_TTM、总市值 | 27 只个股；`valuation_start` 2016-01-01 起；日频 | `valuations` |
| ETF 份额 | 本地 `A股ETF研究/etf-market.sqlite` 的 `etf_shares`（历史种子）+ 上交所、深交所官方披露接口（最近约 25 个交易日刷新） | 29 只 ETF；本地库 2017-12-29 起（以本机库为准） | `etf_shares`（单位：亿份） |
| 同步审计 | 每个数据集/标的的 ok / warn / error / fallback 记录；`sync_meta` 保存最近同步时间、截止日、模式、行情来源、补全/刷新时间 | 每次 `sync` / `repair` / `refresh-prices` | `sync_log`、`sync_meta` |
| 实时行情（近实时轮询） | 腾讯批量行情 `qt.gtimg.cn`：全市场股票 + ETF 最新价/涨跌/成交额/换手等 + 6 个指数；约 3–5 秒/轮 | `live` 默认交易时段每 15 秒、非交易时段至少 60 秒；页面每 2 秒读 `/api/live` | 不写 `quant.db`；`reports/rt_snapshot.json`、`data/realtime/history.jsonl` |

### 同步流程

1. 覆盖写入 `instruments`（观察池元数据）。
2. 读取本地 ETF 研究库中的全部历史份额，写入 `etf_shares` 作为历史种子（在线与离线都会执行）。
3. 在线：抓取 5 个指数日线 → 56 个标的的日线（东财未复权原始价 + 官方日涨跌幅 + 实际成交额；失败时腾讯原始价 + 新浪复权事件）→ 27 只个股的财务三表与估值 → 最近约 25 个交易日的交易所 ETF 份额。
4. 每个数据集提交并写 `sync_log`；失败不抛出中断，已有成功快照保持不动。每轮先写 `last_sync_attempt_at`；**无失败才写 `last_sync_at`**，有失败只写 `last_sync_partial_at`（不再把失败轮次标为成功），另写 `last_sync_as_of`、`last_sync_mode`（在线模式记录 `price_sources`；`repair` 记录 `last_price_repair_at`；`refresh-prices` 成功写 `last_price_refresh_at`、失败写 `last_price_refresh_partial_at`，并总是写 `last_price_refresh_attempt_at`）。
5. 若个股财务主表抓取失败则跳过该股财务；资产负债表/现金流量表失败只影响对应字段（缺失）；估值抓取失败则该股估值保留旧数据。

### 行情来源、总收益口径与备用链（东财 → 腾讯 + 新浪）

**价格表保存什么。** `prices_daily` 每行是**未复权原始价**（`open/high/low/close`，`adj_type=raw`）、`volume`、`amount`、`turnover_rate`、`pct_chg`（日涨跌幅，百分点，如 `2.0` 表示 +2%）与 `source`。指数 `index_daily` 为不复权价格指数（无 `pct_chg` 需求，成交额在备用源下可为空）。

**主链（东方财富）。** `push2his` 以 `adjust=0` 抓取未复权原始 K 线：`source=eastmoney_raw`，包含实际成交额与官方日涨跌幅（除权日已做除权调整）。指数 `source=eastmoney_push2his`。

**为什么不使用“前复权”价。** 免费行情常见的“加算前复权”（用历史价减未来现金分红）在高分红个股的早期日期可能产生负价，并使比值收益严重失真（旧版快照中 601088 曾出现 14 条 2020 年负价）。平台因此**不再用任何加算前复权序列计算收益**，改用“原始价 + 日涨跌幅”的乘法链式总收益价格指数：`ret = ∏(1 + pct_chg/100) − 1`，除权日使用调整后的涨跌幅，避免把除权缺口当作下跌。

**备用链（腾讯 + 新浪）。** 单次东财请求失败会先对该标的回退到备用链；连续失败 2 次后，本轮余下的指数与个股/ETF 行情全部切换为备用链（写入 `provider` 警告并记入 `price_sources`）；`refresh-prices --source tencent` 可直接强制走备用链。

- **指数**：腾讯未复权指数日线，`source=tencent_ifzq`，成交额为空（仅用于市场状态）。
- **个股 / ETF**：腾讯未复权原始价（`raw_security_kline`）+ 新浪复权事件合成 `pct_chg`：个股取新浪 `qfq.js` 的**乘数因子** `f`，`总收益价 = raw_close / f`，对其取日环比得 `pct_chg`；ETF 取新浪 `hfq.js` 的**份额折算因子** `s` 与**累计现金分红** `u`，按 `(raw_close_t × s_t + Δu_t) / (raw_close_{t−1} × s_{t−1}) − 1` 计算日总收益涨跌幅（`Δu_t = u_t − u_{t−1}`，首日为 0）。来源记为 `tencent_raw_sina_qfq`（个股）/ `tencent_raw_sina_hfq`（ETF），`adj_type=raw`。
- **ETF 份额折算重复事件（除权日生效）**：新浪 `hfq.js` 有时在登记日与除权日连续给出同一个新份额因子（例：510500 在 2022-08-26 与 2022-08-29）。`providers/sina.py` 的 `_normalize_etf_events` 会把“份额因子发生变化、且 7 天内重复出现同一新因子”的事件归并到**最后一个日期（除权日）**；只改累计分红、份额因子不变的事件不受影响。修正前 510500 两日被误算为 +14.2857% / −12.7424%，修正后为 −0.2211% / −0.0560%。本轮已全量刷新核心价格并重建全市场 ETF 候选历史；详见 [缺陷审计与修复.md](docs/缺陷审计与修复.md)。
- **新浪事件也不可用时**：该标的降级为 `source=tencent_ifzq_raw`、`adj_type=unadjusted`、`pct_chg` 为空，收益按未复权原始价比值计算（**不含分红/份额折算再投资**），并在 `sync` 警告与 `data_health.notes` 中明确说明。
- **成交额**：优先使用东方财富实际成交额；备用链下按日期沿用此前已缓存的东财实际值（全量同步、限速重试与 `repair` 的回退位置都会保留缓存实际成交额），缺失日期按“未复权收盘价 × 成交量 × 100”估算（科创板 688/689 的腾讯成交量已是“股”，按 ×1）。是否估算无法逐行从 `source` 区分；`data_health.notes` 有说明；当前快照中 600050 的成交额为估算值，其余标的多数日期保留实际成交额、少量日期为估算。
- **来源核对**：每行 `source` 记录实际来源；`sync_meta.price_sources`（`status` 可查看）与报告 `meta.price_sources` / `data_health.price_sources` 记录最近一轮使用的来源。当前快照为 `tencent_ifzq,tencent_raw_sina_hfq,tencent_raw_sina_qfq`（本轮东财不可用，走备用链）。若曾以不同 `--as-of` 或 `refresh-prices` 混用来源，同一标的可能跨来源，逐行 `source` 可核对。

**重试与补全。** 行情写入后，`sync` 会检查每只标的是否有记录且最新日期不早于 000300 的最新日期；对不完整者先用限速的东方财富会话重试，仍失败再退回腾讯未复权原始价 + 新浪复权事件。仍失败者记入错误日志，可稍后运行 `repair`（只补缺失/不完整标的，不改财务、估值、份额）或 `refresh-prices`（强制全量替换价格）。若只关心价格口径升级，使用 `refresh-prices` 即可。

**旧库升级。** `db.init_db` 会自动为旧 `prices_daily` 添加 `pct_chg` 列（`ALTER TABLE`）。若库中仍只有旧 `adj_type=qfq` 行，它们不包含 `pct_chg`，收益会退回原始价比值且仍受加算前复权影响；请运行 `python -X utf8 -m quantlab refresh-prices`（或 `sync`）整段替换为“原始价 + 日涨跌幅”。读取时若同一 `(symbol, date)` 并存旧 `qfq` 行与原始行，优先非 `qfq` 的原始行。

### 本地 ETF 研究库复用

默认读取项目同级的 `..\A股ETF研究\etf-market.sqlite`（也可在 `config/strategy.json` 的 `sync` 下设置 `local_etf_db` 覆盖）。平台只读取其中两张表：

- `etf_shares(code, date, shares, ...)`：历史份额，单位已是**亿份**，覆盖观察池全部 29 只 ETF（本机当前从 2017-12-29 起，最新份额日以实际库为准，约滞后行情若干交易日）。
- `etf_daily(code, date, close, volume_lots, turnover_cny_100m, change_pct)`：**作为价格回退**（离线模式，或在线行情全部失败时）。仅当某只 ETF 在 `prices_daily` 中完全没有记录时，才把本地日线写入为 `adj_type=unadjusted` 的收盘价序列（`open=high=low=close`、`amount=turnover_cny_100m×1e8`、`volume=volume_lots`、`turnover_rate` 为空）。它不会覆盖已有行情序列；若同一标的两种价格并存，读取时优先非 `qfq` 的原始行。回退数据没有 `pct_chg`，`build_total_return_close` 会用原始收盘价比值作为日收益，因此不含分红再投资。

若本机没有该库：同步会给出警告并继续，ETF 份额因子缺失，资金情绪（ETF）维度覆盖率不足 50% 而缺失；在其他维度均可用的前提下，ETF 综合分仍可由趋势、风险、宏观三个维度计算（合计权重恰为 75%，达到 75% 覆盖率门槛），但报告会出现数据健康告警。若需要完整的 ETF 份额因子，请保留此本地库。库中其他表（`etf_daily` 以外的 `etf_funds`、`etf_flow_daily` 等）不被读取。

### 免费接口的局限

- 东方财富、腾讯行情、新浪财经与交易所披露接口均为免费公开网页接口，无 SLA，可能出现限流、连接中断、字段变更或临时不可用；平台只做有限重试（默认单次超时 25 秒、重试 3 次、请求间隔约 0.12 秒；备用源与交易所接口的间隔/重试略有差异，行情限速重试为 5 次）并记录日志，不做镜像或付费兜底。
- 同步失败时报告使用的是“最近一次成功快照”，因此不同数据集的最新日期可能不一致；`data_health.checks` 与每只标的的 `freshness.lag_sessions` 会暴露这种不一致。
- 核心行情与估值表是日频、收盘后数据；实时监控台另有腾讯批量行情的**近实时轮询**，但不是交易所直连/逐笔/WebSocket，可能延迟、限流或缺失，且不改变收盘快照。免费数据可能被修订。行情表保存未复权原始价与日涨跌幅，平台用日涨跌幅链式累乘构建总收益价格指数（除权日按调整后涨跌幅）；重新同步/刷新可能改变同一历史日期的 `pct_chg`。财务数据是当前时点可见的公开报表，不是严格的历史时点数据库（详见方法论）。
- 备用链路下部分成交额为估算值（优先沿用已缓存东财实际值）；ETF 份额为交易所披露口径，最新数据可能滞后行情 0～1 个交易日，且可能存在跳变或缺失。
- 备用链下若新浪复权事件对个别标的不完整，或降级为 `tencent_ifzq_raw`（`unadjusted`、无 `pct_chg`），该标的收益可能未完全反映现金分红/份额折算；`data_health.notes` 与行级 `source` 可核对。来源可能随网络状况变化，不同来源的总收益指数刻度与口径也可能有细微差异。
- 全市场扫描还依赖沪深北交易所官网名单、新浪 ETF 列表/K 线、腾讯批量行情与东财数据中心快照：官网导出文件或接口格式、限流与字段可能变化，名单或快照缺失会直接改变漏斗计数；ETF 分类基于名称关键词，可能误分；新浪历史成交额为估算值，复权事件不完整时个股/ETF 总收益也会偏误；候选历史抓取失败者会在深度校验中退出并记入 `fm_sync_log`。
- 实时监控依赖腾讯批量行情（`qt.gtimg.cn`）：整批失败时缺失的股票会在全市场扫描中按 100 只小批补抓一次，仍缺失者记“行情抓取缺失”并计为失败（不再当作停牌）；实时页缺失行情的标的会从 `core` / `candidates` 列表中省略，`runtime.quote_errors` 与 `data_quality.notes` 说明。当前行情源时间（16:15）可晚于实际收盘；非交易时段或节假日展示最近快照。
- 平台不提供行情重分发、商业使用授权或数据准确性担保；使用前请自行确认数据源条款。

## 评分框架

评分是**相对分数**：只表达标的在当期观察池、同资产类型内的相对位置，不是预期收益预测，也不是买卖评级。每个交易日收盘后，按当时可见的数据计算；报告展示的是**最新评估日**（`as_of` 及以前，同时存在有效综合分与环境分的最近交易日）。

> 本节（准入、因子权重、缺失规则、评级）描述的是**核心 56 只固定观察池**的评分体系；全市场扫描使用独立的初筛/深度权重与候选池，规则见[全市场扫描扩展](#全市场扫描扩展)与[方法论第 13 节](docs/方法论.md)，两套分数不可直接比较。

### 准入门槛

同时满足以下条件才具备评分资格（`eligible=true`），否则所有维度分与综合分为空、评级为 `NR`，且不进入横截面排名与 IC：

| 条件 | 阈值 | 说明 |
|---|---:|---|
| 当日有未复权原始收盘价（`close_raw`） | 非空 | 停牌/无行情日不参与；数据健康检查另要求收盘价 > 0 |
| 有效收盘价历史 | ≥ 200 个交易日 | 自数据库中有记录起累计，按交易日计 |
| 20 日日均成交额 | ≥ 5,000 万元 | 当日成交额滚动 20 日均值（至少 15 个有效观测） |

### 维度权重

| 维度 | 键 | 股票 | ETF | 说明 |
|---|---|---:|---:|---|
| 基本面质量 | `quality` | 20% | — | ROE、成长、毛利率、现金流质量 |
| 估值性价比 | `valuation` | 15% | — | PE/PB/PS 相对自身历史的便宜程度 |
| 趋势动量 | `trend` | 25% | 40% | 20/60/120 日收益与 200 日均线偏离 |
| 资金情绪（个股） | `flow_stock` | 15% | — | 成交额、量比、成交额变化、量价能量 |
| 资金情绪（ETF） | `flow_etf` | — | 25% | 份额 5/20 日变化、成交额、量比 |
| 风险质量 | `risk` | 15% | 20% | 波动率、下行波动率、最大回撤（越低越好） |
| 宏观环境 | `macro` | 10% | 15% | 市场环境分（全体相同） |
| **合计** | | **100%** | **100%** | |

### 因子、权重与方向

下表是 `config/strategy.json` 中的默认配置。权重为**维度内权重**；“+”表示数值越大得分越高，“−”表示越小得分越高。收益类因子使用**总收益价格指数**（由未复权原始收盘价与日涨跌幅链式累乘，见“数据源与本地复用”）；准入与可交易性使用未复权原始收盘价，成交额类因子使用实际/估算成交额。公式细节（窗口、最少观测、TTM 推导等）见 [方法论](docs/方法论.md)。

| 维度 | 因子键 | 含义 | 股票 | ETF | 方向 | 口径摘要 |
|---|---|---|---:|---:|---:|---|
| 质量 | `roe_annualized` | 年化加权 ROE | 30% | — | + | 最近公告的加权 ROE × 4 ÷ 报告期季度序号（1–4） |
| 质量 | `net_profit_yoy` | 归母净利润同比 | 25% | — | + | 最新报告期累计归母净利润同比增速（源字段 SJLTZ） |
| 质量 | `revenue_yoy` | 营业收入同比 | 15% | — | + | 最新报告期累计营业收入同比增速（源字段 YSTZ） |
| 质量 | `gross_margin` | 销售毛利率 | 10% | — | + | 最新报告期累计销售毛利率（源字段 XSMLL）；金融类可能缺失 |
| 质量 | `ocf_to_profit_ttm` | 经营现金流/净利润 | 20% | — | + | 最近四个季度经营现金流净额 ÷ 归母净利润；TTM 净利润 ≤ 0 时不计算 |
| 估值 | `pe_ttm` | PE(TTM) | 45% | — | − | 当前值在自身近 1260 个交易日（至少 500 个正值观测）中的分位越低越好；≤ 0 得 0 分 |
| 估值 | `pb` | PB(MRQ) | 35% | — | − | 同上，使用 PB(MRQ) |
| 估值 | `ps_ttm` | PS(TTM) | 20% | — | − | 同上，使用 PS(TTM) |
| 趋势 | `ret_20` | 20 日涨跌幅 | 25% | 25% | + | 总收益价格指数 / 20 个交易日前值 − 1 |
| 趋势 | `ret_60` | 60 日涨跌幅 | 30% | 30% | + | 同上，窗口 60 日 |
| 趋势 | `ret_120` | 120 日涨跌幅 | 20% | 20% | + | 同上，窗口 120 日 |
| 趋势 | `ma200_gap` | 相对 200 日均线 | 25% | 25% | + | 总收益价格指数 / 200 日移动平均 − 1 |
| 资金（股） | `amount_20d` | 20 日日均成交额 | 25% | — | + | 20 日成交额均值（元）；同时用于流动性准入 |
| 资金（股） | `volume_ratio_5_60` | 量比（5 日/60 日） | 25% | — | + | 5 日均量 ÷ 60 日均量 |
| 资金（股） | `amount_change_5_20` | 成交额变化 | 25% | — | + | 5 日日均成交额 ÷ 20 日日均成交额 − 1 |
| 资金（股） | `obv_pressure_20` | 量价能量（20 日） | 25% | — | + | 近 20 日带符号成交量之和 ÷ 总成交量，范围约 [−1, 1] |
| 资金（ETF） | `shares_chg_5d` | 份额 5 日变化 | — | 30% | + | 最新份额 ÷ 5 个交易日前份额 − 1；异常跳变作缺失 |
| 资金（ETF） | `shares_chg_20d` | 份额 20 日变化 | — | 30% | + | 最新份额 ÷ 20 个交易日前份额 − 1；异常跳变作缺失 |
| 资金（ETF） | `amount_20d` | 20 日日均成交额 | — | 20% | + | 同股票 |
| 资金（ETF） | `volume_ratio_5_60` | 量比（5 日/60 日） | — | 20% | + | 同股票 |
| 风险 | `vol_60` | 60 日年化波动率 | 40% | 40% | − | 日收益标准差（ddof=1）× √252 |
| 风险 | `downside_dev_60` | 60 日下行波动率 | 30% | 30% | − | 仅负收益的均方根 × √252 |
| 风险 | `max_drawdown_120` | 120 日最大回撤 | 30% | 30% | − | 近 120 个交易日窗口内的最大峰谷回撤（正值） |
| 宏观 | `regime_score` | 市场环境评分 | 100% | 100% | + | 直接使用 0–100 环境分，同日对所有标的相同 |

### 因子打分与缺失值规则

1. **横截面因子**（`kind=cross_section`）：在每个交易日、每个资产类型内部，只在 `eligible=true` 的标的中排名，平均秩映射到 0–100；正向因子 `100×(rank−1)/(N−1)`，反向因子 `100×(1−(rank−1)/(N−1))`。同日有效标的仅 1 只时记 50 分（无相对信息）；0 只时缺失。
2. **估值因子**（`kind=time_series`）：每只股票对自身近 1260 个交易日（至少 500 个正值观测）的滚动分位打分：`100 × (1 − 分位)`；当前值 ≤ 0 记 0 分；历史不足则缺失。估值因子仅在个股中与自身历史比较。
3. **宏观因子**（`kind=direct`）：直接取当日市场环境分，不再排名。
4. **缺失值不补零**：维度分 = 可用因子得分按权重归一后的加权平均；覆盖率 = 可用因子权重 ÷ 该维度全部因子权重；覆盖率 < 50% 时该维度记缺失。综合分同理，按可用维度的权重重新归一；综合覆盖率 < 75% 时综合分缺失。

| 场景 | 处理 |
|---|---|
| 单个因子缺失 | 维度内按剩余可用因子的权重重新归一（不把缺失当 0 分） |
| 维度覆盖率 < 50% | 该维度记为缺失 |
| 维度缺失 | 综合分按剩余可用维度权重归一；覆盖率 = 可用维度权重 ÷ 资产类型总权重 |
| 综合覆盖率 < 75% | 综合分缺失，评级 `NR` |
| 不满足准入门槛 | 所有维度分、综合分缺失；评级 `NR`；不参与排名与 IC |
| 同日同资产类型仅 1 只有效标的 | 横截面因子得 50 分 |
| PE/PB/PS 当前值 ≤ 0 | 该估值因子得 0 分（不是缺失） |
| 估值历史有效观测 < 500 | 该估值因子缺失 |
| 份额 5/20 日变化绝对值 > 100% | 视为异常跳变，因子缺失 |
| 行情/份额/估值短缺口 | 总收益价格指数在上市后缺失行按零收益延续（停牌/缺行按价格不变处理）；未复权原始收盘价不填充；ETF 份额最多前向填充 10 个交易日；估值最多前向填充 5 个交易日；指数收盘最多前向填充 5 个交易日 |

### 评级与排名

| 评级 | 条件 | 含义 |
|---|---|---|
| **A** | 综合分 ≥ 70 | 相对优选 |
| **B** | 60 ≤ 综合分 < 70 | 相对候选 |
| **C** | 50 ≤ 综合分 < 60 | 相对中性 |
| **D** | 综合分 < 50 | 相对偏弱 |
| **NR** | 不满足准入，或综合覆盖率 < 75% / 综合分缺失 | 不评级 |

- 综合分达到 `scoring.score_threshold`（默认 **60**）才进入研究组合候选；评级本身不构成交易信号。
- 排名只在**同资产类型内**、综合分有效的标的中按综合分降序给出；完整名单见 `scores_latest.csv` 与 `report_data.json`，研究组合按各自规则选样。
- 报告同时显示每只标的的维度分、覆盖率、因子原始值/得分以及贡献度（维度分 × 权重 ÷ 可用权重合计），用于解释综合分来源。

### 标签与风险提示

标签/风险提示只用于展示，不改变分数与权重；每只标的标签最多 4 个、风险提示最多 5 个（去重后按生成顺序截断）。

| 条件 | 展示 |
|---|---|
| 综合分 ≥ 70 / ≥ 60 / < 50 | 综合优选 / 候选 / 综合分偏弱（风险提示） |
| 个股质量 ≥ 70；质量 < 40 | 基本面强；基本面偏弱（风险提示） |
| 个股估值 ≥ 70；估值 ≤ 30 | 估值低位；估值处历史高位（风险提示） |
| 个股归母净利润同比 < 0；PE ≤ 0 | 盈利同比下滑；PE为负（风险提示） |
| 趋势 ≥ 70；趋势 ≤ 30 | 趋势向上；趋势偏弱（风险提示） |
| 资金维度 ≥ 70；资金维度 ≤ 30 | 资金关注；资金降温（风险提示） |
| 风险维度 ≥ 70；风险维度 ≤ 30 | 低波稳健；波动偏高（风险提示） |
| ETF 20 日份额变化 < −3% | 近20日份额缩减（风险提示） |
| 60 日年化波动率 > 45%；120 日最大回撤 > 20% | 年化波动率高于45%；近120日回撤较深（风险提示） |
| 综合分缺失 | 未评级（风险提示） |

## 市场状态与仓位系数

市场环境评分（0–100）以沪深300（`000300`）与观察池整体走势为输入，不随回测表现调参；`trend200`、`mom60`、`vol20` 先转为自身近 1260 个交易日（至少 250 个观测）的滚动历史分位（0–100），`breadth60` 直接取宽度百分比，再按权重合成。同一环境分也是全市场扫描的宏观维度来源（只作评分项，不用于全市场“组合”或仓位）。

| 分项 | 权重 | 定义 | 高分含义 |
|---|---:|---|---|
| `trend200` | 30% | 沪深300 收盘 / 200 日均线 − 1，在该差值自身历史中的滚动分位 × 100 | 趋势强 |
| `mom60` | 25% | 沪深300 近 60 日涨幅在其自身历史中的滚动分位 × 100 | 动量强 |
| `breadth60` | 25% | 观察池 56 个标的（不叠加流动性准入）中总收益价格指数站上 60 日均线的比例 × 100 | 市场宽度好 |
| `vol20` | 20% | 沪深300 20 日年化波动率的历史分位取反 × 100 | 波动低 |

- 环境分 = 可用分项按权重归一后的加权平均。可用分项权重合计须 ≥ 50%，否则环境分缺失（数据不足）。
- 沪深300 是**价格指数**（不复权、不含分红），只用于市场状态；个股/ETF 评分、回测与基准使用总收益价格指数。
- 阈值与仓位系数：

| 环境分 | 状态 | 仓位系数 `exposure` |
|---|---|---:|
| ≥ 55 | 进攻（`risk_on`） | 1.00 |
| 45 < 分 < 55 | 均衡（`neutral`） | 0.65 |
| ≤ 45 | 防御（`risk_off`） | 0.25 |
| 缺失 | 数据不足（`unknown`） | 无 → 研究组合空仓 |

- 目标权重：对满足 `综合分 ≥ min_score` 的前 `top_n` 名，`w_i = min(exposure ÷ 实际入选数, 单票上限)`；**单票上限截断后的余额不再分配**，留作现金。无入选或环境分缺失时全部现金。
- 回测中环境分在信号日收盘确定，下一交易日执行；环境分缺失不会“默认满仓”。
- 从 2019-01-02 起的指数历史需要约 200 个交易日形成 200 日均线、再过约 250 个交易日积累分位观测，因此完整的环境分大约在 2020 年四季度可用；回测起点 `2021-01-04` 为预热留出了空间。

## 回测规则

两条策略均基于**固定观察池、周频信号、下一交易日收盘执行、等权选样、环境系数控仓、按成交额计提成本**。回测参数来自 `config/strategy.json` 的 `backtest` 段。本节回测、净值、绩效指标与 IC 只针对核心 56 只观察池；全市场扫描不包含组合回测或 IC 诊断。

| 策略键 | 名称 | 资产池 | 选样条件 | 持仓数 | 单票上限 | 加权方式 |
|---|---|---|---|---:|---:|---|
| `etf_rotation` | ETF 多维轮动 | 29 只 ETF | 综合分 ≥ 60，按综合分降序 | `top_n=5` | 25% | 等权 × 环境系数 |
| `stock_multifactor` | 个股多因子精选 | 27 只个股 | 综合分 ≥ 60，按综合分降序 | `top_n=6` | 20% | 等权 × 环境系数 |

### 时间线与成交

1. **回测区间**：`2021-01-04` 至最新评估日（或 `build --as-of` 对应的评估日）。样本内（`in_sample`）= `2021-01-04` 至 `2023-12-29`；样本外（`out_of_sample`）= `2024-01-02` 至期末，**以 2023-12-29 收盘为基期**（`out_of_sample_start=2024-01-01`；首个样本外交易日 2024-01-02 的收益与调仓成本都计入）；全样本（`full`）为整个区间。初始资金 `1,000,000` 元，净值曲线以区间首日为 1。样本内期末与样本外基期首尾相接：`(1+样本内收益) × (1+样本外收益) = 1 + 全样本收益`。
2. **每周信号**：区间内每个 ISO 周（`W-FRI`）的**最后一个交易日收盘**计算一次综合分与环境分；使用截至当日收盘可见的数据——财报因子仅当 `公告日 < 信号日` 时可见，估值取信号日快照，行情与 ETF 份额截至信号日。2023-12-29（周五）信号在 2024-01-02 执行，归入样本外。
3. **选样**：综合分 ≥ `min_score`（60）的标的按综合分降序取前 `top_n` 名，`k` 为实际入选数（可少于 `top_n`）。目标权重 `w_i = min(exposure_t ÷ k, max_weight)`；不把单票上限截断后的余额再分配；现金权重 = 1 − Σw_i。
4. **T+1 收盘成交**：信号日 `t` 的下一个交易日 `t+1` 收盘执行；若执行日超出回测区间则跳过该周信号。执行日无未复权原始收盘价（`close_raw`，停牌/无行情）的标的，目标权重置 0、不买入；已持有但当日无原始价的标的按总收益价格指数最后值计值。
5. **总收益价格口径**：信号、执行与盯市均使用 `close`（总收益价格指数：未复权原始价与日涨跌幅链式累乘）；执行日是否可交易仍以 `close_raw`（未复权原始价）判定。仅当总收益指数没有可用涨跌幅时退回原始收盘价比值（如离线回退），此时不含分红再投资，结果应谨慎解读。基准为 510300 的总收益价格指数买入持有。
6. **成本**：单次调仓成本按成交额计提——
   `成本 = (卖出成交额 + 买入成交额) × (2.5 + 5.0) / 10000 + 个股卖出成交额 × 5.0 / 10000`。
   即：佣金 2.5bp + 滑点 5bp，买卖双边按成交额（单边 7.5bp）；个股卖出另计印花税 5bp（卖出合计 12.5bp），ETF 无印花税。成本先从调仓前权益中扣除，再按目标权重建仓。不设最低佣金，不计过户费、经手费、申赎费、管理费/托管费、冲击成本。
7. **资金记账**：允许小数份额；以调仓前权益 × 目标权重得到目标金额，与按执行日总收益价格指数重估的旧持仓比较计算买卖金额；扣除成本后的权益按目标权重购入，剩余为现金。现金收益按 0% 计（`risk_free_rate=1.5%` 只用于指标计算，不给现金计息）；不加杠杆、不做空，权重合计不超过 1。
8. **基准**：510300 沪深300ETF 总收益价格指数（按日涨跌幅链式累乘，含分红/份额折算再投资）买入持有，自回测起始日归一为 1，不计交易成本；510300 本身也在 ETF 观察池中，可能被策略选中。
9. **无未来函数**：信号只使用 `≤ t` 日收盘可得的数据；财报按公告日严格晚于信号日；执行延后至 `t+1` 收盘，不吃信号日收益或隔夜跳空；`--as-of` 在数据读取层按日期截断。行情口径与财务修订的时点偏差见方法论。
10. **换手与调仓**：每周再平衡到目标权重；按执行日总收益价格指数重估后，单标的调仓金额绝对值 ≤ `max(1 元, 调仓前权益 × 1e-7)` 时不记录为单笔交易明细（权重仍按目标重置，成本仍按全部名义变动计提）。若目标权重合计 > 1（正常配置不会发生）则归一化。

### 绩效口径

- 全样本、样本内、样本外分别独立计算：`in_sample` 以 `2021-01-04` 为基期，`out_of_sample` 以 **`2023-12-29` 收盘**为基期（包含 2024-01-02 当日收益，基准样本外为 **+24.45%**；旧口径漏计边界日，已作废）；各区间在基期归一并重算回撤，指标年化按 252 个交易日。`in_sample × out_of_sample = full`。
- 指标包括：累计收益、CAGR、年化波动、Sharpe、Sortino、最大回撤、Calmar、Beta、年化 Alpha、跟踪误差、信息比率、95% VaR、95% CVaR、月度胜率、年化换手率；基准在相同区间计算对应指标。
- **年化换手率** = `Σ_r (trade_value_r / E_pre,r) / years`：对执行日落在该区间的每次调仓，取当次买卖成交额合计（扣费前）÷ **调仓前权益**，求和后再除以区间年数。分母不是区间平均权益或期末权益（旧文档口径已更正）。
- 年度收益按自然年复利累计并给出超额与年内最大回撤；月度收益按月末净值计算。
- 指标公式、边界条件和年化换手率的口径见 [方法论 · 回测会计与指标定义](docs/方法论.md)。

> 本轮修复了 510500 份额折算重复事件错位与样本外边界漏日，并统一换手率分母（见 [缺陷审计与修复.md](docs/缺陷审计与修复.md)）。重建后的关键读数：ETF 多维轮动全样本 **−33.29%**（CAGR −6.82%、最大回撤 −36.55%、Sharpe −0.3509、年化换手 24.89）；个股多因子全样本 **+23.55%**（CAGR +3.76%、最大回撤 −22.38%、Sharpe +0.2192、年化换手 20.27）；基准全样本 −14.70%、样本内 −31.46%、样本外 +24.45%。完整分区间数值、因子 IC 与审计结论见方法论与审计记录。

> 回测是单一历史路径上的规则推演，不是未来收益的保证，也不是严格意义上的样本外验证；详见方法论“样本偏差与局限”。

## 全市场扫描扩展

全市场扫描（`fullmarket`）是 v0.2.0 新增的**当前快照筛选扩展**：在沪深北全部 A 股与全市场 ETF 上执行“全量名单 → 动态硬过滤 → 质量/估值行业中性初筛 → 候选历史深度评分”的分层漏斗，并输出独立报告。它不改变核心 56 只观察池的评分、回测与 IC 口径，也**不是全市场多年回测**：全量覆盖的是名单、快照、过滤与初筛，深度多维评分只对通过漏斗的候选池执行，因此存在漏斗选择偏差；全市场分数与核心观察池分数不可直接比较（详见[方法论 · 全市场扫描扩展](docs/方法论.md)）。

### 覆盖口径与数据源

- **名单**：上交所、深交所、北交所官网全量 A 股名单与上市日期；新浪 ETF 基金全量列表（`etf_hq_fund`）。当前快照 5,583 只股票 + 1,755 只 ETF = **7,338 只**。
- **快照**：东方财富 `RPT_VALUEANALYSIS_DET` 最新交易日估值快照（PE/PB/PS/总市值/收盘价）；`RPT_LICO_FN_CPD` 最新法定报告期业绩快照（仅 A 股、公告日 ≤ 快照日）；腾讯 `qt.gtimg.cn` 批量行情（每批 400 只，取最新价、涨跌幅、成交额、换手率）；ETF 最新价/成交额来自新浪 ETF 列表。
- **候选历史**：核心观察池成员优先复用核心 `prices_daily` 的总收益口径；其他候选从新浪 K 线取最近最多约 1,023 个交易日原始价，再用新浪复权事件（个股 `qfq.js` 因子、ETF `hfq.js` 份额因子与累计分红）合成总收益涨跌幅。历史成交额按“未复权收盘价 × 成交量”估算，不再乘 100。
- **落库**：全市场数据存放在同一 `data/quant.db` 的 `fm_market`、`fm_history`、`fm_scores`、`fm_sync_log`、`fm_meta` 五张表；核心表不受影响。
- **市场状态**：宏观维度与报告中的环境评分沿用核心系统同一套沪深300/宽度/波动环境分（当前快照为**防御 21.1 分**）；环境仓位系数只属于核心回测，不用于全市场扫描的“组合”。

### 分层漏斗（当前快照 2026-12-21）

| 步骤 | 股票 | ETF |
|---|---:|---:|
| 全量名单 | 5,583 | 1,755 |
| 剔除 ST / 风险警示 / 退市整理 | −195 | — |
| 剔除上市不足 365 天或缺少上市日期 | −152 | — |
| 剔除非 A 股权益 ETF（债券/货币/商品/海外关键词） | — | −357 |
| 剔除停牌 / 当日无成交 | −5 | −4 |
| 剔除当日成交额低于门槛（股票 0.50 亿元 / ETF 0.20 亿元） | −1,770 | −931 |
| 剔除缺少估值/财报快照 | −2 | — |
| **通过第一层过滤（进入初筛）** | **3,459** | **463** |
| 进入深度候选（初筛 TopN ∪ 核心池中通过过滤者） | 145 | 86 |
| 深度校验未通过（历史不足 / 最新日缺行情 / 20 日均额不足） | −1 | −4 |
| **通过深度校验并完成深度评分** | **144** | **82** |

股票过滤顺序为：ST/风险警示/退市整理 → 上市天数（≥365 个自然日）→ **行情抓取缺失**（腾讯首轮缺失先按 100 只小批补抓；仍缺失则计失败、“不当作停牌”，见 13.3）→ 停牌/无成交 → 当日成交额（≥0.50 亿元）→ 缺少估值/财报快照；ETF 过滤顺序为：非 A 股权益 → 停牌/无成交 → 当日成交额（≥0.20 亿元）。深度候选为“股票初筛前 120 名 ∪ 核心股票池中通过第一层过滤者”和“ETF 当日成交额前 80 名 ∪ 核心 ETF 池中通过过滤者”；候选须有 ≥250 个交易日历史、最新交易日有行情、近 20 日估算日均成交额 ≥0.30 亿元（股票）/ ≥0.20 亿元（ETF）。所有阈值来自 `config/fullmarket.json`，可用 `--stock-deep N` / `--etf-deep N` 临时覆盖候选数量。

ETF 分类已按审计修正：名称匹配前先看 `etf_include_keywords`（现金流、A50、标普A股、标普中国A股等 A 股产品直接放行），并移除货币关键词“现金”、补充日本/东证/TOPIX/新兴亚洲/亚洲/沪港深等海外关键词。当前 ETF 分类为 `a_equity` **1,398** 只、`excluded_债券` **53**、`excluded_商品` **19**、`excluded_海外` **263**、`excluded_货币` **22**；非 A 股权益合计 **357**，第一层通过 **463** 只（详见 [缺陷审计与修复.md](docs/缺陷审计与修复.md)）。

### 初筛与最终评分权重

- **初筛（仅股票）**：质量维度 45% + 估值维度 55%。质量因子：`roe_annualized` 30%、`net_profit_yoy` 25%、`revenue_yoy` 15%、`gross_margin` 10%、`ocf_to_profit_ytd` 20%；估值因子：`pe_ttm` 45%、`pb` 35%、`ps_ttm` 20%。质量/估值因子均在通过第一层过滤的股票内做**行业中性百分位**（行业内有效样本 ≥5 才行业内排名，否则回退全市场百分位）；估值方向仅用正值排名，非正 PE/PB/PS 记 0 分，缺失保持 NaN。维度或初筛综合覆盖率 <50% 时不进入初筛排名。
- **最终深度评分**：质量/估值沿用全市场初筛分（不再在候选池重排）；趋势/资金/风险在**通过历史校验的候选池内**（当前 144 只股票 / 82 只 ETF）重新横截面排名；宏观取核心系统环境分（同日同分）。缺失因子按可用权重归一，维度覆盖率 <50% 记缺失，综合覆盖率 <75% 记 `NR`。

| 维度 | 股票 | ETF | 因子（维度内权重） | 打分池 |
|---|---:|---:|---|---|
| 质量 `quality` | 20% | — | `roe_annualized` 30%、`net_profit_yoy` 25%、`revenue_yoy` 15%、`gross_margin` 10%、`ocf_to_profit_ytd` 20% | 全市场初筛（行业中性） |
| 估值 `valuation` | 15% | — | `pe_ttm` 45%、`pb` 35%、`ps_ttm` 20% | 全市场初筛（行业中性） |
| 趋势 `trend` | 25% | 40% | `ret_20` 25%、`ret_60` 30%、`ret_120` 20%、`ma200_gap` 25% | 通过历史校验的候选池内 |
| 资金 `flow` | 15% | 25% | 股票：`amount_20d`、`volume_ratio_5_60`、`amount_change_5_20`、`obv_pressure_20` 各 25%；ETF：`amount_20d` 30%、`volume_ratio_5_60` 25%、`amount_change_5_20` 25%、`obv_pressure_20` 20% | 通过历史校验的候选池内 |
| 风险 `risk` | 15% | 20% | `vol_60` 40%、`downside_dev_60` 30%、`max_drawdown_120` 30%（反向） | 通过历史校验的候选池内 |
| 宏观 `macro` | 10% | 15% | `regime_score` 100% | 核心系统环境分，同日同分 |
| **合计** | **100%** | **100%** | | |

评级与核心系统同刻度：A ≥ 70、B ≥ 60、C ≥ 50、D < 50、`NR`；只在同资产类型的深度评分池内排名。标签示例：综合分 ≥70“全市场优选”、≥60“候选”；维度 ≥70/≤30 分别给出“基本面优/基本面偏弱”“估值低位/估值偏高”“趋势向上/趋势偏弱”“资金关注（ETF 为资金活跃）/资金降温”“低波稳健/波动偏高”；个股额外提示“盈利同比下滑”“PE为负”。这些标签仅作展示，不构成买卖信号。

> 全市场 ETF 没有质量/估值维度，也不使用 ETF 份额变化（没有全市场历史份额数据），资金维度改用成交额、量比、成交额变化与量价能量代理；`ocf_to_profit_ytd` 为“每股经营现金流 ÷ 每股收益（累计口径）”，与核心观察池的 `ocf_to_profit_ttm` 不同。

### 当前快照结果（仅供说明，不构成投资建议）

2026-12-21 快照（最新法定报告期 2026-09-30；全市场环境 **防御 21.1 分**）：

- 全市场股票 5,583 只：上涨 4,714 / 下跌 777 / 平盘 92，中位涨跌幅 +1.76%，股票成交额约 1.37 万亿元；近似涨停 162 只、近似跌停 21 只。
- **股票 Top 5**：江河集团（601886，74.0，A）、理工能科（002322，73.5，A）、贵州茅台（600519，73.1，A）、晨光股份（603899，72.5，A）、海信视像（600060，70.8，A）；其后为中炬高新、川仪股份、深圳燃气、燕京啤酒、潮宏基等（展示 Top 25）。
- **ETF Top 5**：消费ETF汇添富（159928，69.6，B）、酒ETF鹏华（512690，67.7，B）、机器人ETF易方达（159530，66.7，B）、红利低波50ETF南方（515450，66.1，B）、医疗ETF华宝（512170，62.7，B）；其后为机器人ETF华夏、煤炭ETF国泰、软件ETF国泰、医药ETF易方达、中证红利ETF招商等（展示 Top 20）。

以上仅是当前快照、当前候选池内的规则化排序结果，**不是投资建议、推荐或收益预测**；重新同步或市场变化后排名会改变。完整名单与原因见 `reports/full_market_universe.csv`，全部 226 只深度评分（144 只股票 + 82 只 ETF）见 `reports/full_market_scores.csv`，展示用 Top 45 见 `reports/full_market_top.csv`。

### 报告与入口

`fullmarket build`（或 `fullmarket run`）生成 6 个全市场文件：`reports/full_market.html`（由 `templates/full_market.html.j2` 渲染的独立离线仪表盘）、`reports/全市场扫描.xlsx`、`reports/full_market_summary.json`、`reports/full_market_universe.csv`、`reports/full_market_scores.csv`、`reports/full_market_top.csv`。核心仪表盘 `reports/dashboard.html` 顶部有“**全市场扫描 ↗**”链接打开 `full_market.html`，`full_market.html` 顶部有“实时监控”入口；也可直接 `file://` 打开或经 `serve` 访问。全市场报告自带 5 项数据质量检查（名单覆盖、估值覆盖、最新财报覆盖、候选历史与深度评分、历史抓取日志）与方法/局限说明。

**关键局限（详见方法论第 13 节与[缺陷审计](docs/缺陷审计与修复.md)）**：全市场覆盖 ≠ 全市场历史回测；深度评分仅覆盖候选池，存在漏斗选择偏差；**质量/估值分位来自全市场初筛池（约 3,459 只），趋势/资金/风险来自候选池（144/82 只），参照系混合，且初筛 45/55 与最终质量+估值 35% 重复使用同一批因子（双重计分）**，Top 只是“条件于初筛候选池”的相对排名；初筛只有最新季报与当前估值快照（无历史财务修订、无历史估值分位）；行业分类来自东财，行业中性在样本 <5 时回退全市场；ETF 类别仍为名称关键词法（本轮已修正 33 只现金流误归货币、3 只 A 股产品误杀、14 只跨境产品漏网，仍可能误分）；ETF 无份额历史；候选历史成交额为估算；新浪历史最多约 1,023 个交易日（约 4 年）；最终评分与核心 56 只观察池不可直接比较；未处理涨跌停/停牌/申赎/税费；没有任何交易指令或收益保证。以上高优先级方法缺陷本轮未改口径，不能因报告重建而忽略。

## 实时监控台

实时监控台（`live`，v0.2.0）解决“收盘报告是静态的”问题：用腾讯批量行情轮询，把最新价格、涨跌、成交额、换手与量能叠加到**最近收盘的静态综合分与评级**上，页面每 2 秒无刷新更新。它是**行情叠加观察工具，不是全量实时重算，也不是交易信号**：盘中不重算历史因子、综合分、评级、IC 或组合；`live_strength` 只是临时的盘中相对分；没有逐笔/盘口/WebSocket，也不做自动下单。

### 启动与访问

```powershell
python -X utf8 -m quantlab live                    # 首轮约 4 秒 → 本地服务 http://127.0.0.1:8767/realtime.html
python -X utf8 -m quantlab live --once             # 只抓一轮：生成 realtime.html + rt_snapshot.json 后退出
python -X utf8 -m quantlab live --port 8767 --host 127.0.0.1 --interval 15 --no-browser
```

- `live`：先拉一轮全市场行情（5,583 只股票 + 1,755 只 ETF + 6 个指数；首次约 4 秒），再启动本地 HTTP 服务，**同时服务整个 `reports/` 的静态文件与 `/api/live`**；`/`、`/live`、`/realtime` 会跳到 `/realtime.html`。默认端口 8767、仅监听 `127.0.0.1`，默认自动打开浏览器（`--no-browser` 关闭），`Ctrl+C` 停止。`--interval` 为交易时段的服务端轮询间隔（默认 15 秒，最小 2 秒）。
- `live --once`：抓一轮并写 `reports/realtime.html`、`reports/rt_snapshot.json` 与一行 `data/realtime/history.jsonl`，随后退出（不启动服务、不打开浏览器）。
- **`serve` 不提供 `/api/live`**：经 `serve` 打开实时页时，页面每 2 秒请求失败并显示“重连中”，继续展示内嵌的离线快照；需要自动刷新请用 `live`。**直接 `file://` 打开 `realtime.html` 也可以自动更新**：页面会尝试连接本机 `http://127.0.0.1:8767/api/live`（CORS 已允许 `file://`），只要 `live` 服务在运行，每 2 秒自动拉取；服务未运行则保留内嵌快照并显示“重连中”提示。也可用 `realtime.html?api=http://127.0.0.1:8767` 指定端口。一键启动可双击项目根目录的 `启动实时监控.bat`。
- 入口：核心 `dashboard.html` 与 `full_market.html` 的 topbar 均新增“实时监控”链接；`realtime.html` 也提供返回核心仪表盘、全市场扫描的链接。

### 全系统盘中静默刷新（v0.2.1）

- **不整页刷新、不丢界面状态**：各页只更新需要变的文本/数字，不重新加载页面，不重置搜索、筛选、排序、标签、滚动位置或打开的详情。
- **统一行情条**：`dashboard.html`、`full_market.html`、`reference_strategy.html`、`library.html` 右下角新增轻量行情条，盘中每 2 秒从本机 `http://127.0.0.1:8767/api/live/light` 拉取并**原位**更新：沪深300/上证/创业板涨跌、全市场涨跌家数、行情源时间。非交易时段自动放慢到 30 秒；服务未启动时仅显示“重连中”，不打断阅读。
- **全市场候选行**：`full_market.html` 候选表的“涨跌幅/成交额”列已加 `data-ql-*` 挂钩，盘中随同一轻量接口原位更新；只更新行情列，不重算静态评分/排名。其余速览、漏斗、环境等仍标注为 2026-12-21 收盘快照。
- **参考组合页**：`reference.html` 同样支持 `file://` 自动连接本机 `/api/live`；持仓最新价/涨跌幅原位更新，其余基本面与触发价保持静态。已实测 29/29 持仓覆盖。
- **`realtime.html`**：原有完整实时页继续每 2 秒读取 `/api/live`，保留全部筛选/排序/抽屉状态，所有实时字段更新。
- **连接方式**：`file://` 页面默认连 `http://127.0.0.1:8767`（`/api/live` 与 `/api/live/light` 已开放 CORS）；可用 `?api=http://127.0.0.1:端口` 指定其他端口。`python -X utf8 -m quantlab live` 或双击 `启动实时监控.bat` 启动本机服务后，全系统页面自动进入盘中静默更新。
- **轻量接口**：`/api/live/light` 仅返回指数、市场宽度、核心+候选行情（约60KB），避免每个页面每2秒拉取 380KB 的完整实时包；完整明细仍走 `/api/live`。

### 数据源、轮询与行情状态

- **行情源**：腾讯公开批量行情 `qt.gtimg.cn`（`fetch_tencent_quotes`，每批 400 只）：全市场 5,583 只股票 + 1,755 只 ETF 的最新价、涨跌幅、成交额、换手率、量比、开高低收、前收、行情时间；另加 6 个指数（000300 沪深300、000001 上证指数、399001 深证成指、399006 创业板指、000905 中证500、000852 中证1000）。**不是交易所直连、不是逐笔/盘口行情**；当前一轮约 3.65 秒（一般 3–5 秒）。
- **刷新节奏**：服务端在**交易时段**按 `--interval` 轮询（默认 15 秒）；**午休/非交易时段**自动放慢到 `max(60, 2×interval)` 秒（默认 60 秒）。页面每 2 秒 `fetch('/api/live', {cache:'no-store'})`；请求成功显示“实时连接”，失败保留上次数据并显示“重连中”，恢复后自动继续。首次启动必须等首轮行情完成（约 4 秒）后才开始监听。
- **行情状态**（`market_status`，按北京时间与行情时间综合判断）：交易中（09:30–11:30、13:00–15:00）、集合竞价（09:15–09:25）、待开盘（09:25–09:30）、午间休市（11:30–13:00）、未开盘（09:15 前）、已收盘（15:00 后且行情日期为当天）、周末休市；若行情时间不是当天，则显示“休市 · 最近交易日快照”（节假日按实际行情日期）。**当前实测行情源时间为 16:15:00、状态“已收盘”**——行情源时间可能晚于 15:00 收盘，不代表仍在连续竞价。
- **行情时间与错误**：`runtime.quote_time` 取本轮行情时间戳的最大值；`runtime.poll_duration_sec` 为轮询耗时；`runtime.quote_errors` 为本轮请求错误数；当前为 **0**。某标的无有效行情（价格为缺失/≤0）时，该标的会从 `core` / `candidates` 中省略；缺行情的指数价格为空。`runtime.next_poll_sec` 给出下一轮等待秒数（当前 60）。
- 实时监控**不写 `quant.db`**，也不改动任何静态报告；只写 `reports/realtime.html`、`reports/rt_snapshot.json` 与 `data/realtime/history.jsonl`。

### 页面 5 个标签

| 标签 | 内容 |
|---|---|
| **实时总览** | 行情状态、6 个指数、全市场涨跌/成交额广度、环境分、核心与候选数量、Top 5 速览、数据质量与轮询状态 |
| **核心观察池 56** | 56 只核心标的的实时表：搜索、评级/范围筛选、表头排序；点击行打开详情抽屉（静态综合分、维度分、标签/风险、实时价/涨跌/量比/`amount_ratio`/`live_strength`、是否研究组合持仓） |
| **全市场候选 226** | 144 只股票 + 82 只 ETF 全市场候选的同类实时表与详情（静态分来自全市场深度评分；无质量/估值维度的 ETF 不显示对应维度） |
| **异动与榜单** | 异动提醒列表；股票涨幅榜 Top 12、跌幅榜 Top 12、成交额榜 Top 15；ETF 涨幅榜 Top 8、成交额榜 Top 8（股票榜剔除 ST/风险警示） |
| **实时口径** | 静态分与实时叠加的口径、`amount_ratio` / `live_strength` 公式、异动规则、轮询流程、命令与限制、数据来源 |

页面为单文件、CSS/JS 内联、无外部资源；深/浅色切换、搜索/筛选/排序/打开的详情在轮询更新中保持；快照内嵌在 `window.__INITIAL__`。异动规则与实时评分的完整定义见[方法论第 14 节](docs/方法论.md)。

### 静态分与实时字段

`core` 与 `candidates` 中的 **`static_composite`、`static_rank`、`rating`、`dimensions`、`tags`、`flags` 来自最近一次收盘快照**（当前 `core_snapshot_date` 与 `fullmarket_snapshot_date` 均为 `2026-12-21`），盘中**不重算**。实时只更新以下字段：

| 字段 | 含义 |
|---|---|
| `price`、`pct_chg`、`amount_cny`、`turnover_rate`、`volume_ratio`、`open`、`high`、`low`、`prev_close`、`quote_time` | 腾讯行情字段（`pct_chg` 为百分点，成交额单位元） |
| `amount_ratio` | **当日累计成交额 ÷ 近 20 日日均成交额**。20 日均额 `avg_amount_20d` 对深度候选取 `fm_history` 最近 20 条 `amount` 均值；核心池不在全市场深度名单时退回 `prices_daily` 最近 20 条。**早盘该比值天然 < 1**，不能直接当异常放量。 |
| `live_strength` | **临时盘中观察分（0–100）**：`0.6 × 当日涨跌幅横截面分位 + 0.4 × amount_ratio 横截面分位`。分位用平均秩映射（同值同分；仅 1 个有效样本记 50）；**核心 56 池与全市场 226 候选池分别计算**，每个池内按同资产类型（股票/ETF）排名，不跨池混合。涨跌幅缺失则 `live_strength` 为空；`amount_ratio` 缺失时只用涨跌幅分位；保留 1 位小数。 |
| `is_model_holding`、`model_weight`（仅核心池） | 是否属于当前核心研究组合及组合权重（来自收盘报告，静态展示，不是实时调仓建议） |
| `quote_valid` | 该标的本轮是否有有效价格（无效者不进 `core` / `candidates` 列表） |

`live_strength` **不是综合分**：不改变 `static_composite` / 评级，不进入研究组合、回测或 IC，也没有经过历史验证；它只解决“同一池内今天谁更强/更活跃”的盘中相对比较。

### 异动提醒（`alerts`）

- **首轮（服务启动/`--once` 首次轮询）状态提醒**：当日涨幅 ≥5%（`state_up` 强势上涨）、跌幅 ≤−5%（`state_down` 明显下跌）、`amount_ratio ≥ 1.5`（`volume` 成交额高于20日均额）。
- **之后按相邻两轮比较**：`pct_chg` 变化 ≥ +0.8 个百分点 → 盘中拉升（`up`）；≤ −0.8 个百分点 → 盘中回落（`down`）；`amount_ratio` 向上穿越 1.5 / 2.0 / 3.0 → 量能放大（`volume`，每轮最多一条该标的量能提醒）。
- 提醒按 `severity` 降序，最多保留 **24 条**；`time` 为行情时间。提醒生成不依赖 `is_trading` 标记：**休市时行情通常不再变化，因此一般没有新的相邻轮询提醒**，但首次启动仍可能从最近收盘行情给出状态提醒。
- 当前快照（`--once` 首轮）：**21 条**（7 条强势上涨 + 14 条量能提醒）；`quote_errors=0`、`poll_count=1`、轮询耗时 3.65 秒、`next_poll_sec=60`（默认 `--interval 15`）。

### 实时监控的局限

1. **轮询而非流式**：腾讯公开批量行情轮询，不是交易所直连、逐笔、盘口或 WebSocket；3–5 秒/轮 + 服务端间隔（交易时段 15 秒）意味着最多数十秒级延迟，无法满足 tick 级/高频需求；免费接口可能限流、延迟、缺失或字段变更。当前行情时间 16:15 已晚于收盘，状态为“已收盘”。
2. **静态分不重算**：综合分、评级、历史因子、IC、研究组合都停留在最近收盘快照；盘中价格变化不进入历史因子或回测；`live_strength` 是临时相对分，未做 IC/回测/稳健性检验，不能替代综合分。
3. **相对分的范围敏感**：`live_strength` 依赖同池同资产类型排名；核心 56 与全市场 226 是两套池子；缺失行情会改变排名基数；`amount_ratio` 早盘天然 <1、尾盘与开盘不可直接比较；20 日均额来自候选历史（估算成交额时也有估算误差）。
4. **异动规则是启发式**：5% / 0.8pp / 1.5–3.0× 阈值未优化；首轮会给出较多状态提醒；休市/行情未更新时通常无新提醒，但不代表无风险；提醒数量上限 24 条；不是交易信号。
5. **覆盖边界**：实时页只覆盖核心 56 与全市场深度候选 226（以及 6 指数、全市场广度/榜单），不覆盖全市场 7,338 只的逐只实时表；广度基于有有效行情的股票（含 ST），榜单剔除 ST；ETF 榜单只含全市场 ETF 中的有效行情者；无盘口/资金流/逐笔/北向等细粒度数据。
6. **运行与安全**：`live` 是本地长驻进程，`Ctrl+C` 后停止刷新；无认证/权限控制，默认仅绑定 `127.0.0.1`，不建议暴露公网；`serve` 无 `/api/live`；`file://` 仅显示内嵌快照；服务重启后首轮按“首轮状态提醒”重新开始，相邻轮询差值提醒会重置；`history.jsonl` 只保存聚合广度与提醒数量，不保存逐只历史。
7. **不构成交易建议**：无自动下单、无持仓/风控/止损/交易成本处理；行情可能延迟或错误，据此操作风险自担。

## 参考组合与决策台

参考组合扩展（`reference`，v0.2.0）来自用户提供的雪球主理人 **一舟轻渡_** 的两个公开组合：[高成长价值先锋 ZH3443358](https://xueqiu.com/P/ZH3443358) 与 [新质策略先锋 ZH3435885](https://xueqiu.com/P/ZH3435885)。目标不是“抄作业”，而是：**看清组合实际持仓与偏好 → 用历史调仓记录做行为复盘 → 以用户指定的「高增长高质量」核心逻辑，给出可逐项复核的条件判断与未来辅助决策**。它是**参考组合研究台**，不是跟投、荐股或收益承诺；两个组合是**雪球模拟组合**（非真实资金交易），且所有历史统计都是描述性的，非因果、非预测。

### 数据来源、快照与边界

- **本地数据**（`data/reference/`，6 个文件；`reference build` 离线读取）：两个组合的 2026-12-21 快照 JSON（持仓/权重/行业/组合收益/主理人原话）、两份唯一化调仓事件 JSON（高成长 334 条 = 用户 258 + 系统 76；新质 155 条 = 用户 125 + 系统 30）、`ref_daily_prices.csv`（85 只股票复权日线，85,283 行，2022-09-15 ~ 2026-12-21）、`ref_fundamentals_history.csv`（85 只 PIT 财报，2024Q3–2026Q3，11 期，933 行；详见下一章）。
- **抓取**：雪球公开组合页面与调仓接口需登录访问；本轮由已登录浏览器读取并落盘，`fetched_at=2026-12-21T21:03:36+08:00`。`reference build` **不联网、不更新雪球快照**；要刷新持仓/事件需重新抓取并写回 `data/reference/` 后重建。
- **时间口径**：组合快照与行情 `as_of=2026-12-21`；基本面来自最新法定报告期 **2026-09-30**（`fm_market` 快照）；历史调仓的远期收益用本地复权日线近似执行日收盘计算（见下）。
- **组合原话**（证据，非结论）：主理人表示“以持有为主要形式非换仓调仓”、逻辑上不会调出新易盛/中际旭创/沪电股份等高质地核心；“连续18年净利润复合增长率超过18%”“沪电太便宜了”等为其自述偏好。详见 [docs/参考组合分析.md](docs/参考组合分析.md) 与 `docs/xueqiu_*.png` 截图。

### 当前组合快照（2026-12-21）

| 指标 | 高成长价值先锋 ZH3443358 | 新质策略先锋 ZH3435885 |
|---|---:|---:|
| 创建日 | 2025-02-12 | 2025-01-11 |
| 累计总收益 / 近1月 | **+45.36%** / +8.63% | **+37.05%** / +8.81% |
| 近3个月（vs 沪深300） | **−28.95%**（−12.26%，跑输 16.69pp） | **−28.43%**（−12.26%，跑输 16.17pp） |
| 近3个月调仓次数 / 赚钱次数 | 23 / 10 | 2 / 0 |
| 当前持仓数 / 现金 | 22 / 0.45% | 18 / 0.23% |
| 前五大持仓权重 | **52.19%** | 38.25% |
| 前三大行业 | 电子 31.90%、通信 25.13%、有色 18.37%（75.4%） | 电子 27.10%、有色 26.70%、通信 17.30%（71.1%） |
| 高增长高质量覆盖（用户门槛） | **54.51%**（13/22 只） | **50.50%**（9/18 只） |
| 未同时达标权重 | 45.04% | 49.27% |
| 加权营收 / 净利同比 | +93.89% / +253.59% | +85.92% / +240.23% |
| 加权 ROE（年化） | 37.72% | 35.83% |

两者高度集中在 **AI 算力硬件链（光模块/PCB/铜连接/存储）与有色资源**，近 3 个月回撤明显大于沪深300；高增长高质量门槛只覆盖约一半权重。高成长第一大持仓 **沃尔核材 22.63%**（中际旭创 9.55%、新易盛 8.32%、沪电股份 6.31%）；新质更分散，但第一大也是沃尔核材 10.03%、中远海控 7.92%、沪电股份 7.53%。主理人页面显示的高收益属于**模拟组合页面口径**，不是真实资金业绩；当前权重/收益仅为时点快照。

### 用户「高增长高质量」门槛与体检

配置在 `config/reference_portfolio.json`（用户口径，不是平台核心评分的替代）：

- **高增长**：营收同比 ≥ **15%** 且 净利润同比 ≥ **20%**；
- **高质量**：ROE（年化）≥ **15%** 且 毛利率 ≥ **20%**；
- **观察项**：经营现金流 / 净利润 < **0.6** 单列提示，**不直接判失败**；
- **候选池附加条件**：非 ST、当日成交额 ≥ 0.5 亿元、PE_TTM > 0；再叠加上述四项门槛。

机械判定结果：高成长 **13/22 只、权重 54.51%** 同时达标；新质 **9/18 只、权重 50.50%**。高成长权重最高但未同时达标的是 **沃尔核材 22.63%**（营收 +22.34%、净利 +6.77%、ROE 12.88%、毛利 28.88% → 双项待验证，另有 120 日回撤>20%）；新质未达标权重包括沃尔核材 10.03%、中远海控 7.92%（增长待验证）、紫金矿业 5.98% 等。OCF/利润 <0.6 的观察项：新易盛 0.13、中际旭创 0.34、沪电股份 0.48 等。基本面为 **2026-09-30 单期快照**，高增速可能来自低基数/周期高点，不能把“高增长高质量”当作未来回报保证或“必须卖出”的结论。

### 历史调仓怎么算、读到什么

**方法**（完整定义见方法论第 15 节）：只用**用户成功**调仓；按“执行日 + 标的”聚合同日多次记录（`prev_weight` 取首条、`target_weight` 取末条），剔除首日建仓，`|Δ目标权重| ≥ 1pp` 才计“有意义调仓”；收益用新浪复权日线近似执行日收盘（实际首个交易日与事件日相距 ≤7 日），基准 000300，观察前 20 日与后 5/20/60 日收益及超额。微小拆单、系统调仓、分红送配或已撤销记录不计入有意义调仓；原始事件条数 ≠ 换手。

| 历史调仓指标 | 高成长价值先锋 | 新质策略先锋 |
|---|---:|---:|
| 唯一事件（用户 / 系统） | 334（258 / 76） | 155（125 / 30） |
| 用户成功事件 / 调仓日 | 229 / 129 | 118 / 52 |
| 有意义调仓（加 / 减） | **87**（42 / 45） | **93**（42 / 51） |
| 单边累计换手（权重口径） | 214.3pp | **310.6pp** |
| 加仓前20日平均涨幅 | **−0.83%**（小幅回撤后加） | **+2.77%**（顺势加） |
| 减仓前20日平均涨幅 | **+14.94%**（大涨后减） | **+6.95%**（上涨后减） |
| 加仓后20日超额 / 胜率 | +4.66% / 51.3%（n=39） | +0.23% / 42.9%（n=42） |
| 减仓后20日超额 / 胜率 | +4.95% / 58.5%（n=41） | −2.13% / 33.3%（n=51） |
| 加仓后60日超额 / 胜率 | +14.62% / 48.4%（n=31） | −2.43% / 30.0%（n=40） |
| 减仓后60日超额 / 胜率 | +13.05% / 48.4%（n=31） | −9.89% / 17.6%（n=51） |

**可读出的行为特征（描述性，不是因果）：**

- **高成长价值先锋**更像“高质量成长核心持有 + 小回撤加仓、涨多兑现”：加仓前 20 日均值 −0.83%，减仓前 20 日 +14.94%——不是“下跌后割肉”。加仓后 20/60 日超额为正（+4.66% / +14.62%），但减仓后 20/60 日仍为正超额（+4.95% / +13.05%），说明**部分减仓偏早、卖出后仍上涨**，也可能只是小幅再平衡，不必解释为看空。
- **新质策略先锋**更偏“强势中顺势加减”：加仓前 +2.77%、减仓前 +6.95%；早期换手极高（**2025-01 单月 75 笔有意义调仓、单边换手 245.7pp**），之后明显降频；减仓后 60 日平均跑输基准 9.89pp，事后看部分减仓避开了后续下跌；但加仓后 60 日平均跑输 2.43pp，**“追势加仓”同样不保证**。
- **解读边界**：仅 1.5–2 年历史、样本重叠、20/60 日窗口高度重叠；2025–2026 科技/AI 行情与近期回撤主导结果；未做显著性/风格中性/成本模拟。**不能证明主理人“判断能力”或把历史规律当作未来因果。**

### 集中度触发器与复核清单（条件判断，不是目标价/买卖信号）

当其他持仓不变、仅某只股票（或某行业整体）上涨 `r` 时，该持仓权重从 `w` 变到 `w'`：

```text
w' = w × (1 + r) / (1 + w × r)
反解达到下一档目标权重 t 所需涨幅：r = (t − w) / [w × (1 − t)]
```

`w`、`t` 为占组合的比例；阈值取“当前权重之上的下一档”（单票 10/15/20/25%，行业 20/25/30/35/40%）；`参考触发价 = 快照价 × (1 + r)`。这是 **ceteris paribus 的机械触发器**：其他持仓、现金、份额、成本、涨跌停、主理人未来操作都未考虑，**不是目标价、止损价或买卖建议**。关键触发：

| 组合 | 持仓 / 行业 | 当前权重 | 下一档 | 触发涨幅 | 参考触发价 |
|---|---|---:|---:|---:|---:|
| 高成长价值先锋 | 沃尔核材 | 22.63% | 25% | +14.0% | 15.81 元 |
| 高成长价值先锋 | 中际旭创 | 9.55% | 10% | +5.2% | 468.91 元 |
| 高成长价值先锋 | 电子行业 | 31.90% | 35% | +15.0% | — |
| 新质策略先锋 | 沃尔核材 | 10.03% | 15% | +58.3% | 21.96 元 |
| 新质策略先锋 | 中远海控 | 7.92% | 10% | +29.2% | 22.75 元 |
| 新质策略先锋 | 有色金属行业 | 26.70% | 30% | +17.7% | — |

完整触发器（含新易盛、沪电、长鑫、紫金等）与计算见 `reference.html` 与 [docs/参考组合分析.md](docs/参考组合分析.md)。**“未来一周”复核顺序**：① 先核对权重≥5% 但未同时达标的持仓（高成长：沃尔核材、比亚迪；新质：沃尔核材、中远海控、紫金矿业、赤峰黄金、海康威视等），确认是低基数/周期高点还是暂时回落；② 用触发器提前决定“涨到下一档再平衡到多少/保留多少”，而不是临时情绪决策；③ 先定风险预算/最大回撤容忍度——当前多只核心持仓 120 日回撤>20%、近 3 月跑输 16–17pp，不应只因“跌得多”摊薄；④ 跟踪 OCF/利润 <0.6 的核心持仓（中际旭创、新易盛、沪电等）的利润含金量；⑤ 候选池只作同行业补位/复核线索。

### 高增长高质量候选池

- 在全市场 `fm_market` 股票（2026-09-30 基本面快照）中，取非 ST、成交额≥0.5亿元、PE_TTM>0 且同时满足高增长与高质量的股票 → **严格通过 216 只**。
- 按 **成长质量分** 降序（增长分与质量分各 50%）；**同一行业最多 3 只** → **短名单 30 只**（如石药创新、长鑫科技、泽璟制药、东芯股份、宏景科技、迪哲医药、荣昌生物、源杰科技等）。候选未做估值/趋势筛选，PE 差异大（如源杰科技约 88.7 倍）；`in_reference` 标明是否已在该组合中。**候选不是买入建议**，只作同行业补位/复核线索。
- 打分口径：`growth_score` = 营收同比、净利同比的横截面百分位均值；`quality_score` = ROE 年化、毛利率、OCF/利润的百分位均值；`value_score` = 正值 PE/PB/PS 的反向百分位均值；`growth_quality_score = 0.5×成长 + 0.5×质量`；`gq_value_score = 0.4×成长 + 0.4×质量 + 0.2×估值`。候选池与核心/全市场 226 打分池相互独立，不可混用。

### 页面、命令与实时叠加

- `python -X utf8 -m quantlab reference build --as-of 2026-12-21`：离线读取 `data/reference/`（6 文件）、`fm_market` 与 `index_daily`，一次生成 `reports/` 的 **15 个参考相关文件**（决策台 5 + PIT 调仓分析 4 + 参考策略 6）；有模板时渲染 `reference.html` / `reference_strategy.html`。详见[参考相关报告（15 个）](#参考组合相关报告15-个--决策台-5--历史调仓分析-4--参考策略-6)、[新章节](#历史调仓系统分析与高增长高质量参考策略)与[方法论第 15–16 节](docs/方法论.md)。
- **入口与页面**：核心 `dashboard.html`、`full_market.html`、`realtime.html` 的 topbar 均新增“**参考组合**”链接，指向 `reference.html`；参考页也有返回入口。`reference.html` 6 个标签：**组合总览 / 高成长价值先锋 / 新质策略先锋 / 历史调仓逻辑 / 高增长高质量候选 / 决策触发与方法**；持仓表支持搜索/匹配标签/行业筛选/排序与详情抽屉，候选池支持搜索/行业/未持有筛选，含月度换手、历史调仓统计、触发器表与复核清单。
- **实时行情**：`live` 的 `/api/live` 新增 **`reference` 数组（29 只去重股票）**与 **`reference_meta`**（`n_symbols=29`、`n_portfolios=2`、`as_of`）；每条含 `symbol`、`name`、`industry`、`asset_type="stock"`、`portfolios`（在哪些组合及权重）、`avg_amount_20d`、`pe_ttm` 与实时 `price`/`pct_chg`/`amount_cny`/`turnover_rate`/`volume_ratio`/`amount_ratio`/`quote_time`。参考组合**不参与 `live_strength` 与异动提醒**（只叠行情）；`live` 不更新持仓权重、历史事件或 `reference_analysis.json`。`reference.html` 经 `live` 打开时每 2 秒读取 `/api/live` 的 `reference`，用最新价/涨跌幅覆盖持仓行情（显示“实时连接”）；`file://` 或 `serve` 静态服务下使用内嵌快照（`serve` 无 `/api/live`，显示“重连中”）。

### 参考组合的局限

1. **模拟组合≠真实交易**：雪球组合页面自身提示“组合数据与实际操作结果存在差异”；累计收益/近3月表现/调仓次数均为页面口径，非真实资金、税费、滑点后的业绩。
2. **样本小、区间短、非因果**：仅两个主理人组合、约 1.5–2 年；20/60 日收益窗口大量重叠；2025–2026 AI/有色行情主导；未做显著性、风格/行业中性、成本或容量分析；历史调仓的“超额”不能证明主理人能力或预测未来。
3. **单期财务门槛**：高增长高质量按 2026-09-30 单期营收/净利同比、ROE 与毛利率机械判断；低基数、周期高点、一次性收益、会计口径与后续修订都会影响；OCF/利润<0.6 只是观察项；PE>0 等候选条件也会剔除亏损成长股。
4. **调仓事件口径**：只统计用户成功事件；同日多次聚合为净变化、首日建仓剔除、≥1pp 阈值与 7 日执行日匹配均为研究假设；分红送配/系统事件、微小再平衡与“有意义调仓”定义不同，原始条数不可直接当换手；主理人页面原话只是自述，不能验证真实意图。
5. **触发器是条件算术**：`w'=w(1+r)/(1+wr)` 假设其他持仓、现金、份额不变，忽略申赎、成本、涨跌停与后续调仓；行业触发按快照行业权重整体上涨计算；不是目标价或买卖信号。
6. **候选池不是推荐**：全市场基本面单期快照 + 成长质量排序 + 同行业最多3只；未叠加估值/趋势/风险，未做历史回测；短名单可能包含高位/高估值/周期股；`in_reference` 仅标记是否已在组合中。
7. **数据与更新**：雪球数据需登录抓取、非自动更新；当前快照 2026-12-21，之后持仓/权重/事件可能变化；雪球字段/口径可能调整；`reference build` 只反映本地快照；`live` 只叠加 29 只参考持仓行情，不刷新基本面/权重。
8. **不构成投资建议**：不提供跟投、荐股、目标价、自动下单或收益承诺；任何决策需结合个人风险承受能力、资金期限与独立研究。

## 历史调仓系统分析与高增长高质量参考策略

在「参考组合与决策台」之上，本轮增加两项连续工作：**① 用点时点（PIT）财报系统复盘历史调仓**（`quantlab/reference_adjustment.py`，4 个报告）；**② 把复盘出的规则写成正式研究策略回测**（`quantlab/reference_strategy.py`，6 个报告，页面 `reference_strategy.html`）。专题分析见 [docs/历史调仓系统分析.md](docs/历史调仓系统分析.md)，完整定义见[方法论第 16 节](docs/方法论.md)。**重点说明：策略是在两个雪球模拟组合历史/当前出现过的 85 只参考池内做选择，不是全市场策略；仅约 1.8 年样本、集中在 AI/科技行情，最大回撤 −46.22%、Beta 1.93，不能当作可外推的 alpha，也不构成投资建议。**

### PIT 方法与桶

- **点时点财报**：从东方财富取 85 只相关股票 **2024Q3–2026Q3 共 11 个报告期、933 行**（`data/reference/ref_fundamentals_history.csv`）；对每个调仓日，**只使用公告日严格早于该日的最近一期**，避免“先知道结果再分类”。季度 ROE 年化 = `WEIGHTAVG_ROE × 4/q`（Q1×4、Q2×2、Q3×4/3、Q4×1）；同比为报告期累计同比。
- **门槛**：高增长 = 营收同比 ≥15% 且 净利同比 ≥20%；高质量 = ROE 年化 ≥15% 且 毛利率 ≥20%；OCF/利润 <0.6 为观察项（不直接判失败）；流动性候选另看近 20 日估算日均成交额 ≥0.5 亿元。
- **PIT 桶**：`GQ`（高增长高质量）、`growth_only`（高增长·质量待验证）、`quality_only`（高质量·增长待验证）、`neither`（双项待验证）、`unknown`（数据不足）。
- **阶段**：P1 建仓/高频探索（2025-01–06）、P2 加仓/扩散（2025-07–12）、P3 高位回撤/再平衡（2026-01–12）。按 `status='success'` 计成功事件高成长 **305**、新质 **148**（含用户+系统）；有意义调仓仍只用用户成功事件、按执行日+标的聚合、剔除首日建仓、|Δ目标权重|≥1pp 才计入（高成长 87 / 新质 93）；目标权重按公开调仓历史重构并归一（近似值，不还原逐日漂移）。

### 历史调仓系统分析（PIT）关键发现

**GQ 权重演化（按公开目标权重重构的月末近似值）**

| 阶段 | 高成长 GQ | 高成长 有意义调仓 / 单边换手 | 新质 GQ | 新质 有意义调仓 / 单边换手 |
|---|---:|---:|---:|---:|
| P1 2025-01–06 | 72.0% → **68.4%** | 7 笔 / 10.2pp | 20.0% → **54.9%** | 80 笔 / **229.3pp** |
| P2 2025-07–12 | 68.2% → **55.8%** | 17 笔 / 19.0pp | 56.4% → **42.8%** | 9 笔 / 10.3pp |
| P3 2026-01–12 | 55.4% → **54.0%** | **63 笔 / 58.0pp** | 42.6% → **57.6%** | 4 笔 / 4.2pp |

- **方向总体对齐 GQ，但不是纯 GQ 策略**：高成长有意义加仓权重 **92.91pp**，其中流向 PIT-GQ **50.67pp（54.5%）**、流向“增长为正（GQ + growth_only）” **66.67pp（71.8%）**；减仓合计 **−81.34pp**，其中 neither **−43.43pp**、GQ 仅 −13.74pp。新质加仓 224.4pp 中 GQ 53.8%、增长为正 64.5%；减仓 −263.29pp 中 neither −83.8pp、GQ −132.62pp（早期大额调仓使数字偏大）。约 28–36% 的加仓流向非 GQ，**不是“只买 GQ、清仓非 GQ”**。
- **高成长 GQ 占比下降、集中度上升**：2025-02-19 初始 GQ 73.6%、neither 0%、Top1 5.1%、Top5 23.5%；2026-12-15 为 GQ 54.0%、neither 31.4%、现金 0.7%、Top1 23.3%、Top5 52.7%。2026Q1 财报季后一批原 GQ 被降级，GQ 权重 2026-04 一度降至约 42%，之后靠源杰科技、艾力斯、长飞光纤等新进标的回升。
- **调仓节奏**：高成长大部分有意义动作集中在 2026 年回撤阶段（P1/P2/P3 = 7/17/63 笔，换手 10.16/18.95/58.01pp）；新质早期换手极高（P1 **80 笔 / 229.3pp**），之后降频（9/4 笔）。回撤期加仓/换手是否改善结果，无法归因。
- **沃尔核材“降级未减仓”**：2025Q3、2025 年报均为 PIT-GQ（2025 年报营收 +22.0%、净利 +35.0%、ROE 年化 19.05%）；**2026Q1（公告 2026-04-24）营收 +15.5%、净利 −7.6%、ROE 年化 10.4% → neither**，2026H1、Q3 仍 neither。全部 7 笔 ≥1pp 有意义加仓都发生在其仍为 GQ 时（2025-03、2025-09、2025-11、2026-01、2026-03 等）；降级后**未见 ≥1pp 有意义减仓**，2026-12-15 仍小幅加至 23.00%，当前实际权重 **22.63%、neither**。缺的是“财报降级 → 强制复核/减仓触发器”，不是明知降级还重仓加仓。
- **大额加仓不保证超额**：2026 年多笔 60 日跑输——华鲁恒升（2026-04-29，+4.0pp，当时 neither）60 日超额约 **−25.0%**；胜宏科技（2026-05-11，+3.0pp，GQ）约 **−39.6%**；长飞光纤（+4.0pp，growth_only）20 日 +14.8% 但 60 日约 **−22.0%**；沃尔核材（2026-01-29，+6.12pp，GQ）约 **−16.4%**。2025 年部分加仓（瑞可达、长飞光纤、沃尔核材 9 月）较好——结果高度依赖 2026 年行情与个股选择，不能简单归因于规则。大额减仓也有“卖对”（精达股份 2026-01-26，−4.2pp，后 60 日 −16.1%）与“卖飞”（恒铭达 2025-07-29，−3.92pp，后 60 日 +24.0%）。
- **长期核心与生命周期**：高成长 43 只曾持有、22 只当前仍在、21 只退出；11 只建仓期标的仍持有（中际旭创约 645 天、沪电股份约 649 天、天孚通信约 648 天、兴业银锡约 648 天、沃尔核材约 670 天）。新质 53 只曾持有、18 只当前仍在、35 只退出；中远海控 PIT 桶多次在 quality_only/neither 间切换。详见 `reference_lifecycle.csv`、`reference_weight_history.csv` 与[专题分析](docs/历史调仓系统分析.md)。

### 高增长高质量参考策略：规则

配置在 `config/reference_strategy.json`；规则来自历史复盘，是**抽象与简化，不是对主理人真实策略的复刻**：

1. **研究池**：参考组合同期/当前出现过的 **85 只 A 股**（明显选择偏差，非全市场）。
2. **PIT 筛选**：信号日前已公告财报满足 GQ，且近 20 日估算日均成交额 ≥ **0.5 亿元**；按 PIT 成长质量分（成长 0.5 + 质量 0.5）排序取 **Top 10**，**同一行业最多 3 只**。
3. **配置**：等权基准约 **10%/只**，单只上限 **12%**。
4. **持有带**：现有 GQ 持仓权重在基准的 **90%–110%** 内不动；高于上沿减至基准（涨多兑现）；低于下沿补至基准，但**近 20 日涨幅 >20% 不追高**。
5. **退出/替换**：月末不再入选、PIT 不再 GQ 或流动性不达标 → 目标权重 0；资金进入新入选 GQ。
6. **执行/成本**：月末最后交易日收盘产生信号，**下一交易日收盘执行**；佣金 2.5bp + 滑点 5bp（买卖）+ 卖出印花税 5bp；现金收益 0；不做杠杆/做空、不自动下单。

### 参考策略回测：结果（2025-03-03 至 2026-12-21）

| 组合 | 总收益 | CAGR | 年化波动 | 最大回撤 | Sharpe | 年化换手 | Beta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **高增长高质量·参考调仓策略** | **+109.66%** | **52.81%** | 42.21% | **−46.22%** | **1.18** | 4.63x | 1.93 |
| 沪深300（000300） | +2.55% | 1.45% | 16.93% | −22.95% | 0.08 | — | — |
| 参考池 85 只等权（月度） | +44.28% | 23.36% | 26.58% | −29.02% | 0.87 | 1.85x | 1.37 |
| PIT-GQ 池等权（月度） | +52.58% | 27.38% | 36.40% | −43.75% | 0.81 | 3.34x | 1.77 |

策略 Alpha 约 **+47.15%**（相对沪深300，年化 Jensen 口径）、信息比率约 1.56。**必须一起读的限制**：参考池 85 只是事后赢家池，不是全市场；约 1.8 年短样本，覆盖 2025–2026 AI/科技强市与 2026 年大回撤；**最大回撤 −46.22%、年化波动 42.2%、Beta 1.93**，风险远高于沪深300；收益高度依赖少数股票（长鑫科技、艾力斯、源杰科技、长飞光纤、兆易创新、中际旭创等）；未模拟涨跌停/停牌成交、整手、最低佣金、冲击成本；行业分类用当前快照；规则是对公开调仓记录的抽象，非真实策略复刻。

### 当前研究信号（2026-12-21，下一交易日收盘才执行；非交易指令）

入选 **10 只**：长鑫科技、源杰科技、兆易创新、长飞光纤、德业股份、中际旭创、中远海能、艾力斯、方正科技、兴业银锡；目标现金 **0.98%**（当前现金 2.13%）。相对当前模型权重：**长鑫科技 11.13% → 10.00%**（高于持有带上沿，减至基准）；**兆易创新 8.79% → 10.00%**、**中远海能 8.93% → 10.00%**（低于下沿且近20日未过热，补至基准）；其余在带内不动；无退出、无新入选。策略模型组合是**研究模型，不是主理人真实组合**；下一交易日收盘才执行，平台不自动交易。

### 页面、入口与报告

- `reference.html` 新增 topbar“**策略回测**”入口 → `reference_strategy.html`；策略页 6 章节 **总览与对比 / 净值曲线与回撤 / 当前信号 / 调仓历史 / 最近信号 / 规则与局限**，顶部返回参考决策台，`file://` 可打开；`reference_strategy.json` 内嵌 4 条净值（441 日）、22 期调仓、最近 6 期信号与限制。
- 新增报告 10 个：调仓分析 4（`reference_adjustment_analysis.json`、`reference_adjustment_trades.csv`、`reference_weight_history.csv`、`reference_lifecycle.csv`）+ 参考策略 6（`reference_strategy.html`、`reference_strategy.json`、`reference_strategy_equity.csv`、`reference_strategy_holdings.csv`、`reference_strategy_trades.csv`、`reference_strategy_rebalances.csv`）。`reports/` 现共 **46 个正式文件**（核心 13 + 全市场 6 + 实时 2 + 参考相关 15 + 因子/策略库 10）。
- 新增数据/配置/代码：`data/reference/ref_fundamentals_history.csv`、`config/reference_strategy.json`、`quantlab/reference_adjustment.py`、`quantlab/reference_strategy.py`、`templates/reference_strategy.html.j2`、`tests/test_reference_strategy.py`。`reference build` 仍是不联网的一键命令，现在同时生成 15 个参考相关报告；`docs/历史调仓系统分析.md`、`docs/reference_strategy_overview.png` 为专题分析与预览图。
- **务必先读**：PIT 桶是事后定义（虽已尽量用时点财报）、样本小且重叠、策略研究池有选择偏差；历史调仓统计与前向收益不构成因果；参考组合是雪球模拟组合、非真实资金；策略回测不是实盘验证，不构成投资建议。

## 因子库与策略库（含 Alpha101 扩展）

本轮把因子库从“45 因子 / 7 族”扩展为 **219 因子 / 9 族 / 22 条文献 / 5 策略**（`quantlab/library.py`，新增 `quantlab/alpha158.py`、`quantlab/classic_factors.py`、`config/factor_literature.json`，CLI 仍为 `library build`，页面 `library.html`）。新增 **Qlib Alpha158 全 158 个**（`Q158-001`–`Q158-158`）、**文献经典 16 个**（`LIT-01`–`LIT-16`）和 **22 篇文献记录**；原有的 23 个内置因子（F101–F123）与 Alpha101 首批 22 个（WQ）保留。配套阅读：[docs/因子库文献笔记.md](docs/因子库文献笔记.md)（22 篇按主题的引用/链接/结论/映射/警告）。

**定位没有变：这仍是只读候选注册表，不是任意拖拽的因子工厂，也没有全自动因子挖掘。** **只有 23 个内置因子进入核心/全市场评分**（权重来自配置）；**Alpha158 158、文献经典 16、Alpha101 22 均未进入任何评分权重或实盘**。它们已统一编号、可按族筛选/搜索，并在 `literature_ids` 中关联到文献；但单个 |t|>2 不能宣传为有效因子（未做多重检验、样本外、中性化或成本后 IC）。**2027-01-01 因子库扩展：**Alpha158 158 项 + 公告时点 6 项已完成 fullA 月度面板审计（补 2020–2026-11 全 A 覆盖/IC/BH-FDR/相关性/增量；117 项 Alpha158 过候选规则、公告 0 项），Q158 与 6 条公告因子已写回注册证据（923 条，允许研究仍全 false、白名单为空）；这些仅用于研究对照，不进核心评分或生产。详见 [因子库增强](docs/因子库增强_Alpha158与公告时点.md)。

### 规模、编号与 9 个因子族

**219 = 23 内置（F101–F123）+ 158 Alpha158（Q158-001–Q158-158）+ 16 文献经典（LIT-01–LIT-16）+ 22 Alpha101（WQ001–WQ023、WQ101）**，共 9 族：

| 族 | 数量 | 因子 / 编号 |
|---|---:|---|
| 基本面质量 `quality` | 6 | F101 年化加权 ROE、F102 归母净利同比、F103 营收同比、F104 销售毛利率、F105 经营现金流/净利润 TTM、F106 经营现金流/净利润 YTD |
| 估值性价比 `valuation` | 3 | F107 PE_TTM、F108 PB_MRQ、F109 PS_TTM |
| 趋势动量 `trend` | 4 | F110 20日涨跌幅、F111 60日涨跌幅、F112 120日涨跌幅、F113 相对200日均线 |
| 资金情绪 `flow` | 6 | F114 20日日均成交额、F115 量比5/60、F116 成交额变化5/20、F117 量价能量20日、F118 ETF份额5日变化、F119 ETF份额20日变化 |
| 风险质量 `risk` | 3 | F120 60日年化波动、F121 60日下行波动、F122 120日最大回撤 |
| 宏观环境 `macro` | 1 | F123 市场环境评分 |
| Qlib Alpha158 `alpha158` | **158** | `Q158-001`–`Q158-158`：9 K线形态 + 4 价格结构 + 29 滚动算子 × 5 窗口（5/10/20/30/60）；方向中性；仅 IC、未入评分 |
| 文献经典 `classic` | **16** | `LIT-01`–`LIT-16`：MOM_12_1、REV_1M、MAX_RET_20、BETA_250、IVOL_60、AMIHUD_20、SIZE_LOGCAP、EP、BP、SP、ACCRUALS、NET_MARGIN、OCF_MARGIN、DEBT_RATIO、DIVIDEND_YIELD、TURNOVER_20；简化实现、仅 IC、未入评分 |
| 公式化 Alpha `formulaic` | 22 | `WQ001`–`WQ023`、`WQ101`：Alpha#1–#18、#20、#22、#23、#101；本地近似、仅 IC、未入评分 |

**权重口径**：`core_stock_pct` / `core_etf_pct` = 核心 56 池的**维度权重 × 因子权重**；`fullmarket_stock_pct` / `fullmarket_etf_pct` = 全市场扫描的权重（初筛质量/估值 45/55，或最终趋势/资金/风险/宏观权重）。两个池的样本、维度和配置不同，**不可相加或比较**；不适用时为空（如份额因子只用于核心 ETF、`ocf_to_profit_ttm` 只用于核心个股、`ocf_to_profit_ytd` 只用于全市场个股）。**新增的 Alpha158/经典/Alpha101 四套权重均为空/0 或不适用**——它们只是候选研究，不是隐藏权重。精确数值见 `factor_library.csv`（**219 行/26 列**，新增 `literature_ids`）。

**IC 口径**：核心 56 池（27 只 A 股 + 29 只 ETF）周频 **未来 5 日 Spearman Rank IC**，2021-01-04 ~ 2026-12-21，约 304 周；股票/ETF 分别计算；没有全市场 IC。`factor_library.csv` 有 `ic_stock_mean`/`ic_etf_mean`/`ic_*_ir`/`ic_*_t`、覆盖率与 `reference_role`；`dimension_ic` 为 10 个维度级 IC。**多数 |t|<2；未做多重检验/样本外/中性化/成本调整，只作诊断**。

### Qlib Alpha158：全 158 个量价特征

- **来源/结构**：Microsoft Qlib Alpha158 特征集（表达式表参考 finkit 对 Qlib `Alpha158DL.get_feature_config` 的逐条转写，本地 pandas/numpy 复现）；**158 = 9 K线形态（如 KMID、KLEN、KUP、KLOW、KSFT、KMID2、KUP2、KLOW2、KSFT2）+ 4 价格结构（OPEN0/HIGH0/LOW0/VWAP0）+ 29 滚动算子 × 5 窗口（5/10/20/30/60）**；`alpha158_library.json` 逐条给出 `Q158-001`–`Q158-158` 的 subfamily、公式、含义、字段、方向（**方向中性：特征集无先验方向，由 IC 判断**）、权重（均不适用）、IC。
- **近似实现**：总收益调整 OHLC；volume 由成交额/收盘价推断股/手；`VWAP = amount/volume`；滚动窗口最小样本=n；`STD` 用样本标准差（ddof=1）；OLS 斜率/R²/残差对时间序号回归；与 Qlib 原实现近似对齐，但数据频率/复权/停牌处理可能略有差异。
- **IC 结果（核心 56 池，股票 27 / ETF 29；周频 5 日）**：**股票 7/158 个 |t|≥2，ETF 24/158 个**。股票例：CORD60 **−0.0334**（t=−2.13）、MAX60 **+0.0293**（t=2.11）、MAX30 +0.0285（t=2.06）、MIN60 +0.0287（t=2.05）、RSV30 −0.0291（t=−2.01）；ETF 例：MAX10 **−0.0282**（t=−3.00）、MIN20 −0.0291（t=−2.90）、KMID +0.0271（t=2.88）、MAX20 −0.0268（t=−2.78）。`alpha158_ic.csv` 316 行 = 158 × 股/ETF。
- **局限**：Alpha158 是特征集、不是策略；方向中性、IC 正负混杂；仅核心种子池、周频 5 日、约 304 周；未行业/市值中性化、未做多重检验/样本外/成本后检验；与 Qlib 原版复权/窗口/预处理存在差异；**未入评分/回测，不能宣传为有效**。

### 文献经典 16（LIT-01–LIT-16）：可解释的简化复现

| 编号 | 因子 | 本地简化定义 | 覆盖 / PIT |
|---|---|---|---|
| LIT-01 | MOM_12_1 | Close[t−21]/Close[t−252]−1（跳过最近 1 月） | 价格类，核心 56 |
| LIT-02 | REV_1M | −(Close[t]/Close[t−20]−1) | 价格类，核心 56 |
| LIT-03 | MAX_RET_20 | 20 日最大单日收益（Bali MAX 的本地版） | 价格类，核心 56 |
| LIT-04 | BETA_250 | 250 日对沪深300的 Cov/Var | 价格类，核心 56 |
| LIT-05 | IVOL_60 | 对沪深300 60 日滚动回归残差的年化波动 | 价格类，核心 56 |
| LIT-06 | AMIHUD_20 | mean(\|日收益\|/成交额)×1e9（20 日） | 流动性，核心 56 |
| LIT-07 | SIZE_LOGCAP | ln(总市值) | 估值类，核心 56 |
| LIT-08 | EP | 1/PE_TTM（PE>0，否则缺失） | 估值类，27 只个股 |
| LIT-09 | BP | 1/PB_MRQ（PB>0） | 估值类，27 只个股 |
| LIT-10 | SP | 1/PS_TTM（PS>0） | 估值类，27 只个股 |
| LIT-11 | ACCRUALS | (归母净利−经营现金流)/营收（PIT，简化代理） | PIT 财务，27 只个股 |
| LIT-12 | NET_MARGIN | 归母净利/营收（PIT） | PIT 财务，27 只个股 |
| LIT-13 | OCF_MARGIN | 经营现金流/营收（PIT） | PIT 财务，27 只个股 |
| LIT-14 | DEBT_RATIO | 总负债/总资产（PIT） | PIT 财务，27 只个股 |
| LIT-15 | DIVIDEND_YIELD | 最近公告期股息率（%，缺失不补零；覆盖有限） | PIT 财务，27 只个股 |
| LIT-16 | TURNOVER_20 | 20 日均成交额/当日总市值 | 换手类，27 只个股 |

- **PIT 口径**：财务/估值类用**公告日严格早于信号日的最近一期**（`notice_date < signal_date`，实际 `notice_date+1` 生效）；估值用当日快照历史；价格/风险/流动性类覆盖核心 56。**ACCRUALS 是 (归母净利−OCF)/营收 的简化代理，不是 Sloan 原版总资产应计；DIVIDEND_YIELD 覆盖有限；BETA/IVOL 相对沪深300；仅 part factors 有 ETF IC（stock-only 的 ETF 为 null）**。
- **关键 IC（股票，周频 5 日）**：AMIHUD_20 **+0.0400**（t=3.12）、EP **+0.0542**（t=2.95）、BP **+0.0517**（t=2.88）、SP +0.0316（t=2.19）、ACCRUALS **−0.0379**（t=−3.05）、BETA_250 −0.0331（t=−1.52）、DIVIDEND_YIELD +0.0328（t=1.69）、OCF_MARGIN +0.0223（t=1.90）、TURNOVER_20 −0.0206（t=−1.14）。`classic_factors_ic.csv` 22 行（16 股票 + 6 ETF 价格/风险类组合）。
- **注意**：个别 |t|>2 不代表有效（多重检验、核心 27 只股票截面很小、未样本外/中性化/成本）；Datar 换手“高流动性→低收益”与内置 `flow` 对成交额正向打分的方向不一致，需单独研究；Bali MAX 是最大**日收益**，Alpha158 的 MAX 是区间最高价/收盘，**不能混同**。**未入评分/回测**。

### Alpha101 首批 22 个（WQ，原有）

- WorldQuant 101 Formulaic Alphas 公开公式（Kakushadze, 2016）的本地近似子集：Alpha#1–#18、#20、#22、#23、#101；`vwap≈成交额/成交量`、`adv20`=20日均量；未行业/市值中性化、未用 `decay_linear`、未含 cap 依赖；股票/ETF 分域 IC 44 行。
- 关键读数（非“有效”）：WQ018 股票 +0.0412（t=2.76）/ETF −0.0286（t=−2.76，方向相反）；WQ005 股票 +0.0336（t=2.27）；WQ101 股票 −0.0237（t=−1.70）/ETF +0.0231（t=2.32）。多数 |t|<2；未入评分/回测；详见 `alpha101_library.json`。

### 22 篇文献总览（详见 [docs/因子库文献笔记.md](docs/因子库文献笔记.md)）

`config/factor_literature.json` 与 `library.json.literature[]` 有 22 条：`id`、`authors`、`year`、`title`、`venue`、`url`、`priority`、`category`、`key_finding`、`takeaway`、`factor_families`、`our_use`、`caveat`；因子有 `literature_ids`，可跳转。按主题的完整引用/DOI 链接/结论/映射/警告见新文档；下表仅速览：

| 文献 id | 作者（年） | 主题 | 核心结论（一句） | 映射族 |
|---|---|---|---|---|
| `ff1993` | Fama et al.（1993） | 资产定价/多因子模型 | 市场(Rm-Rf)、规模(SMB)、价值(HML)三因子能解释股票横截面收益的主要差异。 | valuation, risk, macro |
| `ff2015` | Fama et al.（2015） | 资产定价/多因子模型 | 在三因子基础上加入盈利能力(RMW)与投资(CMA)；盈利能力强、投资保守的公司组合表现更好。 | quality, valuation |
| `ff1992` | Fama et al.（1992） | 资产定价/价值与规模 | 规模与账面市值比(B/M)对横截面收益的解释力强于单变量Beta；价值/规模溢价成为经典异象。 | valuation |
| `jt1993` | Jegadeesh et al.（1993） | 动量/反转 | 过去3–12个月的赢家组合未来数月跑赢输家（动量）；长期（约2–3年）出现反转。 | trend |
| `carhart1997` | Carhart（1997） | 动量/归因 | 在Fama-French三因子上加入一年期动量(UMD)，能解释共同基金业绩持续性的大部分差异。 | trend |
| `novymarx2013` | Novy-Marx（2013） | 质量/盈利能力 | 毛利润/总资产（毛利率）与未来收益正相关；高毛利公司即便估值不低也有超额，毛利率是“便宜的好公司”的重要维度。 | quality |
| `sloan1996` | Sloan（1996） | 质量/盈余质量 | 应计利润占比高的公司未来收益较低；现金流与应计分离，投资者常高估应计部分持续性。 | quality |
| `asness2013` | Asness et al.（2013） | 价值/动量组合 | 价值与动量在多个资产类别/市场普遍存在，二者负相关；组合后风险调整收益更好。 | valuation, trend |
| `amihud2002` | Amihud（2002） | 流动性 | 用 \|收益\|/成交额 衡量非流动性；非流动性越高，预期收益越高（流动性溢价）。 | flow, risk |
| `ang2006` | Ang et al.（2006） | 波动/特质性风险 | 特质性波动率高的股票未来收益反而更低（低波动异象）；高Beta不一定高收益。 | risk |
| `bali2011` | Bali et al.（2011） | 偏度/彩票效应 | 过去一个月最大日收益(MAX)越高的股票，未来收益越低；投资者偏好彩票型股票。 | risk, range |
| `harvey2016` | Harvey et al.（2016） | 因子研究/多重检验 | 已发表因子数量暴增（“因子动物园”）；考虑多重检验后，传统t>2门槛过低，应要求更高t值/经济显著性。 | 方法论/归因 |
| `mclean2016` | McLean et al.（2016） | 因子研究/样本外衰减 | 异象发表后收益显著下降：样本外约低26%、发表后约低58%；套利与公开拥挤会侵蚀超额。 | 方法论/归因 |
| `hou2020` | Hou et al.（2020） | 因子研究/可复现性 | 系统复制数百个异象；若用市值加权、排除微盘股并按严格显著标准，很多异象不显著。 | 方法论/归因 |
| `kakushadze2016` | Kakushadze（2016） | 开源公式化因子 | 公开101个基于价量的公式化Alpha（含ts_rank、correlation、rank、delta等算子），覆盖短期反转/动量/量价；不是完整投资策略。 | formulaic |
| `qlib2020` | Yang et al.（2020） | 开源项目/因子与特征工程 | Qlib提供端到端量化研究平台；Alpha158为158个手工量价特征（K线、趋势、区间、价量、成交量），Alpha360为60日原始量价窗口特征。 | alpha158 |
| `gu2020` | Gu et al.（2020） | 机器学习/特征重要性 | 大量公司特征与机器学习模型显著提升收益预测；非线性/交互作用重要，但模型过拟合与可解释性需谨慎。 | alpha158, quality, trend |
| `datar1998` | Datar et al.（1998） | 流动性/换手 | 用换手率作为流动性代理，发现流动性越高的股票未来收益反而越低；与Amihud的流动性溢价叙事形成对照。 | flow, volume |
| `jegadeesh1990` | Jegadeesh（1990） | 短期反转 | 过去1个月（乃至1周）的高收益在接下来短期倾向反转；与3–12月动量方向相反。 | trend |
| `frazzini2014` | Frazzini et al.（2014） | Beta/杠杆约束 | 低Beta资产经杠杆调整后跑赢高Beta；杠杆约束使高Beta资产被高估。 | risk |
| `novymarx2016` | Novy-Marx et al.（2016） | 交易成本/换手 | 很多异象的毛收益在扣除真实交易成本后大幅缩水；换手越高的异象净收益越差。 | 方法论/归因 |
| `gtja191` | 国泰君安证券金融工程团队（2017） | 开源/公开公式化因子 | 公开191个短周期价量Alpha公式，覆盖反转、波动、量价与形态；是国内量化社区广泛引用的公开因子池。 | 方法论/归因 |

> **读文献的边界**：文献给的是“为什么可能有这个因子”，不是“本库因子现在有效”。22 篇来自不同市场/年代；本库的 IC 只有核心 56 池、周频 5 日、约 304 周，未做多重检验、样本外、中性化、成本后 IC；文献经典 16 是简化代理，Alpha158/Alpha101 是近似子集，**均未入评分/未回测**。不要用文献结论或单个 |t|>2 直接选股。

### 策略库（5 个条目）

`strategy_library.csv` / `library.json.strategies` 同前（字段：id、name、type、status、asset_type、universe、frequency、selection、weighting、risk_control、backtest、current_holdings、files、notes；CSV 19 列）。**5 条不是同质可交易策略**：

| id | 条目 | 类型 | 状态 / 关键读数 |
|---|---|---|---|
| `etf_rotation` | ETF 多维轮动 | 核心回测策略（29 只 ETF） | 2021-01-04~2026-12-21 全样本 **−33.29%**、最大回撤 −36.55%、Sharpe −0.3509；OOS −15.71% |
| `stock_multifactor` | 个股多因子精选 | 核心回测策略（27 只个股） | 全样本 **+23.55%**、最大回撤 −22.38%、Sharpe 0.2192；OOS +29.44% |
| `fullmarket_scan` | 全市场扫描（分层漏斗） | **筛选器（非回测策略）** | 快照扫描；无全市场历史回测/IC；全量 5583+1755、深度候选 144+82 |
| `reference_strategy` | 高增长高质量·参考调仓策略 | 研究回测策略（85 只参考池） | 2025-03-03~2026-12-21：**+109.66%**、最大回撤 **−46.22%**、Sharpe 1.18、Beta 1.93；选择偏差，非全市场 |
| `reference_pit_adjustment` | 参考组合 PIT 调仓复盘 | 研究方法 / 规则来源 | 描述性；非独立策略；结论已系统化为 `reference_strategy` |

### 页面、10 个报告、复现与扩展

- **页面**：`reports/library.html`（`templates/library.html.j2` 渲染，560,228 B；`docs/library_overview.png` 为预览图）——因子族筛选/搜索（9 族、219 因子）、权重与 IC、方向/公式/覆盖率、Alpha158 专区、文献经典/Alpha101 专区、22 篇文献卡片与因子/文献互跳、5 策略卡、research_gaps/方法与限制；主仪表盘 topbar 有“**因子库**”入口。
- **报告 10 个**：原 6 个（`library.html`、`library.json` 441,936 B、`factor_library.csv` **219 行/26 列**、`strategy_library.csv` 5 行/19 列、`alpha101_library.json`、`alpha101_ic.csv` 44 行）+ 新增 4 个：`alpha158_library.json`（364,540 B；158 因子 + 316 IC 行 + 公式）、`alpha158_ic.csv`（316 行/9 列）、`classic_factors_library.json`（33,255 B；16 因子 + 22 IC 行）、`classic_factors_ic.csv`（22 行/9 列）。`reports/` 现共 **46 个正式文件** = 核心 13 + 全市场 6 + 实时 2 + 参考相关 15 + 因子/策略库 **10**；`docs/` **15**（新增 `docs/因子库文献笔记.md`）；`tests/` **50 项**（新增 `tests/test_alpha158.py`，更新 `tests/test_library.py`；另新增 `tests/test_cnn_stock.py` 3 项）。
- **复现**：`python -X utf8 -m quantlab library build --as-of 2026-12-21`（**离线**；不重算评分/回测，读取现有报告/配置/本地行情与文献配置，写出 10 个库报告）。当前 `library.json.generated_at=2026-12-21T23:11:56+08:00`、`alpha158_library.json=2026-12-21T23:02:33+08:00`、`classic_factors_library.json=2026-12-21T23:04:29+08:00`（以文件为准）。`library build` 不在 `pipeline` / `run_daily.ps1` 中。
- **新增因子/文献**：① 在 `quantlab/scoring.py`（进入评分）或 `quantlab/alpha101.py` / `alpha158.py` / `classic_factors.py`（研究因子）实现并定义方向/标准化；② 补编号（F/Q158/LIT/WQ）、族、公式、含义、字段、`literature_ids`；③ 进入评分须在 `config/strategy.json` / `config/fullmarket.json` 显式加权重并重建，评估覆盖率/相关性/PIT；④ 加测试并重跑对应 build 与 `library build`；⑤ 文献写 `config/factor_literature.json` 并同步 `docs/因子库文献笔记.md`。**只写进库不会自动改变评分**；当前不是任意拖拽/全自动因子挖掘平台。
- **research_gaps（来自 `library.json`）**：① 尚未接入分析师一致预期/业绩预告、北向、龙虎榜、融资融券、股东户数、质押、ESG 等数据；② 尚未复现 Alpha191（GTJA）、Alpha360（Qlib 原始窗口特征）、SMB/HML/RMW/CMA 组合、BAB、Sloan 原版应计、Bali MAX 日收益、Amihud 多空组合等独立回测；③ 仅单因子 IC（核心 56 池、周频 5 日、约 304 周），未做行业/市值中性化、多重检验校正、IC 衰减/换手/成本后检验、样本外与滚动验证。
- **下一步（建议）**：先做多重检验/样本外/中性化/成本后 IC 与更严格 IC 报告 → 再接 Alpha191 / Alpha360、文献经典多空回测或因子合成（等权/ICIR/正交化） → 再做行业/市值中性化与组合优化；每一项都需独立实现、测试、验证与文档，不应直接进评分权重。当前“全面”指因子覆盖与文献可追溯，不代表全部验证完成或有效。

### 因子库的局限（更新）

1. **只读候选注册表**：219 因子中只有 23 个内置进入评分；Alpha158/经典 16/Alpha101 未入评分、未回测、未组合；不能拖拽/自动挖掘/自动合成；5 策略非同质（回测/筛选器/研究方法）。
2. **IC 证据有限且多重检验**：仅核心 56 池（27 股/29 ETF）、周频 5 日、约 304 周、窗口重叠；无全市场 IC、无行业/市值中性化、无多重检验校正、无样本外/滚动、无成本后 IC；Alpha158 股票 7/158、ETF 24/158 个 |t|≥2，经典 16 少数 |t|>2，但都可能是多重比较/小样本/样本内；不能宣传有效。
3. **Alpha158 近似**：158 是特征集，方向中性；本地复现与 Qlib 原版存在复权、频率、停牌、预处理差异；只能作候选地图。
4. **经典 16 简化**：PIT 财务/估值多数仅 27 只个股、股息率覆盖有限；ACCRUALS 为简化代理、毛利率不是 GP/A、BETA/IVOL 相对沪深300；个别方向与内置因子相反（Datar 换手 vs 内置 flow 正向、Bali MAX 日收益 vs Alpha158 区间 MAX），不能混同。
5. **Alpha101 近似子集**：22 个，未含 cap/decay/中性化；股票/ETF 方向可能相反；未做成本/样本外；同样仅 IC。
6. **文献不是收益保证**：22 篇跨市场/年代/样本，存在发表偏倚与样本外衰减；映射只表示设计来源，不代表等价复现；IC 与可交易收益不同。参考策略与核心回测各自有选择偏差、短样本、回撤大等限制（见第 6/10/16 节），均不构成投资建议。

## 单股 CNN 实验：002130 沃尔核材

用户问“可以针对某个股做 CNN 吗，比如沃尔核材”，并要求“单独内建一个 002130 的文件夹”。本轮新增 `quantlab/cnn_stock.py` 与 CLI `cnn --symbol 002130`：**全部产物写入独立目录 `002130/`**（`README.md`、`config.json`、`requirements-cnn.txt`、`data/`、`models/`、`reports/`、`figures/`，日线共 21 个文件；`intraday/` 38 文件 = 60min 18 + `5min/` 14 + 6 数据文件，共 **59 个文件**），**不计入 `reports/`（仍 46）或 `docs/`（仍 15）**；新增 `tests/test_cnn_stock.py` 3 项 → 总测试 **50 项**。详细说明、完整结果与全部文件索引见 **[002130/README.md](002130/README.md)**，本节只给摘要；方法学见[方法论第 18 节](docs/方法论.md)。

**一句话结论**：**可以做，技术上已跑通并做严格时序验证，但当前信号很弱，不能当作可靠预测模型或交易策略，更不构成投资建议。** 单股、单一路径、样本短；沃尔核材当前处于 PIT“双项待验证”的仓位/风险问题，**不因本实验改变**。

### 数据、特征与无前视切分

- **标的**：沃尔核材 002130（核心 27 只股票池之一，电子）。数据来自本地 `data/quant.db` 的 `prices_daily`、`valuations`、`fundamentals` 与 `index_daily`（000300）；不联网同步。
- **特征（38 个，60 日窗口 → 38×60）**：价量/技术 22 个（1/5/20/60 日收益、20/60 日相对沪深300超额、20/60 日波动、60 日下行波动、RSI14、MACD柱、ATR14、布林%B、MA20/MA60偏离、20日RSV、日内收益、振幅、收盘位置、5/60日量比、5/20日成交额比、60日最大回撤）；市场 4 个（沪深300 1/5/20日收益、20日波动）；流动性/估值 6 个（20日换手、对数总市值、EP、BP、SP、股息率）；**PIT 财务 6 个**（营收同比、净利同比、毛利率、加权ROE(YTD)、OCF/净利、资产负债率）。PIT：只用**公告日严格早于信号日**的最近一期（公告日+1 天生效）。
- **标签**：`close_adj[t+6] / close_adj[t+1] − 1`——**t 日收盘出信号，t+1 收盘执行，持有 5 个交易日至 t+6 收盘**；实现滞后 1 日，避免“当日收盘信号按当日收盘成交”的轻微前视。
- **时序切分**：训练 **2019-04-02 ~ 2023-12-29（1,155）**；验证 **2024-01-02 ~ 2024-12-31（242）**；测试 **2025-01-02 ~ 2026-12-11（471）**。标准化统计、缺失中位数填充、目标缩尾（1%/99%）**全部只来自训练集**；测试集未参与调参/早停；特征裁剪 ±5σ。

### 模型与训练

- **结构**：`Conv1d(38→32,k=3) → BatchNorm → ReLU → Conv1d(32→32,k=3) → ReLU → MaxPool(2) → Dropout(0.2) → Conv1d(32→64,k=3) → BatchNorm → ReLU → AdaptiveAvgPool(1) → Dropout → Linear(64→32) → GELU → Linear(32→1)`；**参数量 15,297**。
- **3 seed 集成**：42 / 202 / 777，预测在收益空间取平均；AdamW（lr=1e-3, weight_decay=2e-4）、batch=64、最多 80 epoch、**验证 MSE 早停（patience=14）**、ReduceLROnPlateau、梯度裁剪 1.0；早停后恢复最佳权重；CUDA 训练约 14.9 秒。最佳 epoch：42→9、202→33、777→10（验证 IC 0.156 / 0.296 / 0.186）。

### 测试结果（2025-01-02 ~ 2026-12-11，n=471）

| 指标 | CNN 3seed 集成 | 20日动量基线 | Ridge 基线 | 训练均值常数 |
|---|---:|---:|---:|---:|
| Spearman 时序 IC | **0.110** | −0.079 | −0.087 | — |
| Pearson | 0.061 | −0.079 | −0.056 | 0 |
| 方向准确率 | **52.4%** | 49.9% | 48.4% | 46.5% |
| RMSE | 0.0687 | 0.1426 | 0.0985 | 0.0682 |
| R² | **−0.023** | −3.415 | −1.106 | −0.008 |

- **块IC**：每 5 日取一个不重叠信号（n=95 块），Spearman **0.117**、t=**1.14**（不显著，仅参考）。
- **三 seed 测试 IC**：0.009 / 0.058 / 0.025，集成才到 **0.110**——**seed 间波动大**，集成提高主要来自降噪，不等于稳健 Alpha。
- **验证→测试衰减**：CNN 验证 Spearman 0.223（方向 56.2%、R² 0.019）；Ridge（114 维）验证 IC **0.436** → 测试 **−0.087**；典型风格切换/过拟合。20 日动量测试 IC −0.079。CNN 是三者中唯一测试 IC 为正的，但幅度小、不显著，接近噪音。
- **结论**：**统计上只能算微弱正向信号，不能作为可靠预测或交易依据**；R² 为负、RMSE 略差于训练均值（0.0687 vs 0.0682）。

### 简单策略回测（测试期）与特征重要性

规则：每 5 个交易日取一个信号（95 个信号日）；预测 5 日收益 >0 → 做多，否则现金；t 信号 → t+1 收盘执行，持有到下一执行日；买入成本 7.5bp、卖出 12.5bp；不做空、不加杠杆；**阈值 0 未在测试集调参**。测试期 2025-01-03 ~ 2026-12-21：

| 组合 | 总收益 | CAGR | 最大回撤 | 年化波动 | Sharpe |
|---|---:|---:|---:|---:|---:|
| CNN 多/现金 | **−19.82%** | −11.06% | −43.03% | 26.27% | −0.31 |
| 买入持有 002130 | −41.50% | −24.76% | −63.15% | 50.33% | −0.31 |
| 沪深300 | **+5.62%** | +2.95% | −22.95% | 16.71% | 0.26 |

**仓位暴露仅 17.9%、仅切换 4 次**：相对买入持有少亏主要因为大部分时间空仓躲过回撤，**不是选时能力强**；绝对收益仍为负，也跑输现金与沪深300。

**特征重要性 Top 12（验证集置换，MSE 增量）**：SP 0.164、20日换手 0.159、MACD柱 0.138、20日超额 0.117、60日收益 0.114、ATR14 0.114、MA60偏离 0.102、MA20偏离 0.094、5日收益 0.078、对数市值 0.067、股息率 0.059、布林%B 0.056。相关特征会互相替代（MACD/均线/动量），验证集与测试集分布差异大，**不能作因果解释**；完整 38 项见 `002130/reports/feature_importance.csv`。

### 必须一起读的限制

1. **单只股票、单一路径、样本短**：测试约 2 年（2025 上涨 + 2026 大幅回撤），471 个测试日/95 个块；不能外推到其他股票或未来；不同 seed IC 0.009–0.058，集成才 0.110；块IC t=1.14 不显著。
2. **小样本、重叠窗口**：约 1,155 个训练窗口来自约 5 年日线，60 日窗口高度重叠，CNN 可能记住样本；已做固定时序切分、验证早停、dropout、weight decay、3seed 平均，仍可能过拟合；验证→测试（Ridge 0.436→−0.087）显示风格极不稳定。
3. **标签 ≠ 价格**：只预测未来 5 日收益，不预测价格路径/点位；次日收盘执行；未模拟涨跌停/停牌/整手/最低佣金/冲击成本，不考虑融券做空；成本仅 7.5bp 买/12.5bp 卖。
4. **信息有限**：无新闻/分析师/资金流/龙虎榜；财务仅六个 PIT 字段、季度低频；估值/换手为历史快照；单一绝对收益标签受市场 beta 主导。
5. **不是交易建议**：本实验只做多/现金、无仓位管理；不是新评分维度、不进核心 56/全市场/参考策略、不进 `reports/`；**不改变沃尔核材当前 PIT 双项待验证的持仓调整/风险规则**。任何信号都不应直接用于买卖。

### 复现、目录索引与后续

- **复现**（项目根目录）：`python -X utf8 -m quantlab cnn --symbol 002130 --as-of 2026-12-21 --window 60 --horizon 5 --epochs 80 --seeds 42,202,777`；首次需 `torch`、`scikit-learn`、`matplotlib`（`002130/requirements-cnn.txt`）。命令**覆盖 `002130/` 的 data/reports/models/config**；结果随 seed/设备/库版本略有差异；其它核心池个股会写到各自 `<symbol>/`，当前仅完整验证 002130。**不写 `quant.db`、不写/覆盖 `reports/`**；不进入 `pipeline`/`run_daily.ps1`。
- **`002130/` 索引**（59 文件 = 日线 21 + `intraday/` 38，含 `5min/` 14）：`README.md`（详细说明，含完整表/限制/复现）、`config.json`（股票/38特征/切分/模型/文件索引）、`requirements-cnn.txt`；`data/` 5 个（`prices_daily.csv` 原始日线 2019-01-02~2026-12-21、`features_daily.csv` 38 特征×1933 交易日、`fundamentals_all_reports.csv` 含公告日、`valuations_daily.csv`、`benchmark_csi300.csv`）；`models/` 3 个（`seed42.pt`/`seed202.pt`/`seed777.pt`，各 15,297 参数）；`reports/` 6 个（`cnn_report.json`、`predictions_test.csv` 471 行、`equity_test.csv`、`feature_importance.csv`、`training_history.csv`、`test_dates.csv`）；`figures/` 4 张（`equity_test.png`、`pred_vs_actual.png`、`feature_importance_top.png`、`training_curve.png`）。所有文件**不计入 `reports/`（46）与 `docs/`（15）**。
- **后续**：多股票池化 CNN（横截面标准化、行业/规模中性，统计功效更高）→ rolling/walk-forward 与嵌套验证/多重检验/Deflated Sharpe → 引入 Alpha158/Alpha101/文献经典作通道或先验 → 预测相对行业/沪深300超额或方向/分位数 → 成本后/换手后/容量验证；当前只完成单股可行性实验，**不能外推为可复制 Alpha**。

### 分钟级修订（2026-12-21 晚）：60分钟 CNN

用户纠偏“怎么可能是日线”后：**日线版（上面）保留为频率对照，不能称为日内模型**；本轮新增 `quantlab/cnn_intraday.py` 与 CLI `cnn-intraday --symbol 002130 --scale 60 --refresh`，60分钟修订放在独立子目录 **`002130/intraday/`**（当时 18 文件：`README.md`、`config.json`、`data/` 6、`models/` 3、`reports/` 5、`figures/` 2；后新增 `5min/` 14 + 6 数据文件，intraday 现 38 文件，见下节 5min 最终版）。父目录 `002130/README.md` 顶部已注明日线版仅作频率对照；全部 `002130/` 现共 **59 文件**（日线21 + intraday38）。详细说明与文件索引见 **[002130/intraday/README.md](002130/intraday/README.md)**。

**先说数据限制（关键）**：**这不是“多年5分钟/1分钟/tick CNN”**，而是用 Sina 免费分钟K线的 **60分钟周期**跑了修订版。新浪公开接口每周期最多约 **1,023 根**：

| 周期 | 新浪最近 1,023 根覆盖 | 约合 | 是否够 CNN |
|---|---:|---:|---|
| 5分钟 | 2026-11-20 ~ 2026-12-21 | 约21交易日 | 不够（仅约1个月） |
| 15分钟 | 2026-09-15 ~ 2026-12-21 | 约3个月 | 不够 |
| 30分钟 | 2026-06-16 ~ 2026-12-21 | 约6个月 | 很勉强（本次未建模，数据已存） |
| **60分钟** | **2025-12-02 ~ 2026-12-21** | **约1年（≈256交易日×4根/日）** | 本次使用；仍偏短 |

- 东财 push2his / Baostock 本机网络不可达，未使用；更长 5m/1m/tick 历史需另行提供数据源或本地文件（可替换 `002130/intraday/data/002130_5min.csv` 并用 `--scale 5`，当前流程可直接复用/扩展读取）。**60分钟仍只有 4 根/日**（10:30、11:30、14:00、15:00），不是 tick/盘口，看不到逐笔、集合竞价、买卖盘不平衡。
- 本次 60分钟实验：**28 特征×24 根窗口 → 未来 4 根收益**（t 根收盘信号、**t+1 根收盘执行**、持有 4 根≈1 个交易日）；28 特征包括 1/2/4/8 根收益、跳空、K线内收益、振幅、收盘位置、上下影、量比/额比、20根波动、RSI14、MACD柱、ATR14、布林%B、MA20/60偏离、RSV、20根最大回撤、沪深300同频收益/波动/相对收益、日内时间位置、开/收盘bar标记；分钟级不含财务/估值（先做纯量价+市场）。
- **切分**：训练 2025-12-10 10:30~2026-06-30 15:00（**528**）；验证 2026-07-01~2026-09-30（**260**）；测试 2026-10-08~2026-12-18（**207**）；标准化/缩尾只用训练集；测试集不参与调参/早停。模型：同族 1D-CNN（channels=24、dropout=0.2、**9,041 参数**、3 seed 42/202/777、AdamW lr=1e-3/wd=3e-4、早停 patience=14）；最优 epoch 仅 2–3，验证 IC 0.063/0.025/0.033（几乎学不动）。

**60分钟测试结果**

| 指标 | 数值 |
|---|---:|
| 测试集 Spearman | **0.0072** |
| 方向准确率 | **47.83%** |
| R² | **−0.0104** |
| 块IC（每4根一块，n=52） | **−0.0196（t=−0.14，不显著）** |
| 三 seed 测试 IC | 0.0024 / −0.0128 / 0.0453 |
| Ridge 验证→测试 | 0.1401 → 0.0405 |
| 4根动量测试 IC | −0.1522 |

**简单策略**（每 4 根取信号、预测>0 做多否则现金、t+1 根收盘执行、7.5bp 买/12.5bp 卖；阈值 0 未在测试集调参；只多/现金、无杠杆；测试期 2026-10-08~2026-12-21）：

| 组合 | 总收益 | 最大回撤 | 年化波动 | Sharpe |
|---|---:|---:|---:|---:|
| 60分钟 CNN 多/现金 | **−4.81%** | −14.08% | 13.62% | −0.37 |
| 买入持有 002130 | −11.88% | −20.33% | 18.64% | −0.72 |
| 沪深300 | **−8.09%** | −10.39% | 9.70% | −1.00 |

**仓位暴露 43.6%、切换 4 次**；比买入持有少亏，但**绝对收益为负，且测试 IC≈0、方向准确率<50%、块IC为负**——不能归功于预测能力，**不能当可靠模型/交易依据**。特征重要性相对靠前的是 `hl_range`、`vol_20`、`mkt_vol_20`、`mkt_ret_1`、`mkt_ret_4`、`ret_2`、`vol_ratio_20`，多为波动/市场状态、重要性绝对值很小（验证 MSE 增量约 0.002），不是可交易的方向 Alpha。

**限制与下一步**：① 仅 1 年 60分钟（1,023 根；训练 528/验证 260/测试 207），样本太短；5分钟仅约21交易日、15分钟约3个月、30分钟约6个月，本次未建模；② 仍是 4 根/日，**不是 tick/1分钟/5分钟**，无盘口/逐笔/集合竞价；③ 未显式处理 A 股 T+1 跨日卖出限制（持有4根约跨1日）、涨跌停/停牌/整手/最低佣金/冲击成本；④ 仅多/现金，成本7.5bp/12.5bp，阈值未调；⑤ **保留日线版作频率对照，不删除**；两者都不能当可靠预测。**真正日内 5m/1m CNN 需要至少 2–3 年分钟数据（约 5–10 万根/股）或 tick/盘口数据**，并做 walk-forward、成本后/组合层验证；本文件夹已有可复用模型/评估框架，需替换数据源/数据文件。

**复现**（在项目根）：
`python -X utf8 -m quantlab cnn-intraday --symbol 002130 --scale 60 --refresh`
（`--refresh` 重新抓取 Sina 分钟K线；去掉则用 `002130/intraday/data/` 已有文件；可选 `--window 24 --horizon 4 --epochs 80 --seeds 42,202,777 --device auto|cpu|cuda`；`--scale` 支持 5/15/30/60，当前仅验证 60min）。**只写 `002130/intraday/`**，不写 `quant.db`、不写/覆盖 `reports/`；`reports` 46、`docs` 15、`tests` 50 均不变。60分钟版占 `002130/intraday/` 18 文件：`README.md`、`config.json`；`data/` 6（`002130_5min.csv`、`_15min.csv`、`_30min.csv`、`_60min.csv`、`benchmark_000300_60min.csv`、`features_60min.csv`）；`models/` 3（`seed42.pt`/`seed202.pt`/`seed777.pt`，各 9,041 参数）；`reports/` 5（`cnn_60min_report.json`、`predictions_test.csv`、`equity_test.csv`、`feature_importance.csv`、`training_history.csv`）；`figures/` 2（`equity_test.png`、`pred_vs_actual.png`）。

### 5分钟长历史最终版（2026-12-22，延伸到 2026-12-21）：Baostock 2020 最早可得 → 现在

**这是当前最终修订版；日线版（2026-12-21）与 60分钟 Sina 短样本版（2026-12-21 晚）保留为过程对照。** 用户要求“延伸到现在”“从可以获得的最早的开始”后：用 **Baostock（adjustflag=2 前复权）** 探测 2017–2019 及更早均 **0 行**，**2020-01-02 是可获得的最早日期**；重抓 **2020-01-02 09:35 ~ 2026-12-21 15:00 全量 81,072 根 5分钟K线、1,689 个交易日（约48根/日）**，统一为**当前前复权**。用户原文件截至2026-05-22 为旧前复权；Baostock 重抓后历史价格相对旧文件约低 0.9%，因此**统一用 Baostock 全量，不拼接新旧复权数据、不保留会造成假跳空的旧 K 线**（“可以有不用的 K 线”）。用户原始文件另存为 `002130/intraday/data/002130_5min_user_20200102_20260522.csv`；Baostock 全量原文 `002130_5min_baostock_20200102_20261221.csv`；补抓段 `baostock_002130_5min_20260525_20261221.csv`；模型用紧凑全量 `002130_5min_long_2020_2026.csv` 与 `features_5min_long.csv`。`002130_1min_20260522.csv` 仅单日 240 根 1分钟，不足以训练，仍仅留参考。详细说明见 **[002130/intraday/5min/README.md](002130/intraday/5min/README.md)**。

**从用户 TCN 实验学到的经验**：原 TCN 主要做**价格水平回归**，`tcn_ohlcv_seq56` R²=0.996 但 RMSE 0.159 > “昨日收盘价” baseline 0.117、方向准确率仅 51.8%——**高 R² 是价格水平自相关造成的假象**。本实验预测**未来 6 根（30分钟）收益**，并与常数均值、4根动量、Ridge、买入持有/沪深300对照；未直接重训用户 TCN，未采用其 BTC/orderbook 部分（与 A 股无关），不做“谁更强”结论。PV 因子复用其 `factor_diagnostics_outputs/.../selected_factors.txt` 的 6 个：`pv_high_close_pressure_6`、`pv_ma_ratio_6`、`pv_intraday_strength_6`、`pv_close_momentum_5`、`pv_ma_bias_24`、`pv_return_volume_12`。

**方法与切分**

- 窗口 **36 根（3小时）**；标签 `close[t+7]/close[t+1]−1`（t根出信号，**t+1根收盘执行**，持有 **6 根=30分钟**）；实现滞后 1 根。5分钟年化按 `48×252` 根/年。
- **36 特征**：收益 1/2/4/8/12/16 根、跳空、K线内收益、振幅、收盘位置、上下影、量比/额比、20根波动、RSI14、MACD柱、ATR14、布林%B、MA20/60/**120**偏离、RSV20、20根最大回撤、**6 个 PV 因子**、3 个日频沪深300环境特征（严格滞后1日）、日内时间位置/开收盘bar标记；分钟级不含财务/估值。
- **严格时序切分**：训练 **46,525**（2020-01-02~2023-12-29）；验证 **11,616**（2024全年）；测试 **22,889**（2025-01-02~2026-12-21）；标准化/缺失填充/目标缩尾只用训练集；验证集早停；测试集未调参。
- **模型**：同 1D-CNN 家族，**15,105 参数**；AdamW（lr=1e-3、weight_decay=1e-4）、batch=256、最多30 epoch、验证 MSE 早停 patience=6；**5 seed：42/202/777/1234/2026**，预测取平均；**开启 cuDNN 确定性**，重复运行结果一致；最佳 epoch 都在 **1–3**（训练约54.7秒），说明只学到很弱的局部模式。

**测试结果（n=22,889，2025-01-02~2026-12-21）**

| 指标 | CNN 5seed 集成 | Ridge | 4根动量 | 训练均值常数 |
|---|---:|---:|---:|---:|
| Spearman Rank IC | **0.0572** | 0.0456 | 0.0125 | — |
| Pearson | 0.0919 | — | — | 0 |
| 方向准确率 | **49.73%** | 51.02% | 47.09% | 43.56% |
| RMSE | 0.01062 | — | — | — |
| R² | **0.0072** | — | — | — |

- **块IC**（每6根一块，n=3,815）：**0.0571、t=3.53**（名义显著，未多重检验/嵌套CV/滚动 walk-forward；单股单路径）。验证集 CNN 集成 IC 0.0310、方向48.42%、R² −0.0033；测试 IC 高于验证，存在 regime 差异。
- **5 个 seed 测试 IC**：**0.0444 / 0.0520 / 0.0354 / 0.0483 / 0.0585**（集成0.0572）——比截至2026-05版本稳定，重复运行一致。**Ridge 测试 IC 0.0456 低于 CNN**，但方向 51.02% 更高；4根动量 0.0125。CNN 略高于线性基线，但优势很小、方向<50%。
- **稳定性历史**：截至2026-05-22 的旧样本（n=15,977）同代码曾出现 3seed 策略 +14.24% vs 5seed +54.05% 两种结果；延伸至2026-12-21后结果更稳定（+21.60%），但早期停止仍只有1–3轮、方向≈50%，**稳定性仍不足以支持交易**。

**简单策略回测（30分钟调仓、含成本）**：测试期每6根取信号；预测未来30分钟收益 >0 → 做多，否则现金；t信号→t+1根收盘执行；持有到下一执行根；买7.5bp/卖12.5bp；只多/现金；阈值0未在测试集调参。

| 组合 | 总收益 | CAGR | 最大回撤 | 年化波动 | Sharpe |
|---|---:|---:|---:|---:|---:|
| **5分钟 CNN 多/现金** | **+21.60%** | **+10.89%** | **−40.62%** | **31.16%** | **0.49** |
| Ridge 多/现金（基线） | −23.44% | −13.16% | −43.77% | 23.88% | −0.47 |
| 4根动量 多/现金 | −73.57% | −50.49% | −74.68% | 32.55% | −2.00 |
| 买入持有 002130 | −44.57% | −26.78% | −64.15% | 49.01% | −0.39 |
| 沪深300 | **+4.37%** | +2.29% | −22.95% | 16.68% | 0.22 |

- CNN **暴露 44.2%、切换 557 次**（成本已计）；测试覆盖 2025 大涨/回落与 2026 下跌。**相对沪深300收益更高，但最大回撤 −40.62%、年化波动 31.16% 远高于沪深300（−22.95%/16.68%），Sharpe 0.49 仅略高于0.22；不能只看 +21.6%，也不能据此认为有稳健 Alpha。** 收益主要来自空仓避开部分下跌与少数正确多头段，不是稳定逐笔 Alpha。
- **特征重要性 Top12（验证集4000样本置换，集成MSE增量）**：`pv_high_close_pressure_6` 0.00525、`mkt_ret_5d` 0.00465、`macd_hist` 0.00424、`ret_16` 0.00243、`minute_frac` 0.00216、`rsv_20` 0.00183、`ma20_gap` 0.00171、`intraday_ret` 0.00144、`lower_wick` 0.00133、`is_close_bar` 0.00114、`close_pos` 0.00108、`pv_ma_bias_24` 0.00098；PV 因子有参考价值但重要度小、相关特征互相替代，不能作因果解释。
- **限制**：① 单股单一路径、测试约2年，不能外推；② 方向 49.73%（<50%）、IC 0.057、R² 0.007，块IC名义显著但未多重检验/嵌套CV/walk-forward；③ 回撤 −40.62%、波动31.16%、557次切换，成本7.5/12.5bp可能低估，未模拟涨跌停/停牌/整手/最低佣金/冲击成本/T+1跨日/容量；④ 无 tick/逐笔/盘口/集合竞价；2020前无可用5分钟数据（Baostock 2017–2019返回0行）；⑤ 未重训用户 TCN，不做“CNN 一定优于 TCN”；⑥ **不构成投资建议，不改变沃尔核材当前 PIT“双项待验证”的仓位/风险规则**。**结论：延伸后更稳定，但仍是弱信号、高回撤、方向<50%，不能当可靠预测/交易策略。**
- **复现**：`python -X utf8 -m quantlab cnn-5min --symbol 002130 --epochs 30 --seeds 42,202,777,1234,2026`（默认 `--window 36 --horizon 6 --device auto`；CLI 默认 seeds 是 `42,202,777`，最终结果需显式传5个 seed）。**不联网**：读取 `002130/intraday/data/002130_5min_long_2020_2026.csv`（Baostock统一前复权全量）与 `features_5min_long.csv`；只写 `002130/intraday/5min/`（覆盖 config/models/reports/figures），**不写 `quant.db`、不写/覆盖 `reports/` 或 `docs/`、不改评分/策略**；`reports` 46、`docs` 15、`tests` 50 不变。数据抓取：Baostock `query_history_k_data_plus('sz.002130', fields..., '2020-01-01','2026-12-21', frequency='5', adjustflag='2')`。
- **`002130/intraday/5min/` 14 文件**：`README.md`、`config.json`；`models/` 5（`seed42.pt`/`seed202.pt`/`seed777.pt`/`seed1234.pt`/`seed2026.pt`，各 15,105 参数）；`reports/` 5（`cnn_5min_report.json`、`predictions_test.csv` **22,889 行**、`equity_test.csv`、`feature_importance.csv`、`training_history.csv`）；`figures/` 2（`equity_test.png`、`pred_vs_actual.png`）。当前 `cnn_5min_report.json` `generated_at=2026-12-22T00:56:47+08:00`。
- **数据目录新增/更新（`002130/intraday/data/`）**：`002130_5min_baostock_20200102_20261221.csv`（Baostock全量原文81,072根）、`002130_5min_user_20200102_20260522.csv`（用户旧前复权原始文件存档）、`baostock_002130_5min_20260525_20261221.csv`（补抓段）、`002130_5min_long_2020_2026.csv`（统一当前前复权紧凑全量81,072根）、`features_5min_long.csv`（36特征×81,072根）、`002130_1min_20260522.csv`（单日240根，不足训练）。`intraday/` 现 **38 文件** = 60min 18 + 5min 14 + 6 数据；`002130/` 现 **59 文件** = 日线21 + intraday38，仍不计入 `reports/`（46）或 `docs/`（15）。

## 策略配置说明

核心系统的配置集中在 `config/strategy.json`（参数与权重）与 `config/universe.json`（标的池）；全市场扫描使用独立的 `config/fullmarket.json`。核心配置修改后重新运行 `build`（或 `pipeline`）即可生效；全市场配置修改后见本节末尾“全市场扫描配置”。

### 常用配置项

| 配置键 | 默认值 | 作用 |
|---|---|---|
| `scoring.min_history_days` | `200` | 准入所需有效原始收盘价交易日数 |
| `scoring.min_avg_amount_20d_cny` | `50000000` | 20 日日均成交额门槛（元） |
| `scoring.valuation_window_days` / `valuation_min_obs` | `1260` / `500` | 估值自身历史分位窗口（约 5 年）与最少有效观测 |
| `scoring.min_dimension_coverage` / `min_total_coverage` | `0.5` / `0.75` | 维度分 / 综合分的最低覆盖率 |
| `scoring.score_threshold` | `60` | 策略选样的最低综合分（`min_score` 可逐策略覆盖） |
| `scoring.dimensions.<dim>.factors.<factor>` | 见上表 | 因子 `weight`、`direction`（+1/−1）、`kind`（`cross_section` / `time_series` / `direct`） |
| `scoring.asset_types.stock/etf.weights` | 见上表 | 各资产类型的维度权重 |
| `regime.*` | 见上表 | 状态指数、四个分项权重、阈值、仓位系数、分位窗口 |
| `backtest.start_date` / `out_of_sample_start` | `2021-01-04` / `2024-01-01` | 回测起点与样本外起点（`out_of_sample` 实际以 2023-12-29 收盘为基期、含 2024-01-02） |
| `backtest.initial_capital` | `1000000` | 初始资金（净值起点归一为 1） |
| `backtest.commission_bps` / `slippage_bps` / `stock_stamp_duty_bps_sell` | `2.5` / `5.0` / `5.0` | 佣金、滑点、个股卖出印花税（bp） |
| `backtest.risk_free_rate` | `0.015` | 仅用于 Sharpe、Sortino、Alpha 的无风险利率 |
| `backtest.ic_horizon_days` / `min_names_for_ic` | `5` / `5` | IC 未来收益持有交易日数、有效截面最少标的数 |
| `backtest.strategies.<key>` | 两个策略 | `label`、`asset_type`、`top_n`、`min_score`、`max_weight`、`weighting` |
| `sync.price_start` / `valuation_start` / `fundamental_start` / `index_start` | `2019-01-01` / `2016-01-01` / `2018-01-01` / `2019-01-01` | 各数据集同步起始日 |
| `sync.request_timeout_seconds` / `request_retries` / `request_pause_seconds` | `25` / `3` / `0.12` | 接口超时、重试次数、请求间隔 |
| `sync.refresh_recent_etf_shares` | `true` | 是否默认刷新最近份额；命令行 `--no-refresh-shares` 可临时关闭 |
| `sync.local_etf_db`（可选） | 未设置 → `..\A股ETF研究\etf-market.sqlite` | 本地 ETF 研究库路径 |
| `report.title` / `subtitle` / `disclaimer` | 见配置 / 默认文案 | 报告标题、副标题与免责声明（`disclaimer` 未写入默认配置时可自行添加覆盖）；`top_k_display`、`recent_trades_display` 目前为预留项，未接入报告数据（仪表盘分别固定展示 Top 8 与最近 18 条交易） |
| `universe.benchmark` / `regime_index` / `indices` / `etfs` / `stocks` | 见配置 | 基准、状态指数与固定观察池（含 `secid`、`exchange`、分组） |

### 修改配置时的注意事项

- **权重**：维度权重与因子权重建议各自合计为 1；实现会按实际合计归一，不强制等于 1，但改错量级会改变相对权重。调高某因子权重会直接改变维度分与综合分排序。
- **`kind` 与 `direction`**：`cross_section` 用于横截面排名（多数因子）；`time_series` 仅用于个股估值（`pe_ttm`、`pb`、`ps_ttm`）；`direct` 仅用于 `regime_score`。`direction` 取 +1 或 −1。
- **不要只改 JSON 新增因子**：因子键必须已在 `quantlab/scoring.py` 中有对应的原始因子面板与 `FACTOR_META` 定义；新增因子需要同时实现计算逻辑并补测试。
- **新增策略**：在 `backtest.strategies` 下加一个键即可，键名会用于报告文件 `backtest_<key>_equity.csv` / `backtest_<key>_trades.csv`，建议使用 ASCII 键名；`asset_type` 只能为 `stock` 或 `etf`。可选 `backtest.end_date`（默认取最新评估日）用于截断回测终点。
- **观察池**：修改 `config/universe.json` 会改变横截面排名、市场宽度（breadth60）、回测可选标的与基准比较，结果与旧池不可直接对比；需要确保新增 ETF 在本地份额库有覆盖（否则份额因子缺失），且各项数据能同步到。固定观察池是研究方法的一部分，不建议在比较研究结果时随意改动。
- **`--as-of` 参数**：用于复盘/审计，不会更改配置文件；修改权重后建议同时保留一份报告副本，便于对照。

### 全市场扫描配置（`config/fullmarket.json`）

全市场扫描的阈值、权重与报告条数全部来自 `config/fullmarket.json`，与 `strategy.json` 互不覆盖。仅修改**最终评分权重/深度因子权重**时，`fullmarket build` 即可重算评分与报告；若修改**过滤阈值、初筛权重、候选数量、行业最小组、ETF 纳入/排除关键词**等影响漏斗的配置，需要重新 `fullmarket sync`（或 `fullmarket run`），否则候选集合与历史缓存仍是旧口径。

| 配置键 | 默认值 | 作用 |
|---|---|---|
| `stock.min_listing_days` | `365` | 上市天数门槛（自然日；含缺少上市日期者剔除） |
| `stock.min_amount_cny` | `50000000` | 股票当日成交额门槛（元） |
| `stock.deep_candidates` | `120` | 股票初筛前 N 名进入深度候选（`--stock-deep` 可临时覆盖） |
| `stock.include_core_watchlist` | `true` | 核心池中通过第一层过滤的股票并入深度候选 |
| `stock.min_history_bars` / `min_avg_amount_20d_cny` | `250` / `30000000` | 深度校验：最少历史条数、20 日估算日均成交额门槛 |
| `stock.industry_min_group` / `prescreen_weights` | `5` / `{quality:0.45, valuation:0.55}` | 行业中性最小组；初筛质量/估值权重 |
| `etf.min_amount_cny` / `deep_candidates` | `20000000` / `80` | ETF 当日成交额门槛 / 深度候选数（`--etf-deep` 可覆盖） |
| `etf.include_core_watchlist` / `min_history_bars` / `min_avg_amount_20d_cny` | `true` / `250` / `20000000` | 核心 ETF 并入候选；深度校验门槛 |
| `history.datalen` / `request_pause_seconds` | `1023` / `0.12` | 候选历史最多条数（约 4 年）；抓取间隔 |
| `scoring.min_dim_coverage` / `min_total_coverage` | `0.5` / `0.75` | 深度评分维度 / 综合最低覆盖率 |
| `scoring.stock_weights` / `etf_weights` | 见上表 | 最终综合分的维度权重 |
| `scoring.quality_factors` / `valuation_factors` | 见上表 | 初筛因子权重（质量 5 项、估值 3 项） |
| `scoring.trend_factors` / `flow_stock_factors` / `flow_etf_factors` / `risk_factors` | 见上表 | 深度因子权重（趋势、个股/ETF 资金、风险） |
| `etf_include_keywords` | 现金流、A50、标普A股、标普中国A股 | 名称匹配的 **A 股例外放行**：先命中即归为 `a_equity`，覆盖宽泛的排除词 |
| `etf_exclude[].category` / `keywords` | 债券、货币、商品、海外 | 按 ETF 名称关键词排除非 A 股权益 ETF（已移除误杀现金流 ETF 的“现金”，并补海外关键词；详见审计记录） |
| `report.title` / `subtitle` / `top_stock_display` / `top_etf_display` | 见配置 / `25` / `20` | 全市场报告标题与展示条数 |

`history.stock_deep_extra_core` 是配置中的预留项，当前实现未使用；核心池并入由 `include_core_watchlist` 控制。`fullmarket` 的其余口径（初筛/深度公式、覆盖与排序）见[全市场扫描扩展](#全市场扫描扩展)与方法论第 13 节。

## 报告产物

核心 `build`（或 `pipeline`）一次生成下列 **13 个核心文件**；全市场 `fullmarket build`（或 `fullmarket run`）另生成 **6 个全市场文件**；`live --once` / `live` 生成 **2 个实时文件**；`reference build` 生成 **15 个参考相关文件**（决策台 5 + 历史调仓分析 4 + 参考策略 6）；`library build` 生成 **10 个因子/策略库文件**。五组报告都写入 `reports/`，现共 **46 个正式文件**（核心 13 + 全市场 6 + 实时 2 + 参考相关 15 + 因子/策略库 10）；实时聚合历史另写 `data/realtime/history.jsonl`（不计入 46 个报告文件）。**单股 CNN 实验 `002130/` 的 59 个文件（日线21+intraday38）独立存放，不计入 46 个报告与 15 个 docs；`cnn` 不写 `reports/`**。数据源：`report_data.json`（核心）、`full_market_summary.json`（全市场）、`rt_snapshot.json`（实时）、`reference_analysis.json`（参考决策台）、`reference_adjustment_analysis.json`（PIT 历史调仓分析）、`reference_strategy.json`（参考策略回测）、`library.json` / `alpha101_library.json` / `alpha158_library.json` / `classic_factors_library.json`（因子库与策略库）。

### 核心报告（13 个）

| 文件 | 内容 |
|---|---|
| `reports/dashboard.html` | 单文件离线研究台：市场总览、多维评分、策略回测、因子诊断、方法与数据五个标签页；评分表支持资产类型/评级/仅可投筛选、搜索与排序，点击行打开详情抽屉；策略切换、全样本/样本内/样本外切换、基准显隐、月度热力图；原生 SVG 绘制环境评分与历史、净值+回撤+仓位、因子 IC 条形图；含年度收益、最新目标组合与交易记录（默认最近 18 条，可展开全部）；无外部 CDN/字体/库，可 `file://` 直接打开 |
| `reports/研究日报.xlsx` | 格式化 Excel 日报：工作表 `市场概览`、`综合评分`、`因子明细`、`研究组合`、`回测指标`、`年度收益`、`净值曲线`、`回测图表`、`市场状态历史`、`因子IC`、`方法与数据`（含图表；交易明细在 CSV 与仪表盘） |
| `reports/研究日报.md` | 文本日报：市场环境、ETF/个股评分 Top 8、最新研究组合、回测摘要（全样本/样本内/样本外）、年度收益、IC 诊断、数据质量与限制 |
| `reports/report_data.json` | 完整结构化报告：`meta`、`regime`、`snapshot`、`model_portfolios`、`strategies`、`factor_ic`、`data_health`、`methodology`（含实际生效的配置与规则文字） |
| `reports/scores_latest.csv` | 最新评估日全部 56 个标的的评分宽表：`symbol`、`name`、`asset_type`、`group`、`eligible`、`rank_in_type`、`rating`、`composite`、`coverage`、`tags`、`flags`，以及 `dim_<维度>_score` / `_weight` / `_contribution` |
| `reports/factors_latest.csv` | 最新评估日全部因子长表：`symbol`、`name`、`asset_type`、`factor`、`factor_label`、`dimension`、`factor_weight`、`raw_value`、`factor_score`、`hint` |
| `reports/factor_ic.csv` | 维度级（含综合分）与因子级 IC 诊断：`level`、`asset_type`、`asset_type_label`、`dimension`、`label`、`factor`、`mean_ic`、`ic_std`、`ic_ir`、`t_stat`、`positive_ratio`、`n_obs`、`avg_names` 等 |
| `reports/model_portfolios.csv` | 两条策略在最新评估日的研究组合：`sleeve`、`sleeve_label`、`asset_type`、`symbol`、`name`、`group`、`composite`、`weight`、`tags` |
| `reports/backtest_summary.csv` | 回测指标长表：`strategy`、`label`、`asset_type`、`period`（`full` / `in_sample` / `out_of_sample`）、`series`（`strategy` / `benchmark`）及 15 项指标 |
| `reports/backtest_<key>_equity.csv` | 日度净值：`date`、`strategy`、`benchmark`、`drawdown`、`exposure`、`regime` |
| `reports/backtest_<key>_trades.csv` | 逐笔成交：`date`、`signal_date`、`symbol`、`name`、`asset_type`、`side`、`old_weight`、`new_weight`、`delta`、`price`、`trade_value`、`cost` |
| `reports/backtest_etf_rotation_equity.csv` / `_trades.csv` | 策略 `etf_rotation` 的净值与交易明细 |
| `reports/backtest_stock_multifactor_equity.csv` / `_trades.csv` | 策略 `stock_multifactor` 的净值与交易明细 |

说明：

- `<key>` 为 `config/strategy.json` 中策略的键：`etf_rotation`、`stock_multifactor`。
- 所有 CSV 使用 `utf-8-sig` 编码（带 BOM），Excel 可直接打开；`report_data.json` 与 Markdown 为 UTF-8。
- `meta.as_of` 是**最新评估日**（`as_of` 及以前最后一个有效评分日），`meta.generated_at` 是报告生成时间；`meta.price_sources` 记录最近一轮行情同步/刷新使用的来源，`meta.n_rated` 为有综合分的标的数。
- `report_data.json` 内嵌 `methodology`：实际生效的维度/因子权重、环境权重、阈值、仓位系数、规则与局限；修改配置并重建后，报告自带新的口径说明。
- 每次 `build` 覆盖同名文件；若需要对比不同日期/配置的结果，请在构建后另存 `reports/` 副本。
- 报告中的 `None` / `NaN` 一律显示为 `—`（不显示为 0）；`NR` 表示未评级。

### 全市场扫描报告（6 个）

由 `fullmarket build`（或 `fullmarket run` / `pipeline --full-market`）生成，覆盖写入 `reports/`：

| 文件 | 内容 |
|---|---|
| `reports/full_market.html` | 全市场扫描独立离线仪表盘（由 `templates/full_market.html.j2` 渲染，CSS/JS 内联、无外部资源，可 `file://` 打开）：**扫描总览、股票候选、ETF 候选、方法与数据** 四个标签页；含 KPI、过滤漏斗、市场宽度与环境、Top 5、评分表（搜索、评级筛选、表头排序）与点击行打开的候选详情抽屉（维度分、因子原始值/权重/标签/风险），以及因子分组、数据质量、方法与局限；顶部“← 主仪表盘”返回 `dashboard.html`。报告内置股票 Top 25 + ETF Top 20 明细，完整 226 只见 CSV/Excel |
| `reports/全市场扫描.xlsx` | 5 个工作表：`扫描总览`、`股票候选Top`、`ETF候选Top`、`全部深度评分`、`方法与限制`（含概览、漏斗、数据质量检查、Top 表与完整 226 只评分） |
| `reports/full_market_summary.json` | 全市场结构化结果：`meta`（快照日 `as_of`/`trade_date`、最新报告期 `report_date`、总标的数、深度评分数量、版本）、`regime`、`market_overview`、`funnel`、`stocks`（Top 25 明细）、`etfs`（Top 20 明细）、`candidate_counts`、`methodology`、`data_quality` |
| `reports/full_market_universe.csv` | 7,338 行全市场名单与快照/过滤/初筛结果（34 列）：`symbol`、`asset_type`、`name`、`exchange`、`board`、`industry`、`listing_date`、`asset_class`、`as_of`、`is_st`、`price`、`pct_chg`、`amount_cny`、`turnover_rate`、`total_market_cap`、`pe_ttm`、`pb`、`ps_ttm`、`roe_annualized`、`net_profit_yoy`、`revenue_yoy`、`gross_margin`、`ocf_to_profit_ytd`、`report_date`、`notice_date`、`exclusion_reason`、`stage`、`eligible`、`prescreen_quality`、`prescreen_value`、`prescreen_score`、`prescreen_rank`、`deep_selected`、`updated_at` |
| `reports/full_market_scores.csv` | 226 行全部深度评分（144 只股票 + 82 只 ETF，34 列）：`symbol`、`as_of`、`asset_type`、`rank`、`composite`、`coverage`、`rating`、`quality`、`valuation`、`trend`、`flow`、`risk`、`macro`、`tags`、`flags`、`factors_json`（各因子原始值/得分/权重/口径），并附带名称、行业、价格/估值/财务快照与 `prescreen_rank` |
| `reports/full_market_top.csv` | 45 行展示用 Top（股票 25 + ETF 20，22 列）：`asset_type`、`rank`、`symbol`、`name`、`industry`、`composite`、`coverage`、`rating`、`dim_quality`、`dim_valuation`、`dim_trend`、`dim_flow`、`dim_risk`、`dim_macro`、`price`、`pct_chg`、`amount_cny`、`total_market_cap`、`pe_ttm`、`pb`、`tags`、`flags` |

全市场报告说明：

- `meta.as_of` / `meta.trade_date` 是快照交易日（当前 2026-12-21），`meta.report_date` 是最新法定报告期（当前 2026-09-30）；`meta.n_stock_total=5583`、`meta.n_etf_total=1755`、`meta.n_stock_scored=144`、`meta.n_etf_scored=82`。
- `full_market_summary.json.data_quality.checks` 有 5 项检查（全市场名单覆盖、全市场估值覆盖、最新财报覆盖、候选历史与深度评分、候选历史抓取日志），与核心 `data_health` 是两套独立检查；`funnel` 给出与上表一致的各环节计数。
- 全市场 CSV 同样使用 `utf-8-sig`（带 BOM）；`full_market.html` 与 `全市场扫描.xlsx` 的数据都来自 `full_market_summary.json` + `full_market_scores.csv` 的同一快照口径。
- 每次 `fullmarket build` 会重算评分并覆盖上述 6 个文件；核心 `build` 不会生成或覆盖全市场文件，反之亦然。
- v0.2.0 起核心 `dashboard.html` 顶部新增“**全市场扫描 ↗**”入口（指向 `full_market.html`）；`full_market.html` 顶部有“← 主仪表盘”返回入口，两者通过 `serve` 或 `file://` 互相跳转。
- 修复后 `全市场扫描.xlsx` 的 `全部深度评分` 保留完整 226 只候选与六位文本代码（含 62 个前导零代码，不再被读成整数）；`扫描总览` 的中位涨跌幅当前为 **+1.76%**（旧版曾重复 ×100 显示为 +176.21%）。核心 `研究日报.xlsx` 仍为 11 个工作表，`回测图表` 的 2 个策略图系列名已修正。

### 实时监控报告（2 个）

由 `live --once`（单次）或 `live`（启动时及轮询中）生成/更新；`reports/realtime.html` 的 `window.__INITIAL__` 内嵌最近一次快照，可离线打开。`live` 另把每次轮询的聚合摘要追加到 `data/realtime/history.jsonl`（非 `reports/` 正式报告）。

| 文件 | 内容 |
|---|---|
| `reports/realtime.html` | 实时监控台离线可用页面（由 `templates/realtime.html.j2` 渲染，CSS/JS 内联、无外部资源）：5 个标签 **实时总览 / 核心观察池 56 / 全市场候选 226 / 异动与榜单 / 实时口径**；顶部有“实时连接/重连中/离线快照”状态条、深/浅色切换；支持搜索、评级/范围筛选、表头排序、点击行打开详情抽屉、因子分组、异动列表与榜单，以及“核心观察池仪表盘”“全市场扫描仪表盘”互链。通过 `live` 服务时每 2 秒 `fetch('/api/live')` 无刷新更新（筛选/排序/抽屉状态保持）；`file://` 下不发起请求，只显示内嵌快照 |
| `reports/rt_snapshot.json` | 最近一次实时快照：`meta`（标题、快照日、轮询间隔、行情源、免责声明）、`market_status`、`regime`、`indices`（6 个）、`breadth`、`core`（56 只，含静态分/评级/维度/实时字段/是否组合持仓）、`core_meta`、`candidates`（226 只）、`candidate_counts`、**`reference`（29 只去重参考持仓，含组合权重与实时行情）**、**`reference_meta`（`n_symbols=29`、`n_portfolios=2`、`as_of`）**、`movers`（涨跌/活跃榜）、`alerts`、`runtime`（轮询计数、耗时、行情时间、错误数）、`data_quality`；行情时间 `2026-12-21 16:15:00`、状态 `已收盘` |
| `data/realtime/history.jsonl` | 实时轮询聚合历史：每行 `server_time`、`quote_time`、`breadth`（涨跌家数/中位涨跌/涨跌停近似/成交额）与 `alerts` 数量；文件滚动截断（超过 5,000 行保留最近 3,000 行） |

实时报告说明：

- `live` 不修改核心、全市场静态报告；`realtime.html` 与 `rt_snapshot.json` 每次 `live --once` 或每次成功轮询覆盖写入。`rt_snapshot.json` 的当前 `meta.poll_interval_sec` 取决于启动参数（当前 `live --once` 快照为默认 `--interval 15`）。
- `rt_snapshot.core` 与 `candidates` 的静态字段来自最近收盘报告（当前均为 2026-12-21）；`price`、`pct_chg`、`amount_cny`、`turnover_rate`、`volume_ratio`、`amount_ratio`、`quote_time`、`live_strength` 为实时叠加字段。行情缺失的标的会从列表省略并计入 `runtime.quote_errors`。
- 实时页的入口：核心 `dashboard.html` 顶部与 `full_market.html` 顶部均有“实时监控”链接；`realtime.html` 顶部/底部有返回核心与全市场仪表盘的链接。也可直接访问 `http://127.0.0.1:8767/realtime.html`（`live`）或 `file://` 打开。

### 参考组合相关报告（15 个 = 决策台 5 + 历史调仓分析 4 + 参考策略 6）

全部由 `python -X utf8 -m quantlab reference build --as-of 2026-12-21` **离线一次生成**（`reference_analysis.json` / `reference_strategy.json` / `reference_adjustment_analysis.json` 当前 `generated_at` 分别约 21:55:03 / 21:55:05 / 21:55:11，以文件为准；雪球快照 `fetched_at=2026-12-21T21:03:36+08:00`）。参考组合是雪球模拟组合，非真实交易。`docs/参考组合分析.md`、`docs/历史调仓系统分析.md` 与 5 张参考相关截图是专题分析与证据，不属于 42 个报告文件；`data/reference/ref_fundamentals_history.csv` 是 PIT 财报数据（85 只 × 11 期 = 933 行），不是报告。

**A. 参考组合决策台（5 个）**

| 文件 | 内容 |
|---|---|
| `reports/reference.html` | 参考组合决策台（366,637 B；`templates/reference.html.j2`，6 标签 **组合总览 / 高成长价值先锋 / 新质策略先锋 / 历史调仓逻辑 / 高增长高质量候选 / 决策触发与方法**）：快照、门槛体检、历史统计、候选池、触发器与复核清单；经 `live` 每 2 秒用 `/api/live` 的 `reference` 更新持仓最新价/涨跌幅；topbar 新增“**策略回测**”入口指向 `reference_strategy.html` |
| `reports/reference_analysis.json` | `meta`、`user_logic`、`portfolios`、`history`、`candidate_pool`、`decision`；逐笔有意义调仓只在 `reference_trades.csv` |
| `reports/reference_holdings.csv` | 40 行（22+18）/43 列持仓体检与触发器字段 |
| `reports/reference_candidates.csv` | 30 行/21 列高增长高质量短名单 |
| `reports/reference_trades.csv` | 180 行（87+93）/18 列有意义调仓；`prior20` 为执行日前 20 个交易日收益（已修正） |

**B. 历史调仓系统分析（4 个；PIT 点时点）**

| 文件 | 内容 |
|---|---|
| `reports/reference_adjustment_analysis.json` | `meta`、`user_logic`、`pit_method`（门槛/桶/阶段）、`portfolios`（events、`pit_bucket_flow`、`alignment`、`phases`、`monthly_bucket_weights`、`lifecycle`、`case_studies`、`current_bucket_at_as_of`）、`case_studies`（14 个，含沃尔核材等）、`systematic_findings`（6 条） |
| `reports/reference_adjustment_trades.csv` | 180 行/28 列：有意义调仓 + 调仓当时 PIT 桶、前后 20 日、后 5/20/60 日收益/超额、桶标签等 |
| `reports/reference_weight_history.csv` | 10,478 行/15 列：按公开目标权重重构的逐日/月度权重 + PIT 桶 + 报告期 + 财务指标 |
| `reports/reference_lifecycle.csv` | 96 行/17 列：曾持有标的首末日期、退出日、持有天数、是否仍持有、当前权重、建仓时桶、PIT 路径等 |

**C. 高增长高质量参考策略（6 个；`reference_strategy.html` 为策略页）**

| 文件 | 内容 |
|---|---|
| `reports/reference_strategy.html` | 策略回测页（265,062 B；`templates/reference_strategy.html.j2`，6 个章节 **总览与对比 / 净值曲线与回撤 / 当前信号 / 调仓历史 / 最近信号 / 规则与局限**）：4 条净值曲线、当前 10 只目标持仓、22 期调仓历史、最近 6 期信号、规则与限制；顶部返回 `reference.html`；`file://` 可直接打开 |
| `reports/reference_strategy.json` | `meta`、`rules`、`metrics`、`metrics_order`、`equity`（441 行）、`current_signal`、`current_holdings`（10 只）、`rebalancing`（22 期）、`latest_signals`（6 期）、`limitations`；当前 `generated_at=2026-12-21T21:55:05+08:00` |
| `reports/reference_strategy_equity.csv` | 441 行/5 列：`date`、`strategy`、`csi300`、`ref_universe_ew`、`gq_universe_ew` 四条净值曲线（2025-03-03 起点归 1） |
| `reports/reference_strategy_holdings.csv` | 10 行/16 列当前目标持仓：代码、名称、行业、PIT 成长质量分/成长分/质量分、四大门槛财务、OCF/利润、近20日涨幅、当前/目标权重、状态 |
| `reports/reference_strategy_trades.csv` | 181 行/8 列逐笔成交：`symbol`、`action`、`delta_value`、`price`、`cost`、`date`、`signal_date`、`strategy` |
| `reports/reference_strategy_rebalances.csv` | 22 行/8 列月度调仓：`date`、`signal_date`、`selected`、`n_selected`、`equity_pre`、`turnover_ratio`、`cost`、`cash_after` |

参考报告说明：

- `reference build` **不联网**，读取 `data/reference/` 的 6 个本地文件（两份组合快照、两份调仓事件、`ref_daily_prices.csv`、PIT `ref_fundamentals_history.csv`）与 `quant.db` 的 `fm_market`、`index_daily`。`--as-of` 默认 `2026-12-21`，只截断行情/基准日期，不重新抓取雪球或重抓 PIT 财报。当前 `reference build` 一次覆盖 15 个参考相关报告；`live` 的 `reference`/`reference_meta` 只叠加行情，不改写这些文件。
- 决策台当前读数：高成长 22 只、累计 +45.36%、近3月 −28.95% vs 沪深300 −12.26%、前五 52.19%、高增长高质量 54.51%（13/22）；新质 18 只、累计 +37.05%、近3月 −28.43%、前五 38.25%、高增长高质量 50.50%（9/18）；严格通过门槛 216 只、短名单 30 只。完整口径见方法论第 15 节与 [docs/参考组合分析.md](docs/参考组合分析.md)。
- PIT 历史调仓分析与参考策略的规则、结果、当前信号与局限见新章节[历史调仓系统分析与高增长高质量参考策略](#历史调仓系统分析与高增长高质量参考策略)、[docs/历史调仓系统分析.md](docs/历史调仓系统分析.md)与[方法论第 16 节](docs/方法论.md)。

### 因子库与策略库报告（10 个）

由 `python -X utf8 -m quantlab library build --as-of 2026-12-21` 离线生成（不重算评分/回测；当前 `library.json.generated_at=2026-12-21T23:11:56+08:00`、`alpha158_library.json=2026-12-21T23:02:33+08:00`、`classic_factors_library.json=2026-12-21T23:04:29+08:00`，以文件为准）。`docs/library_overview.png`、`docs/因子库文献笔记.md`、`docs/当前持仓调整建议.md` 为文档/预览，不属 46 个报告文件。

| 文件 | 内容 |
|---|---|
| `reports/library.html` | 因子库与策略库页面（`templates/library.html.j2` 渲染，560,228 B；`docs/library_overview.png` 已更新）：9 族/219 因子筛选与搜索、权重/IC、方向/公式/覆盖率、Alpha158 专区、文献经典/Alpha101 专区、22 篇文献、5 张策略卡、research_gaps 与限制；主仪表盘 topbar 有“**因子库**”入口；`file://` 可离线打开 |
| `reports/library.json` | 统一库数据（441,936 B）：`meta`（219 因子/9 族/22 文献/5 策略；23 内置/158 Alpha158/16 经典/22 公式化）、`families`（9 族 + `literature_ids`）、`factors`（219 条：编号/代码/族/方向/公式/字段/四套权重/IC/`literature_ids` 等）、`literature`（22 条：id/authors/year/title/venue/url/priority/category/key_finding/takeaway/factor_families/our_use/caveat）、`strategies`（5 条）、`dimension_ic`、`how_to_use`、`research_gaps`、`pit_factors_note` |
| `reports/factor_library.csv` | **219 行/26 列**：在 25 列基础上新增 `literature_ids`；编号 `F101–F123` / `Q158-001–Q158-158` / `LIT-01–LIT-16` / `WQ001–WQ101`；含族、公式、方向、四套权重、`reference_role`、股票/ETF IC/IR/t、覆盖率等（104,216 B） |
| `reports/strategy_library.csv` | **5 行/19 列**：同前（ETF轮动、个股多因子、全市场筛选器、参考策略、PIT复盘） |
| `reports/alpha101_library.json` | Alpha101 首批 22 个：`meta`/`factors`/`ic_rows` 44 行/`formulas`（54,995 B） |
| `reports/alpha101_ic.csv` | **44 行/9 列**：22 个 WQ 因子 × 股票/ETF（`code`/`asset_type`/`mean_ic`/`ic_std`/`ic_ir`/`t_stat`/`positive_ratio`/`n_obs`/`avg_names`） |
| `reports/alpha158_library.json` | Qlib Alpha158 全 158 个（364,540 B）：`meta`（来源/结构/近似方法/评估/局限）、`factors`（`Q158-001`–`Q158-158`：subfamily/公式/含义/字段/方向中性/权重0/IC 等）、`ic_rows`（316 行 = 158 × 股票/ETF） |
| `reports/alpha158_ic.csv` | **316 行/9 列**：`name`/`asset_type`/`mean_ic`/`ic_std`/`ic_ir`/`t_stat`/`positive_ratio`/`n_obs`/`avg_names` |
| `reports/classic_factors_library.json` | 文献经典 16（33,255 B）：`meta`（PIT/覆盖/局限）、`factors`（`LIT-01`–`LIT-16`：公式/含义/字段）、`ic_rows`（22 行：16 股票 + 6 ETF 价格/风险类） |
| `reports/classic_factors_ic.csv` | **22 行/9 列**：`name`/`asset_type`/…（PIT 财务仅 27 股；价格/风险/流动性含 ETF） |

因子/策略库说明：

- `library build` 只读取现有 `report_data.json`、`full_market_summary.json`、`config/strategy.json`、`config/fullmarket.json`、`config/reference_strategy.json`、`config/factor_literature.json`、本地行情（Alpha158/Alpha101/经典16 的 IC/覆盖率计算用）并写上述 **10 个文件**；**不修改评分权重、回测结果、研究组合或任何既有报告**。Alpha158/经典16/Alpha101 仅做 IC 诊断，**未进入任何评分权重/回测/组合**；只有 23 个内置因子在评分中。若模板缺失，仍写 JSON/CSV 并提示。
- `reports/` 46 = 原 42 + 新增 4（Alpha158 2 + 经典 2）；`docs/` 15（新增 `因子库文献笔记.md`；`library_overview.png` 已更新）；`tests/` **50 项**（新增 `tests/test_alpha158.py`，更新 `tests/test_library.py`；另新增 `tests/test_cnn_stock.py` 3 项）；`002130/` 的 59 个文件（日线21+intraday38）独立存放，不计入 reports/docs。
- 9 族表、Alpha158/经典 16/Alpha101 方法、22 文献总览、research_gaps 与下一步见[因子库与策略库（含 Alpha101 扩展）](#因子库与策略库含-alpha101-扩展)、[docs/因子库文献笔记.md](docs/因子库文献笔记.md)与[方法论第 17 节](docs/方法论.md)。

## 常见问题

**Q1：首次 `pipeline` 很久、或部分数据集报错，怎么办？**
免费接口受网络与限流影响。同步按“单项失败不中止”设计：查看 `sync_log` 的错误与 `sync` 输出摘要，稍后重跑 `pipeline` 即可（upsert 可重入）。交易所份额接口不稳定时加 `--no-refresh-shares`；东方财富行情不可用时会自动切换“腾讯未复权原始价 + 新浪复权事件”备用链，`price_sources` 会记录实际来源；个别标的行情仍缺失或不完整时，运行 `python -X utf8 -m quantlab repair` 单独补全；若价格口径升级、复权事件修订（例如 510500 重复份额折算已按除权日归并）或怀疑历史日线有误，可运行 `python -X utf8 -m quantlab refresh-prices` 强制整段刷新（加 `--source tencent` 可直接走备用链）。若某些数据集始终失败，报告仍可用已有快照生成，但数据健康检查会告警。

**Q2：`sync` 返回退出码 2 是什么意思？`pipeline` 还会生成报告吗？**
`sync` 在有数据集失败（`failures_count > 0`）时返回 2，但已成功的数据已落库。`pipeline` 遇到同步失败会打印提示并继续 `build`，使用最近一次成功快照生成报告（若构建本身失败才返回非 0）。

**Q3：离线模式能做什么、不能做什么？**
`build` 本身不联网，随时可用已有数据库重建报告；`sync --offline` / `pipeline --offline` 完全不发 HTTP，只复用本地份额与“无价格 ETF”的本地收盘价回退（回退数据无 `pct_chg`，收益不含分红），不会抓取指数、财务、估值和最新份额。空库离线无法得到 000300 指数，`build` 会报“缺少市场状态指数 000300 的行情”；请先在线运行一次完整同步。已有数据库时，离线回放仍受“同一快照”限制（财务修订与总收益指数所依赖数据的后续变化并非历史时点数据）。

**Q4：提示“缺少市场状态指数 000300 的行情，无法计算环境评分”怎么办？**
`index_daily` 中没有 000300 的数据。请联网运行 `sync`（可加 `--no-refresh-shares` 避开份额接口）；若 `--as-of` 设得过早（例如早于 2019-01-01 的同步起点）也会没有指数数据。环境分是全平台必需项，缺失时不能生成评分与回测。

**Q5：为什么一些标的评级是 NR？**
准入或覆盖率不足：有效收盘价历史 < 200 个交易日（新上市/新纳入 ETF）、20 日日均成交额 < 5,000 万元，或综合覆盖率 < 75%（例如缺失维度权重合计超过 25%：个股缺质量+估值即 35%、缺质量+趋势即 45% 等）。`report_data.json` 中该标的的 `eligible`、`coverage` 与各维度 `score` 可定位原因。`NR` 不参与排名，也不能进入研究组合。

**Q6：为什么综合分 ≥ 60 的标的没有进研究组合，或组合现金很多？**
研究组合同时受 `top_n`、`min_score` 与环境系数的约束。`w_i = min(exposure ÷ 实际入选数, max_weight)`，单票上限截断后的余额**不再分配**：例如均衡（0.65）下仅 2 只 ETF 入选时，每只 25%，合计 50%，其余 50% 为现金；若环境分缺失则组合为空仓。持仓名单以 `model_portfolios` / `model_portfolios.csv` 为准；`backtest_<key>_trades.csv` 中还有每周的实际成交。

**Q7：为什么回测的样本外结果也可能偏乐观？**
样本外按 `2024-01-01` 切分，基期为 `2023-12-29`、首个样本外交易日为 `2024-01-02`（修复后已纳入当日收益与调仓成本，基准样本外 +24.45%，旧口径已作废）。但观察池、因子、权重与阈值是在同一批历史数据上设计的，属于“同一研究过程”的结果，不是预注册的前瞻性验证；此外还有固定池选择偏差、未行业中性化、未模拟涨跌停/停牌/申赎等局限。详见 [方法论 · 样本偏差与局限](docs/方法论.md)。

**Q8：为什么同一标的的历史分数会变化？**
重新同步会刷新未复权原始价、日涨跌幅（除权日按官方调整后涨跌幅；备用链由新浪复权事件合成）与财务、估值记录，并据此重建总收益价格指数；财务数据是当前时点的公开口径，可能含修订；观察池横截面变化也会改变排名分数。分数是同一快照内的相对值，跨日期只应在同一份报告内比较。需要留档时请复制整份 `reports/` 与 `data/quant.db`。

**Q9：如何回看某一天？会不会用到未来数据？**
用 `build --as-of 2026-11-20`（或 `pipeline --as-of 2026-11-20`）：加载与回测都只使用该日及以前的数据，财报用 `公告日 < 信号日` 的严格规则，信号次日执行。注意 `--as-of` 只是在同一数据库上截断，不能恢复当时已被修订的财务，或数据源后来修订的原始价/日涨跌幅。`sync --as-of` 不删除库中已有的更晚记录。

**Q10：`serve` 打不开或端口被占用？**
先确认已执行 `build` 且 `reports/dashboard.html` 存在；用 `--port 8766` 换端口（`--host` 默认 `127.0.0.1`）。`serve` 只是本地纯静态服务（**不提供 `/api/live`**），实时页会显示离线快照并处于“重连中”；需要自动刷新请用 `python -X utf8 -m quantlab live`（默认端口 8767，可用 `--port` / `--host` 修改，`--no-browser` 不弹窗）。**即使你用 `file://` 直接打开 `reports/realtime.html`，只要本机 `live` 服务在运行，页面也会自动连上 `http://127.0.0.1:8767/api/live` 并每 2 秒更新**；若没启动，页面顶部会显示“重连中”，双击 `启动实时监控.bat` 或运行 `python -X utf8 -m quantlab live` 后它会自动恢复。不建议暴露到公网；也可直接双击打开 `reports/dashboard.html`。

**Q11：如何调整策略参数、增加一条策略？**
改 `config/strategy.json` 的 `scoring`、`regime` 或 `backtest` 后运行 `build`。新增策略键会自动进入报告与 Excel；删改因子前请确认 `scoring.py` 支持对应因子键。改观察池改 `config/universe.json`。详见[策略配置说明](#策略配置说明)。

**Q12：为什么报告里有些数字是 “—”，或某维度为空？**
“—”表示数据不足/不适用（`None`/`NaN`），不是 0。常见原因：估值或财务历史观测不足、ETF 份额缺失或异常跳变、新标的上市不足 200 日、单日停牌（`close_raw` 缺失 → 当日不满足准入；总收益价格指数在上市后按零收益延续，不会把停牌日算作下跌）。检查 `report_data.json` 的 `snapshot.candidates[].factors` 与 `data_health`。

**Q13：数据如何更新？能自动每日运行吗？**
平台不自带调度器。手动运行 `python -X utf8 -m quantlab pipeline`（含全市场则加 `--full-market`，或单独 `fullmarket run`），或通过 Windows 任务计划程序在交易日收盘后调用 `scripts/run_daily.ps1`（`-FullMarket` 转发为 `--full-market`，`-Offline`、`-AsOf` 亦可组合）。核心与全市场的同步、构建与覆盖报告都可重入。`status` 可快速查看核心同步与最新评分日；全市场状态见 `fm_meta` / 报告 `meta`。`live` 是交互式长驻服务，不纳入 `run_daily.ps1`；实时历史见 `data/realtime/history.jsonl`。参考组合另用 `python -X utf8 -m quantlab reference build` 离线重建（不在 `pipeline` / `run_daily.ps1` 中；雪球快照也不由 `sync` 更新）。

**Q14：能加入其他 ETF/个股或港股、美股吗？**
当前只支持在 `config/universe.json` 中配置的 A 股 ETF 与个股，并使用 `A股ETF研究` 本地份额库（ETF 需有份额覆盖）；扩展标的会改变整个横截面排名、市场宽度与回测结果。港股/美股、期货、债券、行业轮动等不在当前实现范围内（见方法论后续路线）。

**Q15：如何运行测试？**
`python -X utf8 -m unittest discover -s tests -v`。当前共 **50 项**测试全部通过（以实际运行输出为准）。测试用合成数据验证财报公告日对齐、横截面排名、回撤、总收益价格指数（除权日按调整后涨跌幅、缺失时回退原始收益）、T+1 执行、成本记账、样本内外边界复合、新浪 ETF 重复份额折算、全市场报告期判定、ETF 分类、行业中性评分、历史因子、实时行情叠加/live_strength/异动/行情状态、缓存成交额保留与代码前导零，以及参考组合门槛标签、集中度触发公式、初日建仓剔除与远期收益、参考策略 PIT 防未来函数/行业上限选股/成本与现金记账、Alpha158 表达式/IC 与因子库 219 条/9 族/22 文献、以及 CNN 前向形状/15,297 参数、回归指标/块IC、回测 1 日滞后与成本等关键口径，不依赖联网。

**Q16：全市场扫描是全市场历史回测吗？**
不是。它是**当前快照**的分层筛选：全量覆盖的是名单、快照、动态过滤与初筛；深度评分只覆盖通过漏斗的候选池（当前快照 144 只股票 + 82 只 ETF）。全市场没有多年回测、净值曲线、策略收益或 IC 诊断；不能把 Top 列表理解为全市场历史业绩，也不能把“覆盖 7,338 只名单”理解为“对 7,338 只都做了历史回测”。详见[全市场扫描扩展](#全市场扫描扩展)。

**Q17：为什么只有 144 只股票、82 只 ETF 有最终评分？**
这是漏斗的结果（当前快照）：股票 5,583 → 过滤掉 ST 195、上市不足 152、停牌 5、成交额不足 1,770、缺快照 2 → 通过 3,459 → 深度候选 145 → 历史校验通过 144；ETF 1,755 → 非权益 357、停牌 4、成交额不足 931 → 通过 463 → 深度候选 86 → 通过 82。非候选或未通过深度校验的标的仍保留在 `full_market_universe.csv` 中，`stage` 与 `exclusion_reason` 说明去向。`--stock-deep N` / `--etf-deep N` 可临时改变候选数量，但需重新 `fullmarket sync`，且会改变评分池，不能与默认结果直接对比。

**Q18：为什么全市场评分不能与核心 56 只观察池的评分直接比较？**
两者样本、权重、因子定义与排名池都不同：核心股票估值用自身近 1,260 个交易日历史分位，现金流质量用 `ocf_to_profit_ttm`；全市场股票质量/估值用行业中性初筛分（仅最新季报/估值快照），现金流质量用 `ocf_to_profit_ytd`，趋势/资金/风险只在通过历史校验的候选池内重新排名；核心 ETF 资金含份额变动，全市场 ETF 资金不含份额。分数刻度虽同为 0–100，但只分别在各自样本内可比，不能混排或直接对照。

**Q19：`fullmarket build --as-of` 为什么提示“忽略 --as-of”？**
`fullmarket build` 只基于已存快照（`fm_meta.last_market_as_of`）重算评分与报告；`--as-of` 仅在与已存快照交易日一致时生效，不一致时会提示并沿用已存快照。要按指定日期生成全市场报告，请先 `fullmarket sync --as-of YYYY-MM-DD`（解析到不晚于该日的最新估值快照日），再 `fullmarket build`。这与核心 `build --as-of` 的“读取层截断”不同。

**Q20：全市场为什么没有 ETF 份额因子、也没有 IC/回测指标？**
没有覆盖全市场 ETF 的历史份额数据，所以全市场 ETF 资金维度改用成交额、量比、成交额变化与量价能量代理；候选历史来自新浪 K 线，最多约 1,023 个交易日（约 4 年），只够计算当前趋势/资金/风险因子，不能支撑多年回测、策略净值与 IC 诊断。ETF 初筛也没有质量/估值维度。全市场成交额为“未复权收盘价 × 成交量”估算，候选准入门槛同样使用该估算值。

**Q21：`fullmarket run` 很慢或失败怎么办？**
全市场请求量远大于核心 `sync`（全量批量快照 + 约 231 只候选历史），耗时与失败概率都更高。可先查看终端输出与 `fm_sync_log`（最近批次见 `fm_meta.last_snapshot_run`），稍后重跑 `fullmarket sync`（默认复用已满足条件的历史缓存，`--refresh-history` 才强制重抓）；`--skip-history` 只用于调试快照/初筛，正式评分必须有历史。腾讯批量行情首轮缺失时程序会按 100 只小批补抓一次；仍缺失者标为“行情抓取缺失”（不当作停牌）并写入 `quotes_bulk` error 与失败计数，`fullmarket sync` / `run` 存在失败时退出码为 2；当前快照 5,583/5,583 行情完整。也可先 `fullmarket sync` 再单独 `fullmarket build`。`pipeline --full-market` 中核心报告先完成，全市场步骤失败不影响已生成的核心报告（命令最终会报错退出）。

**Q22：怎样从主仪表盘进入全市场扫描？**
先执行 `fullmarket build`（或 `fullmarket run` / `pipeline --full-market`）生成 `reports/full_market.html`；主仪表盘 `dashboard.html` 顶部的“**全市场扫描 ↗**”链接会打开它。`serve` 服务同一 `reports/` 目录，也可直接用 `file://` 打开；如果 `full_market.html` 尚未生成，链接会打不开。核心主仪表盘和全市场扫描 topbar 还各有一个“实时监控”入口，指向 `realtime.html`。

**Q23：实时监控台是交易所直连的“真·实时”吗？和 `serve` 有什么不同？**
不是交易所直连，也不是逐笔/盘口/WebSocket 行情。`live` 用腾讯公开批量行情（`qt.gtimg.cn`）轮询：一轮约 3–5 秒（当前实测 3.65 秒），交易时段默认每 15 秒、午休/非交易时段至少 60 秒，页面每 2 秒请求 `/api/live`。`live` 同时服务整个 `reports/` 和 `/api/live`；`serve` 是纯静态服务，**没有** `/api/live`，实时页只会显示内嵌快照并提示重连中。**`file://` 打开 `realtime.html` 时，页面会尝试连接本机 `http://127.0.0.1:8767/api/live`**：`live` 在运行则每 2 秒更新，未运行则显示“重连中”并保留内嵌快照。当前行情源时间 16:15:00，已晚于 15:00 收盘，状态为“已收盘”；免费源可能延迟、限流或缺失，不能用于交易执行。

**Q24：实时页的静态综合分会随盘中涨跌重算吗？`amount_ratio`、`live_strength` 是什么？**
不会。`static_composite`、`static_rank`、`rating` 与各维度分来自最近收盘快照（当前 2026-12-21，`core_snapshot_date` / `fullmarket_snapshot_date`），盘中不重算历史因子、综合分、IC 或组合；实时列只更新 `price`、`pct_chg`、`amount_cny`、`turnover_rate`、`volume_ratio`、`amount_ratio`、`live_strength`。`amount_ratio` = 当日累计成交额 ÷ 近 20 日日均成交额，早盘天然 <1，不能直接当异常放量。`live_strength = 0.6 × 当日涨跌幅横截面分位 + 0.4 × 量能比分位`（0–100；核心 56 池与全市场 226 候选池各自在同资产类型内排名，不跨池；量能缺失时退化为涨跌幅分位）；它只是临时的盘中观察分，不是综合分、不进入回测。

**Q25：异动提醒如何触发？休市时为什么通常没有新提醒？**
服务首次轮询（`_prev_quotes` 为空）输出**状态提醒**：当日涨 ≥5%、跌 ≤−5%、`amount_ratio ≥ 1.5`。之后按相邻两次轮询比较：`pct_chg` 变化 ≥0.8 个百分点提示“盘中拉升/回落”；`amount_ratio` 上穿 1.5 / 2.0 / 3.0 提示“量能放大”。提醒按严重度排序，最多展示 24 条；休市/非交易时段行情不再变化时通常不会产生新的相邻轮询提醒，但首次启动仍可能从最近收盘行情给出状态提醒（当前快照 21 条）。异动规则见方法论 14.4。

**Q26：`live` / `live --once` 会改哪些文件？会改静态报告吗？**
`live` 与 `live --once` 会写 `reports/realtime.html`、`reports/rt_snapshot.json` 并追加 `data/realtime/history.jsonl`；不会改 `report_data.json`、`full_market_summary.json`、`dashboard.html`、`full_market.html`、回测/评分 CSV，也不会写 `quant.db`。`--once` 抓一轮后退出（不启动服务）；`live` 持续轮询直到 `Ctrl+C`。它们读取最近收盘报告作为静态参考，所以先运行 `build` / `fullmarket build` 再开实时台，才能看到最新静态评分。

**Q27：实时页能作为交易信号或用于盘中止损/择时吗？**
不能。它只做“收盘评分 + 盘口外最新价格的叠加展示”，不重算历史因子与综合分，`live_strength` 是临时的相对观察分，未经回测/IC 验证，也没有交易成本、涨跌停/停牌、盘口深度与下单模块；行情可能延迟或缺失，行情源时间可能晚于收盘。它适合观察收盘候选在盘中的表现与量价异动，不构成投资建议或交易指令，平台也不做自动下单。

**Q28：参考组合是什么？是真实交易业绩吗？**
是雪球主理人 **一舟轻渡_** 的两个**公开模拟组合**「高成长价值先锋 ZH3443358」「新质策略先锋 ZH3435885」，由已登录浏览器在 2026-12-21 读取并落盘（22 + 18 只持仓，去重 29 只）。页面显示累计 +45.36% / +37.05%、近3月 −28.95% / −28.43%（沪深300 −12.26%），但雪球模拟组合**不是真实资金交易**，页面自身也提示数据与实际操作结果可能有差异。本轮仅做研究/决策辅助，不复制持仓、不构成荐股或收益承诺；详见[参考组合与决策台](#参考组合与决策台)与 [docs/参考组合分析.md](docs/参考组合分析.md)。

**Q29：「高增长高质量」门槛是什么？为什么只有 216 只 / 30 只候选？**
用户口径：高增长 = 营收同比 ≥15% 且 净利同比 ≥20%；高质量 = ROE 年化 ≥15% 且 毛利率 ≥20%；OCF/利润 <0.6 单列观察项（不直接判失败，如新易盛 0.13、中际旭创 0.34、沪电股份 0.48）。候选池另需非 ST、当日成交额≥0.5亿元、PE_TTM>0。全市场 `fm_market` 中严格通过 216 只；按成长质量分（成长/质量各 50%）排序并限制同行业最多 3 只，得到短名单 30 只。基本面为 2026-09-30 单期快照，低基数/周期高点/一次性收益都会影响判定；候选不是买入建议。当前组合体检：高成长 54.51%（13/22）达标、新质 50.50%（9/18）达标。

**Q30：历史调仓统计怎么算？怎么理解“加仓前 20 日 −0.83%、减仓前 +14.94%”？**
仅取用户成功调仓；按执行日+标的聚合（同日多次取净变化），剔除首日建仓，`|Δ目标权重|≥1pp` 计“有意义调仓”；收益用新浪复权日线近似执行日收盘（执行日取事件后最近交易日，≤7 天），基准 000300，比较前 20 日与后 5/20/60 日收益/超额。当前：高成长 87 笔（42 加 / 45 减，换手 214.3pp），加仓前 20 日 **−0.83%**（小回撤后加）、减仓前 **+14.94%**（大涨后减），减仓后 20/60 日仍为正超额（+4.95% / +13.05%，部分减仓偏早）；新质 93 笔（42/51，换手 310.6pp），加仓前 +2.77%、减仓前 +6.95%，2025-01 单月 75 笔/245.7pp 后降频，减仓后 60 日跑输 9.89pp（事后避开部分下跌）、加仓后 60 日跑输 2.43pp。**均为描述性统计，样本小、窗口重叠，不能证明因果或预测未来。**

**Q31：集中度触发器和参考触发价是什么？可以当目标价吗？**
不是目标价。公式为 `w' = w×(1+r)/(1+w×r)`（其他持仓不变，仅该股/该行业上涨 r）；反解下一档目标权重 t：`r=(t−w)/[w×(1−t)]`，参考触发价 = 快照价×(1+r)。阈值档位：单票 10/15/20/25%、行业 20/25/30/35/40%。关键值：高成长 沃尔核材 22.63%→25% 需 +14.0%（15.81 元）、中际旭创 9.55%→10% 需 +5.2%（468.91 元）、电子 31.9%→35% 需 +15.0%；新质 沃尔 10.03%→15% 需 +58.3%（21.96 元）、中远海控 7.92%→10% 需 +29.2%（22.75 元）、有色 26.7%→30% 需 +17.7%。它只是 ceteris paribus 的机械算术，忽略现金/申赎/成本/涨跌停与主理人后续动作，**不是目标价、止损价或买卖信号**。

**Q32：风险提示（risk_flags）有哪些？页面里的“复核清单”怎么用？**
风险提示是可观测项：高成长“近3月跑输 16.69pp、前三大行业 75.4%、第一大持仓 沃尔核材 22.63%、未达标仓位 45.0%”；新质“近3月跑输 16.17pp、前三大行业 71.1%、未达标仓位 49.3%”。复核顺序：① 先核对权重≥5% 且未同时达标的持仓（高成长：沃尔核材、比亚迪；新质：沃尔核材、中远海控、紫金矿业、赤峰黄金、海康威视等）；② 用触发器提前定“涨到下一档再平衡到多少”；③ 先定风险预算/最大回撤容忍度（多只核心持仓 120 日回撤>20%、近3月跑输 16–17pp）；④ 跟踪 OCF/利润<0.6 的利润含金量；⑤ 候选池只做同行业补位/复核。以上是**条件判断与复核清单，不是买卖信号**。

**Q33：参考组合和核心 56、全市场 226、实时页是什么关系？**
四套样本、目的相互独立：核心 56 是全平台评分/回测主系统；全市场 226 是当前快照深度评分候选；参考组合是雪球两个外部组合的持仓/调仓/决策辅助；实时页是在最近收盘快照上叠加行情。参考组合 29 只去重持仓不属于核心/全市场评分池，不能用其门槛或分数与核心综合分比较；高增长高质量候选 216/30 也不等于全市场 226。`live` 的 `/api/live` 仅额外返回 `reference`（29 只，含所属组合/权重 + 实时行情）与 `reference_meta`；参考组合**不参与 `live_strength` 与异动提醒**。核心、全市场、实时、参考组合页 topbar 互相有入口。

**Q34：如何更新参考组合数据？`reference build` 会联网吗？**
不会。`snapshot`、`rebalances`、复权日线、PIT 财报历史都是 `data/reference/` 的本地文件（雪球快照本轮 `fetched_at=2026-12-21T21:03:36+08:00`）；`python -X utf8 -m quantlab reference build --as-of 2026-12-21` 只离线读取它们与本地 `fm_market` / `index_daily`，**一次生成 15 个参考相关报告**（决策台 5 + PIT 调仓分析 4 + 参考策略 6）。要更新雪球数据/PIT 财报，需重新抓取并写回该目录，再重建；`live` 只叠加 29 只参考持仓的行情，不更新权重/事件/基本面/策略信号。`reference build` 不在 `pipeline` 或 `run_daily.ps1` 中，需要时单独运行。

**Q35：历史调仓系统分析（PIT）是什么？和原来的历史调仓统计有什么区别？**
原来的 `reference_analysis.json` 用当前（2026-09-30）基本面给历史调仓贴“现在是否达标”标签；PIT 分析改用**点时点财报**（`data/reference/ref_fundamentals_history.csv`，85 只 × 2024Q3–2026Q3 共 11 期 933 行）：每个调仓日只取**公告日严格早于该日**的最近一期，计算季度年化 ROE（`WEIGHTAVG_ROE×4/q`）与累计同比，判断高增长（营收≥15%、净利≥20%）、高质量（ROE年化≥15%、毛利≥20%），分为 **GQ / growth_only / quality_only / neither** 四个桶。输出 4 个报告：`reference_adjustment_analysis.json`、`reference_adjustment_trades.csv`、`reference_weight_history.csv`、`reference_lifecycle.csv`；共 6 条系统性发现，见新章节、[docs/历史调仓系统分析.md](docs/历史调仓系统分析.md)与[方法论第 16 节](docs/方法论.md)。

**Q36：PIT 分析的主要结论是什么？**
① 方向总体对齐 GQ，但不是纯 GQ：高成长有意义加仓 92.91pp 中 GQ 占 54.5%（增长为正 71.8%），减仓 −81.34pp 中 neither 占 −43.43pp；新质加仓 GQ 53.8%、增长为正 64.5%，neither 减仓 −83.8pp。② 高成长 GQ 权重 P1 72.0→68.4%、P2 68.2→55.8%、P3 55.4→54.0%，集中度上升；新质 P1 20.0→54.9%、P2 56.4→42.8%、P3 42.6→57.6%。③ 高成长调仓集中在 2026 回撤期（P1/P2/P3 7/17/63 笔，换手 10.2/19.0/58.0pp）；新质早期 P1 80 笔/229.3pp 后降频。④ **沃尔核材** 2026Q1 财报降级为 neither 后无 ≥1pp 减仓，当前仍 22.63%；此前 7 笔有意义加仓均发生在 GQ 时。⑤ 2026 年多笔大额加仓 60 日跑输（华鲁 −25.0%、胜宏 −39.6%、长飞 −22.0%、沃尔 −16.4%）。以上均为描述性复盘，非因果。

**Q37：高增长高质量参考策略的规则是什么？和主理人的操作一样吗？**
不一样，是对公开调仓记录的**抽象**而非复刻。研究池 = 参考组合同期/当前出现过的 85 只（选择偏差）；信号日只用 PIT 已公告财报，选 GQ（营收≥15%、净利≥20%、ROE年化≥15%、毛利率≥20%）且近 20 日日均成交额≥0.5 亿元；按 PIT 成长质量分取 Top 10、同行业最多 3 只；等权基准 10%/只、单只上限 12%；持有带 90%–110% 内不动，上沿外减至基准，下沿外补至基准但近 20 日涨幅>20% 不追高；不再入选/不再 GQ/流动性不达标则退出；月末信号、**下一交易日收盘执行**；成本佣金 2.5bp + 滑点 5bp（买卖）+ 印花税 5bp（卖）；现金收益 0、不做杠杆/做空。详见 `config/reference_strategy.json` 与方法论 16.4。

**Q38：参考策略回测结果如何？能当作可复制的收益吗？**
2025-03-03 至 2026-12-21：策略总收益 **+109.66%**、CAGR 52.81%、年化波动 42.21%、最大回撤 **−46.22%**、Sharpe 1.18、年化换手 4.63x、Beta 1.93、Alpha 约 +47.15%；沪深300 +2.55%、参考池 85 只等权 +44.28%、PIT-GQ 池等权 +52.58%。**不能当作可外推收益**：85 只研究池是事后赢家池、不是全市场；样本仅约 1.8 年且集中在 AI/科技强市与 2026 大回撤；回撤 −46%、波动 42%、Beta 1.93；收益依赖少数股票；未模拟涨跌停/停牌/整手/最低佣金/冲击成本；规则为抽象非复刻。它是研究性回测，不构成投资建议或自动交易。

**Q39：当前策略信号是什么？可以直接照着买吗？**
2026-12-21 研究信号入选 10 只：长鑫科技、源杰科技、兆易创新、长飞光纤、德业股份、中际旭创、中远海能、艾力斯、方正科技、兴业银锡；目标现金 0.98%。相对当前模型权重：长鑫科技 11.13%→10.00%（高于上沿，减至基准）、兆易创新 8.79%→10.00%、中远海能 8.93%→10.00%（低于下沿且未过热，补至基准）；其余带内不动，无退出、无新入选。这是**研究模型**信号，不是主理人真实持仓，**下一交易日收盘才执行**，平台不自动下单，不构成买卖建议。

**Q40：参考策略页面/报告在哪里看？如何重建？**
`reference.html` 顶部“**策略回测**”进入 `reference_strategy.html`（6 章节：总览与对比 / 净值曲线与回撤 / 当前信号 / 调仓历史 / 最近信号 / 规则与局限）；对应数据为 `reference_strategy.json` 与 4 个 CSV（equity 441 行、holdings 10 行、trades 181 行、rebalances 22 行）。PIT 调仓分析为 4 个 `reference_adjustment_*` / `reference_weight_history` / `reference_lifecycle` 报告。重建统一用 `python -X utf8 -m quantlab reference build --as-of 2026-12-21`（离线，生成全部 15 个参考相关报告）；`serve` 或 `file://` 可直接看静态页。详见[报告产物](#参考组合相关报告15-个--决策台-5--历史调仓分析-4--参考策略-6)与[方法论第 16 节](docs/方法论.md)。

**Q41：有没有因子库/策略库？现在有多少因子？在哪里看？**
有，已从 45 因子/7 族扩为 **219 因子 / 9 族 / 22 条文献 / 5 个策略条目**：23 内置（F101–F123）+ **Qlib Alpha158 全 158**（Q158-001–Q158-158）+ **文献经典 16**（LIT-01–LIT-16）+ **Alpha101 22**（WQ）。页面为 `reports/library.html`（主仪表盘 topbar“**因子库**”入口；`file://` 可看）；数据为 `library.html/json`、`factor_library.csv`（219 行/26 列）、`strategy_library.csv`、`alpha101_library.json`/`alpha101_ic.csv`、`alpha158_library.json`/`alpha158_ic.csv`、`classic_factors_library.json`/`classic_factors_ic.csv`（共 **10 个库报告**）。重建：`python -X utf8 -m quantlab library build --as-of 2026-12-21`（离线；不重算评分/回测，只读取现有报告/配置/文献与本地行情计算 IC）。**只有 23 个内置因子进入评分；Alpha158/经典 16/Alpha101 仅做 IC 诊断，未入评分/回测/组合**。详见[因子库与策略库](#因子库与策略库含-alpha101-扩展)与[方法论第 17 节](docs/方法论.md)。

**Q42：Alpha158、文献经典 16、Alpha101 各是什么？测出来有效吗？能直接选股吗？**
- **Qlib Alpha158 全 158 个**（本次新增）：9 K线 + 4 价格结构 + 29 滚动算子 × 5 窗口；来自 Microsoft Qlib（finkit 转写表达式，本地近似复现；方向中性、仅 IC）。股票 7/158 个 |t|≥2、ETF 24/158 个；例：股票 CORD60 −0.0334（t=−2.13）、MAX60 +0.0293（t=2.11）、RSV30 −0.0291（t=−2.01）；ETF MAX10 −0.0282（t=−3.00）、MIN20 −0.0291（t=−2.90）、KMID +0.0271（t=2.88）。
- **文献经典 16 个**（本次新增）：MOM_12_1、REV_1M、MAX_RET_20、BETA_250、IVOL_60、AMIHUD_20、SIZE_LOGCAP、EP、BP、SP、ACCRUALS、NET_MARGIN、OCF_MARGIN、DEBT_RATIO、DIVIDEND_YIELD、TURNOVER_20；PIT 财务/估值多数仅 27 只个股、价格/风险/流动性覆盖核心 56。IC 例：AMIHUD_20 +0.0400（t=3.12）、EP +0.0542（t=2.95）、BP +0.0517（t=2.88）、SP +0.0316（t=2.19）、ACCRUALS −0.0379（t=−3.05）、BETA_250 −0.0331（t=−1.52）、DIVIDEND_YIELD +0.0328（t=1.69）、OCF_MARGIN +0.0223（t=1.90）、TURNOVER_20 −0.0206（t=−1.14）。ACCRUALS 是 (归母净利−OCF)/营收简化代理，不是 Sloan 原版应计。
- **Alpha101 22 个**：Alpha#1–#18、#20、#22、#23、#101 的本地近似子集；WQ018 股票 +0.0412（t=2.76）/ETF −0.0286（t=−2.76，方向相反）、WQ101 股票 −0.0237/ETF +0.0231（均 |t|≈1.7–2.3）。
**全部仅 IC 诊断（核心 56 池、周频未来 5 日、约 304 周），未做多重检验/样本外/行业市值中性化/成本后检验；个别 |t|>2 不能宣传为有效因子，不能直接用于选股。** 详见 `docs/因子库文献笔记.md` 与各 library JSON。

**Q43：如何新增/扩展因子或文献？现在能任意拖拽组合因子吗？**
不能任意拖拽，也没有全自动因子挖掘/因子合成；当前是**只读候选注册表**（219 因子/9 族/22 文献）。新增因子：① 在 `quantlab/scoring.py`（进入评分）或 `quantlab/alpha101.py` / `alpha158.py` / `classic_factors.py` 实现并定义方向/标准化；② 补编号（F/Q158/LIT/WQ）、族、公式、含义、字段、`literature_ids`；③ 进入评分须在 `config/strategy.json` / `config/fullmarket.json` 显式加权重并重建，评估覆盖率/相关性/PIT；④ 加测试并重跑对应 build 与 `library build`；⑤ 文献写 `config/factor_literature.json` 并同步 `docs/因子库文献笔记.md`。只写进库**不会自动改变评分**。当前 `research_gaps`：分析师预期/北向/龙虎榜/两融/质押/ESG 等数据未接入；Alpha191、Alpha360、SMB/HML/RMW/CMA、BAB、Sloan 原版应计、Bali MAX、Amihud 多空等未独立复现；未做中性化、多重检验、成本后 IC、样本外/滚动。下一步可在此框架继续扩展（Alpha191/Alpha360、中性化、多重检验、成本后 IC、因子合成），但须独立验证。

**Q44：22 篇文献记录在哪里看？**
`docs/因子库文献笔记.md`（新）：按多因子基础/质量与应计/动量与反转/波动与彩票/流动性与交易成本/可复现性与多重检验/开源与公式化因子 7 个主题，逐条给出规范引用、DOI/arXiv 链接、核心结论、对本库的映射与使用警告，并附 22 篇速览表、经典 16 已实现与 IC 速览、文献→因子族→验证状态映射、research_gaps。机器可读版本为 `config/factor_literature.json` 与 `reports/library.json.literature[]`（22 条；字段 id/authors/year/title/venue/url/priority/category/key_finding/takeaway/factor_families/our_use/caveat）。**文献不是收益保证**：22 篇跨市场/年代，存在发表偏倚与样本外衰减；映射仅表示设计来源，不代表等价复现或本库因子有效。

**Q45：单股 CNN（002130 沃尔核材）能做什么？结果如何？为什么不直接交易？**
能做且已做成独立可行性实验：`quantlab cnn --symbol 002130` 用 60 日×38 特征（价量/市场/流动性估值/6 个 PIT 财务）的 1D-CNN（15,297 参数）预测未来 5 日收益，3 seed（42/202/777）集成，严格时序切分（训练 2019-04~2023-12、验证 2024、测试 2025-01~2026-12），次日收盘执行。**测试 n=471：Spearman 0.110、方向 52.4%、R² −0.023、块IC 0.117（t=1.14 不显著）；三 seed 测试 IC 仅 0.009/0.058/0.025**；Ridge 验证 IC 0.436→测试 −0.087、20日动量 −0.079，验证→测试衰减大。简单多/现金策略（7.5bp 买/12.5bp 卖，95 信号日）测试 **−19.82%**，买入持有 −41.50%、沪深300 +5.62%，暴露仅 17.9%、4 次切换——少亏主要靠空仓，**不是选时能力**。因此**不能当可靠预测或交易依据**：单股单一路径、样本短、窗口重叠、seed/风格不稳、未模拟涨跌停/整手/最低佣金等；也不改变沃尔核材当前 PIT“双项待验证”的仓位规则。全部产物在 **`002130/`**（59 文件 = 日线21+intraday38；不计入 reports/docs），详细说明见 [002130/README.md](002130/README.md) 与方法论第 18 节；复现见[快速开始第 9 节](#9-单股-cnn-实验002130-沃尔核材)。

**Q45 补充——分钟级修订（2026-12-21 晚）**：用户指出“怎么可能是日线”后，已在 **`002130/intraday/`** 补 60分钟 CNN（`cnn-intraday --symbol 002130 --scale 60 --refresh`）。Sina 免费接口每周期最多约 **1,023 根**：60min≈1年（约256交易日×4根/日）、30min≈6个月、15min≈3个月、5min≈21交易日；**这不是多年 5m/1m/tick 数据**，60分钟仍 4 根/日。60min 实验：28特征×24根窗口、**9,041 参数**、3seed，train/val/test=528/260/207；测试 **Spearman 0.0072、方向 47.83%、R² −0.0104、块IC −0.0196（t=−0.14 不显著）**；Ridge 验证 0.1401→测试 0.0405、4根动量 −0.1522；简单多/现金策略 **−4.81%** vs 买入持有 −11.88% vs 沪深300 −8.09%（暴露 43.6%、4 次切换、MDD −14.08%、Sharpe −0.37）。**分钟级跑通但基本无预测力，不能当可靠模型/交易依据**；真正日内 5m/1m 需至少 2–3 年分钟/tick 数据（可替换 `002130/intraday/data/` 文件）。日线版仅保留作频率对照、不删除；详见 [002130/intraday/README.md](002130/intraday/README.md) 与方法论第 18.10 节。

**Q45 补充——5分钟长历史最终版（2026-12-22，延伸到 2026-12-21）**：用户要求“延伸到现在”“从可以获得的最早的开始”后，用 **Baostock（adjustflag=2 前复权）** 探测 2017–2019 及更早均 0 行，**最早可得 2020-01-02**；重抓 **2020-01-02~2026-12-21 共 81,072 根 5分钟K线、1,689 交易日**，统一当前前复权（用户旧文件截至2026-05-22 为旧前复权，价差约0.9%，统一用 Baostock 全量、不拼接新旧数据，原文件另存 `002130_5min_user_20200102_20260522.csv`）。最终版 `002130/intraday/5min/` 14 文件、`cnn-5min`：**36特征×36根→未来6根(30分钟)**，t+1根收盘执行；train/val/**test=46,525/11,616/22,889**（2025-01-02~2026-12-21）；15,105 参数、5seed、cuDNN 确定性；测试 **Spearman 0.0572、Pearson 0.0919、方向 49.73%、R² 0.0072、RMSE 0.01062、块IC 0.0571（t=3.53，n=3,815）**；5seed IC 0.0444/0.0520/0.0354/0.0483/0.0585；**Ridge 0.0456 低于 CNN** 但方向 51.02% 略高；4根动量 0.0125。CNN 策略 **+21.60%**（CAGR10.89%、MDD **−40.62%**、vol **31.16%**、Sharpe0.49、切换557、暴露44.2%）vs Ridge −23.44% vs 买入持有 −44.57% vs 沪深300 +4.37%（Sharpe0.22）。**延伸后较2026-05版更稳定（重复运行一致），但方向<50%、IC仅0.057、回撤−40.62%/波动31.16%，仍不能当可靠模型/交易策略**；此前截至2026-05的 +14.24% vs +54.05% 保留为不稳定历史说明。1分钟仅单日240根不足训练；用户原TCN价格水平回归 R²=0.996/RMSE0.159>last-close0.117 是伪高R²，本实验预测收益并与基线比较。详见 [002130/intraday/5min/README.md](002130/intraday/5min/README.md) 与方法论第 18.11 节。**不改变沃尔核材当前 PIT 双项待验证的仓位规则。**

## 免责声明

本项目仅用于量化研究、教学与方法验证，**不构成任何证券、基金的投资建议、要约或收益承诺**，也不提供代客理财、投资咨询或交易执行服务。

- 平台不是实盘交易系统，不连接券商、不发送委托、不保证实时性；任何研究组合都只是规则化示例。
- **实时监控**仅把免费公开行情叠加到收盘快照上：不重算综合分/因子、不构成交易信号、不自动下单；`live_strength` 与异动提醒是临时观察信息，可能延迟/缺失，不能作为交易依据。`live` 服务是否运行、行情源是否可用均无 SLA。
- **全市场扫描**是当前快照的规则化筛选，深度评分仅覆盖漏斗候选池（当前 144 只股票 + 82 只 ETF），存在漏斗选择偏差，非全市场历史回测；其名单、评分、Top 列表不构成投资建议、推荐或收益预测。
- **参考组合**来自雪球公开**模拟组合**（非真实资金交易），页面收益/调仓次数不等同真实业绩；高增长高质量体检、候选池、历史调仓统计与集中度触发器均为研究性框架或条件算术，不构成跟投、荐股、目标价、买卖信号或收益承诺；历史调仓分析非因果、样本小且重叠，不能预测未来。
- **PIT 历史调仓分析与高增长高质量参考策略**：PIT 桶虽尽量使用公告日之前财报，仍是研究性分类；85 只研究池是参考组合历史/当前涉及的非全市场选择样本（事后赢家池/幸存者偏差），回测仅约1.8年、集中在 AI/科技行情，最大回撤 −46.22%、Beta 1.93；未模拟涨跌停/停牌/整手/最低佣金/冲击成本，规则是历史抽象非主理人真实策略复刻。策略净值/信号/调仓不构成投资建议、收益承诺或自动交易，历史表现不代表未来。
- **因子库与策略库**：当前是只读候选注册表（219 因子/9 族/22 文献/5 策略；标准注册表 923 条目录，其中 691 个可复现全 A 月度因子已导入审计、232 条未导入），不是任意拖拽/自动挖掘平台；只有 23 个内置因子进入评分。**2027-01-01 起 Alpha158 158、Alpha360 360、用户 Alpha/PV 107、Alpha101 22、公告 6、派生 6 与既有 32 共 691 条已完成 fullA 月度覆盖率/IC/FDR/相关性/增量/截断审计并用于 v6 约束 ML v3；但仍未进入评分权重、生产或白名单；候选 613 项不是 613 个强因子。** 文献经典 16 仍仅做核心 56 池 IC 诊断；未做完整多重检验/样本外/行业市值中性化/成本后检验，个别 |t|>2、小样本或股票/ETF 方向相反均不能视为有效或用于选股；经典 16 为简化代理、Alpha158/Alpha101 为近似子集；22 篇文献结论存在发表偏倚与样本外衰减，映射不代表等价复现；策略库 5 条含回测策略、筛选器与研究方法，非同质可交易策略，不构成投资建议。
- **单股 CNN 实验（002130：日线 / 60分钟 / 5分钟最终版）**：日线版仅为单只股票、单一路径、约1.8–2年测试的可行性实验，**不是日内模型**，仅保留作频率对照；60分钟 Sina 短样本（最多1,023根，60min≈1年/30min≈6个月/15min≈3个月/5min≈21交易日，仍4根/日非tick）测试Spearman 0.0072、方向47.83%、块IC −0.0196不显著、策略仍亏。**5分钟长历史最终版**（`002130/intraday/5min/`，Baostock 2020-01-02~2026-12-21、81,072根/1,689交易日、统一当前前复权；36特征×36根、15,105参数、5seed）测试Spearman 0.0572、方向49.73%、R² 0.0072、块IC 0.0571（t=3.53，未多重检验）；Ridge IC 0.0456低于CNN但方向51.02%，4根动量0.0125；策略+21.60% **但最大回撤−40.62%、年化波动31.16%、Sharpe0.49、557次切换**；同代码截至2026-05旧样本曾出现+14.24% vs +54.05%，极端不稳的历史必须保留。**三者均不能外推或当作可靠预测、择时信号/交易策略；不构成投资建议；不改变沃尔核材当前 PIT 双项待验证的仓位/风险规则。** 最终版未模拟涨跌停/停牌/整手/最低佣金/冲击成本/T+1跨日限制/盘口tick，无2020前5分钟数据，不重训用户TCN，不做“谁更强”结论。
- 历史回测、因子 IC、评分与市场状态均基于有限样本、固定观察池与简化假设，存在事后选择偏差、幸存者偏差、数据修订、总收益指数口径变化、备用链降级、未模拟涨跌停/停牌/申赎/税费等局限（详见 [方法论](docs/方法论.md)）；**历史表现不代表未来收益**。
- 数据来自东方财富、腾讯行情、新浪财经、沪深北交易所及第三方公开接口，可能存在错误、缺失、延迟或变更；平台不做准确性、完整性、及时性担保。
- 使用者应自行独立判断并承担投资风险。市场有风险，投资需谨慎；据此操作，风险自担。
- 使用数据与报告前请遵守相关数据源的服务条款与法律法规，不得将数据用于未经许可的商业分发。

> 本轮审计、修复与验证记录见 [缺陷审计与修复.md](docs/缺陷审计与修复.md)；其中第 3 节列出的高优先级方法局限（全市场混合参照系、全市场覆盖≠回测、核心回测证据弱、实时仅轮询叠加等）仍然有效，不因本轮修复而消失。参考组合专题分析见 [参考组合分析.md](docs/参考组合分析.md)，PIT 历史调仓与策略化专题见 [历史调仓系统分析.md](docs/历史调仓系统分析.md)，上一轮持仓调整专题见 [当前持仓调整建议.md](docs/当前持仓调整建议.md)，22 篇因子文献阅读笔记见 [因子库文献笔记.md](docs/因子库文献笔记.md)。
