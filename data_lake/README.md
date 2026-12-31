# Data Lake：全量因子、全量数据的可扩展底座

> 目标：把“全量因子 × 全量数据 → 阶段强因子 → 阶段网格”做成**可增量、可复现、可扩展**的数据工程，而不是一次性脚本。
> 当前已落地（2027-01-01 补数后）：Baostock 全A股票基础表（5,571只，含346只退市）、交易日历（2019-01-01~2026-12-31，2,922日）、行业当前快照（5,567条）、全A日线 **5,470只 / 9,012,385行 / 1,941交易日（2019-01-02~2026-12-31）**、应有5,470只/缺失0/重复0；2026-12 月表 5,229只 / 120,156行；活跃股 5,225只中 5,222只到12-31（3只新代码暂无线）。全A日线抓取器支持断点续抓与**日增量**（`ingest-daily-incremental`，低并发顺序模式）。另新增**按需1分钟切片层**（Sina，最多1500根≈一周）。财务、历史行业、全市场5分钟/tick 是显式扩展槽位。

## 1. 分层架构（数据只前进，不覆盖）

```text
SourceAdapter (Baostock / future: Wind Choice Tushare 交易所 自有tick)
        │  query + checkpoint + retry
        ▼
raw/<source>/<dataset>/part-*.parquet        # 不可变、append-only、含原始字段/原始口径
        │  schema normalize, dedupe, PIT/复权在curated构建
        ▼
curated/<dataset>.parquet                    # 统一schema、主键去重、版本化
        │  factor engine（alpha158/101/classic/191/PV + 新因子插件）
        ▼
factors/<factor_set>/v<version>/year=YYYY/part.parquet
        │  stage model（趋势/波动/量能/状态/HMM，必须ex ante）
        ▼
stages/<stage_model>/v<version>/year=YYYY/part.parquet
        │  study（因子IC/stage×factor/组合/网格/成本/walk-forward）
        ▼
studies/<study_id>/{config.json, report.json, equity.csv, ...}
```

**四层字段契约**
- raw：只追加、不修改；保留 Baostock 原字段、原始 adjustflag、preclose、pctChg、tradestatus、isST。
- curated：统一 `code`（如 sz.002130）、`date`（YYYY-MM-DD）、数值类型、主键去重；按显式规则构建复权/收益率；不覆盖原始。
- factor/stage/study：每张表/参数带 `version` 与 manifest；研究只引用版本，不引用“最新文件”。
- 任一层的补数/改口径 = 新版本 + 新 manifest，旧版本可复现。

## 2. 目录（当前实际）

```text
data_lake/
├─ lake.duckdb                         # DuckDB本地目录（轻量查询/构建curated）
├─ meta/
│  ├─ datasets.json                    # 各dataset：行数、日期、code数、状态、raw/curated文件
│  └─ daily_checkpoint.json            # 日线：每只code最后日期/行数；断点续抓
├─ raw/baostock/
│  ├─ stock_basic/part-*.parquet
│  ├─ trade_calendar/part-*.parquet
│  ├─ industry_snapshot/part-*.parquet
│  └─ daily/part-*.parquet             # 全A日线raw（后台抓取中）
├─ curated/
│  ├─ stock_basic/part-*.parquet       # A股（type=1）+ is_delisted
│  ├─ trade_calendar/part-*.parquet
│  ├─ industry_snapshot/part-*.parquet # 只有当前快照！历史行业待接
│  └─ daily_bars.parquet               # 全A日线去重合并（curate-daily生成）
├─ factors/  stages/  studies/         # 预留扩展目录
└─ README.md
```

## 3. 当前数据契约

### stock_basic（curated）
`code, name, ipo_date, out_date, type, status, is_delisted`
- 来源：`query_stock_basic()`；全表9,079行，其中 `type=1` A股 **5,568** 只；`out_date` 非空 **345** 只退市/退出。
- 股票池不删除退市股；日线抓取按 `out_date >= start` 过滤（起点前已退市的才跳过）。

### trade_calendar
`calendar_date, is_trading_day`；2019-01-01~2026-12-21 共2,912个日历日（含非交易日）。

### industry_snapshot
`update_date, code, name, industry, classification`；5,565条、截至2026-12-21。
> **只代表当前行业**，不能直接用于十年前行业中性化。`industry_history` 已在配置中留 planned 槽位，需接 Wind/Choice/聚源/中证历史行业或自行从历史成分重建。

### daily_bars（raw，Baostock）
`date, code, open, high, low, close, preclose, volume, amount, adjustflag, turn, tradestatus, pctChg, isST`
- `adjustflag=3` = **不复权**，保留原始价格；同时保存 `preclose`、`pctChg`、tradestatus、isST、turn、amount。
- 回测/因子层统一用 `pctChg` 构建**总收益指数** `TR_t = ∏(1+pctChg/100)`；raw OHLC用于网格真实价位/涨跌停；复权因子（前复权/后复权）由 `TR/close` 得到，不能把不同复权口径混拼。
- 停牌/涨跌停/ST 在 raw 中保留，因子/组合层必须显式过滤或处理，**不能默认可交易**。
- 数据范围：2019-01-01~2026-12-21；每只股票最多约1,933行（2026-12-21最新）。

### 已规划扩展槽（config/data_lake.json 中 status=planned）
- `fundamentals_pit`：PIT财报（报告期、公告日、营收/净利/ROE/毛利/OCF/资产负债率等）；需要从Baostock/其他源抓取并按公告日+1生效；**这是质量/价值/成长类因子的必选底座**。
- `minute_bars_5m`：全A分钟线（体量约几十亿行；需要分年/分月Parquet分区；与日线共用code/date，新增datetime）。
- `industry_history`：历史行业归属（points-in-time）。
- `index_constituents_history`：历史指数成分（用于指数增强/基准）。
- `tick_l2`、`options_chain`、`etf_inav`：留给Jane Street式做市/套利研究，当前不接。

## 4. 扩展点（后续补充不用改上游）

### 4.1 新数据源
在 `quantlab/data_lake.py` 实现 `SourceAdapter` 子类（返回统一DataFrame），在 `config/data_lake.json` 的 `source` 或新增 `sources` 登记，raw写 `raw/<source>/...`，curated用同一个schema；只改配置+一个adapter，不动factor/stage代码。

### 4.2 新数据集
在 `config/data_lake.json` 的 `datasets` 加一条：`name, primary_key, raw_dir, curated, schema_version, status, partition`。建议新增文件先写raw再curated；对大表按 `year=`/`month=` 分区。**不要覆盖已有raw**；改schema就升 `schema_version`。

### 4.3 新因子
将因子写成**纯函数插件**：输入统一长/宽面板（`date,code,open,...` + PIT财务），输出长表 `(date,code,factor_id,value)`；在 factor registry 声明：
```json
{"factor_id":"pv_high_close_pressure_6","version":"1.0","family":"pv","required_data":["daily_bars"],
 "lookback":6,"formula":"...","params":{...},"pit_required":false,"status":"candidate"}
```
输出写入 `factors/<set>/v<ver>/year=YYYY/part.parquet`，并写manifest（依赖的dataset版本、代码commit/公式hash、日期范围、覆盖、缺失率）。现有 `alpha158/alpha101/classic` 可做适配器逐项注册；**新增因子不需要改数据湖**。

### 4.4 新阶段模型
输出 `(date,code,stage)`（或市场级 `(date,stage)`），必须只用**当日及以前可知信息**；写 `stages/<model>/v<ver>/...`；在 `config/stage_models.json` 登记版本/参数/所需字段。阶段模型可替换（规则、HMM、变点），下游 study 不变。

### 4.5 新研究/策略
`studies/<id>/config.json` 引用特定 dataset/factor/stage 版本、train/val/test切分、IC/ICIR/换手/成本/容量口径；输出 report.json + 表/图。任何“阶段×因子”的筛选必须在这个框架内做，才能证明样本外与可复现。

## 5. 复现/操作

```powershell
cd E:\变现\系统量化研究平台
python -m pip install -r data_lake\requirements-data.txt
python -X utf8 -m quantlab.data_lake ingest-basic
python -X utf8 -m quantlab.data_lake ingest-calendar
python -X utf8 -m quantlab.data_lake ingest-industry
python -X utf8 -m quantlab.data_lake ingest-daily --workers 6 --chunk-size 5   # 全A，断点续抓
python -X utf8 -m quantlab.data_lake curate-daily
python -X utf8 -m quantlab.data_lake status
```
- 后台任务日志/断点：`data_lake/meta/daily_checkpoint.json`；重复执行同一命令会自动跳过已抓code，只补未抓/失败。
- 全A日线预测耗时：6个试点code（2 workers）28秒；6 workers 全A约需数小时（Baostock免费接口限速）；可随时断点续抓。
- 试点验证（2026-12-22）：`stock_basic` 5,568（退市345）、日历2,912天、行业5,565、6只股票11,598行日线、DuckDB curated通过且与本地旧日线口径核对（002130）。

## 6. 纪律与已知限制
- **不要用“当前池/当前行业/当前上市名单”回看历史**：必须引入退市股、历史行业/成分；当前行业快照只可用于最新截面。
- **PIT**：财务用公告日+1生效；因子计算只能使用当时已公告数据；复权/停牌/ST/涨跌停必须按当时状态。
- **Baostock免费数据**：非交易所授权、可能有口径/复权/退市覆盖遗漏；退市345只只是stock_basic `out_date` 口径，历史更早退市/长期停牌仍可能不全；不能直接作为产品级数据源。
- **全量研究≠全量数据跑一遍**：必须做因子去重/正交、阶段内IC/ICIR稳定性、walk-forward、多重检验、成本容量；否则只是在全量里挑历史最强因子（过拟合）。
- 目前 `fundamentals_pit`、`minute_bars_5m`、`industry_history` 等仍是planned；**完整全量因子（含基本面）尚未完成**，这一步只完成架构与日线底座，不虚报已完成。

## 7. 当前实际范围：2026年12月（2026-12-01~12-21，15个交易日）

- 已停止全历史抓取（保留了3,366只的全历史raw，可随时恢复；`daily_checkpoint.json` 有断点）；全A日线补齐时只对未抓股票请求12月区间，因此raw是“全历史 + 仅12月”混合层；统一用 `extract-month` 只取12月。
- 12月股票池：5226只（`ipo_date <= 2026-12-21` 且 `out_date is null or >= 2026-12-01`；剔除12月前退市）；月表 **5,220只 / 78,269行 / 5,220只×15日**（99.9%覆盖）。缺6只：创耀科技、中文在线、骏成科技、达嘉维康、华研精机、中科磁业——先以停牌或Baostock无返回处理，需单独复核。
- 月表：`curated/monthly/2026-12/daily_bars.parquet`；覆盖15个交易日 12-01~12-21；`tradestatus=0` 74行、`isST=1` 2,673行，保留未过滤。
- **不做5分钟**：5分钟全市场历史仍为planned槽位，不抓。
- **按需1分钟（Sina）**：`quantlab/intraday_slice.py` / `intraday_on_demand`；最多1500根≈5–6个交易日（Sina限制），不复权，仅选定股票的近期切片，不是全市场历史。
- 已取 `sz002130` 与 `sh515880` 各1500根（2026-12-11 13:47~2026-12-21 15:00 的历史切片），落在 `data_lake/intraday/1min/<symbol>/week.parquet`，manifest `meta/intraday.json`；该切片未随日线刷新（按需层）。
  - 用法：`python -X utf8 -m quantlab.intraday_slice --symbols sz002130,sh515880 --bars 1500 --tag week`
- 12月容量估算（仅日线）：raw约3–5MB；219因子面板约72MB（float32）；月表+因子+中间件约0.5–1GB。1分钟一周1500根/只约0.1MB；全市场一周1分钟（5,467×1500≈820万行）raw约0.4–1GB，219因子面板约7.2GB——按需只取选定股票，不做全市场1分钟。
- **12月第一版因子快照已建立**：`quantlab/dec2026_study.py` 产出33个短窗价量/流动性因子 + 月内趋势阶段（强势/弱势/震荡）+ 每日截面IC；见 `studies/dec2026_snapshot/README.md`（数据面板 `factors/dec2026_short/v1/`、`stages/dec2026_trend5/v1/`）。仅15天、未含长回看因子与PIT财务，属描述性快照，不能称阶段强因子定论。

## 8. 全A全历史日线（2026-12-22 完成；2027-01-01 补数至 12-31）

- **5,470只 / 9,012,385行 / 1,941交易日**（2019-01-02~2026-12-31），Parquet `curated/daily_bars.parquet`；应有5,470只，**缺失0**（12-22 时缺44只退市股；12-31 补数后已由 Baostock 补齐 48 只新/退市代码，活跃股仅 3 只新代码无数据）；见 `QA_2026-12-31.md`。
- 来源：Baostock 6,422,947行 / 5,470只（含历史 `isST/tradestatus/preclose/pctChg`），Sina 2,589,438行 / 1,651只（raw+qfq，`pctChg` 用qfq收盘算；`isST` 以当前名称近似并标记 `st_source=current_name_approx`）。
- QA：重复主键0；OHLC越界0；负成交量/额0；`pctChg`异常12,876；|pctChg|>35 1,042行（多为IPO首日/无涨跌幅限制）；停牌行26,456；ST行275,702。
- **逐日研究池** `curated/daily_universe.parquet`：`eligible_base`、`eligible_ic`（tradestatus=1、amount≥1000万、pctChg<9.5、上市≥120天、非ST）；全样本 eligible_ic 覆盖约90.2%；分年84.8%–94.3%。这只是信号日初筛，次日可买性/涨跌停需回测层再加。
- 复现：`python -X utf8 -m quantlab.data_lake curate-daily` → `python -X utf8 -m quantlab.full_market_qa`；报告 `QA_2026-12-31.md`（文件名/标题随数据最大日期动态生成）、`meta/daily_qa.json`。
- 下一步：全市场PIT财务/估值/历史行业 → 全A因子面板 → 2019–2022训练/2023验证/2024–2026 OOS。

## 9. 全市场PIT财务（2026-12-22 完成）

- 东方财富业绩报表31个季度（2019Q1–2026Q3）全部抓取成功，**154,217行 / 5,223只 / 0失败 / 0重复(code,report_date)**；`curated/fundamentals_pit.parquet`。
- 字段：eps、revenue、revenue_yoy、net_profit、net_profit_yoy、bps、roe、ocf_ps、gross_margin、industry、notice_date、effective_date、quarter。
- 覆盖率：eps 98.7%、bve 96.9%、roe 97.4%、gross_margin 97.1%、ocf_ps 96.9%、revenue_yoy 96.6%、net_profit_yoy 96.7%。
- **PIT口径**：`notice_date` 含重述/更新，不能当首次披露；采用 `effective_date=min(notice_date, 法定披露截止日)` 的保守规则（Q1 4/30、H1 8/31、Q3 10/31、年报次年4/30）。值仍可能为修订后数据，不是严格首次披露PIT；详见 `QA_fundamentals_pit.md`。
- 季度值为累计口径（YTD）；EP/BP/TTM 因子在下一层计算；行业为报表口径128类，可作为历史行业近似。

## 10. 全A因子面板 v1 + 全样本IC（2026-12-22）

- `factors/fullA_v1/factor_panel.parquet`：**8,921,567行 × 48列 / 5,423只 / 1,933天 / 1.9GB**；32个因子（24价量+8财务）+ 4个标签 + 研究池/ST/行业等。
- 财务因子经 `effective_date` ASOF 合并，非空 6,732,188行（75.4%，主要从2020-04-30起；2019Q1–Q3 TTM缺2018年报）。
- 研究池 `eligible_ic` 8,045,646行（90.2%）；`fwd_1`（次日收盘收益）有效 8,039,699行。
- 全样本每日Rank IC（`studies/fullA_v1_ic/ic_by_factor.csv`）：**低波/低振幅/反转/低换手**方向最强且逐年稳定：range_20 −0.0594（t−12.0）、vol_20 −0.0572（t−12.3）、ma20_gap −0.0498、lower_wick −0.0492（t−19.8）；**价值正IC**：BP +0.0312（t7.9）、EP_TTM +0.0229（t6.8）；amihud_20 +0.0217、ocf_yield +0.0160；成长/毛利率很弱（营收同比+0.002、净利同比+0.004、毛利率−0.001）。
- 警告：IC是全样本（非OOS）、是 `fwd_1` 不是T+1执行口径、未行业/市值中性、未去因子共线性、未计成本/容量、Sina ST近似、缺44只退市股；**不能直接当策略结论**。

## 11. 用户因子库（Alpha191+PV31）全A接入（2026-12-22）

- 来源 `D:\pycharm\00沃尔核材\TCN\alpha_factors.py` → 复制 `quantlab/user_alpha_factors.py`；输出222列，剔除占位0/常数后 **109个有效**（78 Alpha +31 PV）。
- `factors/user_alpha_v1/parts/*.parquet`：**8,921,567行 / 5,423只 / 1,933天 / 109因子 / 约4.6GB / 0错误 / 0重复**；计算耗时1763s。
- 因果修正：21个含全局 `_rank`（整段历史排名）的Alpha改为 **因果扩张窗口百分位**（min_periods=20）；其余57 Alpha+31 PV保持原式；benchmark=沪深300 000300。
- 用户因子全样本IC（`studies/user_alpha_v1_ic/`）：**PV_return_volatility_20 −0.0569**、PV_ma_bias_24 −0.0508、PV_ma_combo/Alpha46 +0.0508、**Alpha42 +0.0491（t19.4）**、**Alpha41 +0.0482**、**PV_abnormal_volume_20 +0.0471（t19.6）**、PV_range_ratio_10 −0.0467、Alpha48 +0.0425；109个中|IC|>0.03有68个。
- 重复很多：Alpha46=PV_ma_combo、Alpha31=PV_ma_bias_12、Alpha34=PV_ma_ratio_12、Alpha71=PV_close_return_20、Alpha18/19=PV_close_return_5；PV_return_volatility_20≈自建vol_20；Alpha132≈amount_20；PV_close_return_20≈ret_20；**下一步必须相关性聚类去重**，不能把109个都当独立Alpha。
- 新增有效因子：**Alpha42、Alpha41、Alpha48、PV_abnormal_volume_20、Alpha20**。

## 12. 沪深300基准全市场增强 v1（失败，2026-12-22）

- 规则：动态大市值代理池（月末按 amount_20 前300）+ 15个因子等权 + 月度调仓/持50只/buffer70/行业≤20%/成本；**不是官方沪深300成分内增强**（缺历史成分）。
- 结果：OOS 2024–2026 **+4.72% vs 沪深300 +23.92%（超额−19.2%，TE16%，MDD−36.7%，IR−0.19）**；全样本 −26.3% vs −4.0%；月换手140%，累计成本11.76%。
- 诊断：代理top300等权本身OOS +5.0% vs 沪深300 +23.9% → **基准/池子不匹配**；策略+4.72%≈代理+5.0%，相对代理池≈0超额；TE/换手过高。结论：v1失败；严格沪深300增强必须补历史成分/权重与优化器，或改做基准=股票池的“全市场等权增强”。
- 文件：`studies/enhance_csi300_v1/`；代码 `quantlab/enhance_csi300.py`。

## 13. 高成长价值集中策略 v1（GQ + BP/EP，2026-12-22）

- 用户确认“300太多，我的高成长价值是正确的”后重做：全A PIT GQ池（营收同比≥15、净利同比≥20、ROE年化≥15、毛利率≥20；月均约237只）+ BP/EP等权价值分 → top N（10/15/20/30/50），月度、T+1、buffer1.5N、行业≤30%、成本。
- 修复PIT并列（年报与一季报都截到4/30）造成的非确定性：按 `effective_date, report_date` 取最新；固定持仓顺序；重建因子面板。此前GQ OOS +33.7%、N10 +42.2%等未修正数字作废。
- 修正后：**GQ池等权 OOS +46.60% vs 沪深300 +23.92%（超额+22.68%，TE14.45%，IR0.59）**，但2023 −34.56%。**GQ+价值top10**：全样本+88.87%、MDD−28.99%、2023 −12.35%，但OOS +23.72%（超额−0.21%，IR0.07）；N15/20/30也跑输，N50 OOS+26.65%略赢。→ **验证到的是GQ，不是价值集中top10**；TE 15–21%不是指数增强。
- 文件：`studies/gq_value_v1/`；代码 `quantlab/gq_value_v1.py`。

## 14. GQ + 轻价值倾斜 v2（2026-12-22）

- 在GQ池内：QG=rank(ROE_TTM、毛利率、营收同比、净利同比、OCF收益率)均值；Value=rank(BP、EP_TTM)均值；Alpha=(1−w)QG+wValue；持N=30/40/50只，w=0.15/0.20/0.25，buffer1.5N、行业≤30%、月度、T+1、成本。
- **没有胜过纯GQ等权**：OOS最佳N40w20 +46.9%（≈GQ EW +46.6%），但全样本仅+12.0%（GQ EW +42.5%）、MDD−54.1%（GQ EW −48.7%）、TE22.7%（GQ EW14.5%）、2023 −33.2%；N40w15全样本−7.3%，N40w25−0.9%。没有一组同时全样本好+OOS好+回撤可控。
- 结论：验证到GQ；BP/EP轻价值倾斜与集中30–50只未带来稳定增益。文件 `studies/gq_value_tilt_v2/`；代码 `quantlab/gq_value_tilt_v2.py`。

## 15. 扩编Rank指标IC初筛（2026-12-23）

- 83个月末、354,499股票-月，标签T+1 20日收益；全A可投，对照非微盘（amount_20后30%剔除）与行业+规模中性化；`studies/rank_indicator_screen_v1/`。
- **新指标有效**：`max_ret_20` IC −0.0757（中性−0.0425，t−4.68）、`limit_up_20` −0.0736（中性−0.0433，t−6.25）→ 投机/彩票反向剔除；`gap_open_20` +0.037（中性+0.0201，t4.11）、`rev_accel` +0.0165（中性+0.0155，t4.54）、`profit_accel` +0.0162（中性+0.0148，t4.02）、`roe_change` 中性+0.0182（t3.16）。
- **无效/谨慎**：`mom_6_1`、`mom_12_1`、`breakout_20`、`trend_align`（反向!）、`ind_mom_60`、`ind_breadth`、`net_margin`弱；`amount_20`/`amihud_20` raw IC很高但中性化后消失 → 微盘幻觉；`amplitude_20`=range_20重复。
- 仍是IC初筛，未做组合/成本/容量/多重检验校正；代码 `quantlab/rank_indicator_test.py`。

## 16. TCN小批量冒烟测试（2026-12-23）

- 固定最流动500只、20因子、T=30日、月频2020–2023（36训练/12验证）、单seed、43,393参数；top20% softmax组合超额损失；27秒；未看2024–2026 OOS。
- 2023验证：最佳epoch=1 RankIC +0.110 / top20%超额+1.14%/月（win67%）；简单rank基线 IC+0.083 / +0.44%/月。**但epoch3 valIC+0.018、epoch6 −0.020；训练越久验证越差，best epoch=1 → 严重过拟合，不能证明TCN有效**。
- 结论：仅工程链路跑通；下一步全A Phase0+GBDT/MLP基线，再重跑TCN并加正则/成本；文件 `studies/deep_tcn_smoke_v1/`，代码 `quantlab/deep/tcn_smoke.py`。

## 17. 多层条件RankIC（2026-12-23）

- 83个月末，按市场趋势/近250日高点压力/波动/风格（银行+红利 vs 创业板60日）/流动性分层；14因子；`studies/conditional_rank_ic_v1/`。
- **条件效应确实强**：near_high 时 bp +0.132、range_20 −0.170、max_ret_20 −0.132、limit_up −0.106；trend_up 时 range −0.122、bp +0.095；growth_style 时 ep_ttm +0.131、bp +0.084；high_liq&down 时 trend_align −0.107、ma60_gap −0.137。
- **但横截面趋势rank在所有市场/流动性条件下均为负**：高流动性+上涨市仍低波/价值/反投机更强；低流动性主要是profit_accel +0.022，不像“周期”。→ “多层条件有效”成立，但“高流动→趋势/剩下→周期”不成立；趋势只能做绝对趋势门/ETF长期趋势。
- 注意：near_high仅9个月；280个条件检验未校正；探索性。代码 `quantlab/conditional_ic.py`。

## 20. TCN策略v2·全面增强（2026-12-23）

- v1问题：固定500池、2 seeds、GBDT强；v2升级：**全A可投月频训练**（35截面、约3,721只/期、~13万样本）+ **动态高流动500池**（每信号按amount_20重选）+ **3 seeds TCN(hidden48,3块)** + GBDT基线 + 50/50 rank集成；34个月OOS；329秒。
- **2023验证（11月）**：TCN v2 −10.62%、超额HS+0.96%/月、IR1.19；GBDT(全A) −30.35%/IR−1.72；集成−14.10%/IR0.78；base −15.89%；HS −19.29%、池 −21.95%。
- **OOS 2024–2026（34月）**：**TCN v2 +86.59%**、月均+2.25%、超额HS+1.34%、超额池+0.96%、IR0.73、MDD−10.72%、换手109%、成本3.69%；集成+76.49%/IR0.69；GBDT(全A)+37.04%/IR0.26；base+52.55%；池+26.56%；HS+26.87%；GQ+47.43%；v1 GBDT(固定500)+75.41%/IR0.73；v1 TCN+28.95%。
- 结论：全A训练+动态高流池+3seeds显著改善TCN，OOS胜HS/池/v1 TCN/v1 GBDT；2023绝对收益仍−10.62%（只是相对好）；集成无增益；仍为研究原型（分布漂移、3 seeds、未模拟容量/涨跌停/PIT行业逐日）。文件 `studies/deep_tcn_strategy_v2/`，代码 `quantlab/deep/tcn_strategy_v2.py`。
- **延续到最新全A交易日2026-12-21**：11/30信号→12/1执行→12/21 MTD **−1.28%** vs HS300 −2.32%/池−1.59%（超额HS+1.04%）；扩展OOS 35期（34完整月+12月MTD）累计 **+84.21%** vs HS+23.92%/池+24.55%，月均超额+1.33%、IR0.74、MDD−10.72%；完整34月仍+86.59%。12-22仅有核心/254候选，未纳入全A模型；12月未满月单列。

## 21. TCN日频弱调仓v1（2026-12-23）

- 规则：TCN v2每日打分（3 seeds）；动态高流动前500；top30=1/30、老仓31–60=1/60（保留减半）、>60清仓；α=25%、无交易带1%NAV、最低调仓5%NAV、单日买入≤20%、T+1；成本7.5/12.5bp；**不一定每天调，可微增/微减**。
- 2023验证：+1.64% vs HS−11.38%，年化超额+14.05%，IR2.08，MDD−14.16%，交易天96.3%。
- OOS 2024–2026（719交易日）：**+39.62%** vs HS+16.21%，年化超额+6.19%，IR0.46，MDD−13.96%，年化波动17.19%；交易天82.1%（590/719），平均持仓40.2，年化双边换手24.6x，成本7.01%。最新12-21 +1.52%，微增13/微减1。
- 对照月频TCN v2（至12-21，+84.21%/IR0.74/MDD−10.72%/成本3.69%）：**日频弱调仓未增收益、IR更低、成本更高**；20日标签模型日频调仓主要是噪声；下一步降换手/周频/日频标签重训。文件 `studies/deep_tcn_daily_soft_v1/`，代码 `quantlab/deep/tcn_daily_soft_v1.py`。

## 22. TCN v3 数据集增强 + 多任务（2026-12-23）

- 数据集 v3：v2的23股票因子 + GQ二值 + **20个用户Alpha/PV因子**（按2019–2022训练期IC选，非全109） = 44股票特征；v2的7市场通道 + near_high/bottom_trigger/high_vol = 10市场条件；标签5/20/60日多任务，早停/主评估仍20日。训练36截面（2020–2022），验证11，OOS 34月（2024-01~2026-10）；动态高流动500→top30/buffer45/行业≤30%/T+1/成本同v2；3 seeds。
- **2023验证：+10.65%** vs HS−19.29%，月均超额HS +3.00%，IR1.78，MDD−13.62%，换手167%。**OOS 2024–2026：+290.11%** vs HS+26.87%/池+26.56%，月均净+4.67%，月均超额HS +3.76%，IR1.98，t3.33，Sharpe1.36，MDD−22.98%，月换手172%，成本5.83%，月胜率64.7%。
- 对照v2：+86.59%，IR0.73，MDD−10.72%，换手109%，成本3.69%。**增强有效但风险/换手大幅上升**；收益集中（2024-08 +51.5%、2026-03 +28.6%、2024-01 +19.2%）；仍为研究原型：3seeds、单次OOS、无walk-forward、仅20/109用户因子、无容量/涨跌停、行业未接入；用户因子因果性需独立审计。
- 文件 `studies/deep_tcn_strategy_v3/`；代码 `quantlab/deep/tcn_strategy_v3.py`；数据集manifest `factors/tcn_dataset_v3/manifest.json`。

## 23. TCN v4 继续增强尝试：失败/回退（2026-12-23）

- 相对v3：用户因子20→40（第二批多为变体/高相关）、+3行业上下文（行业ret20/ret60/宽度）、+2 PIT加速度（营收/净利yoy季度差分）、seed 3→5；69股票+10市场；其余同v3。
- **结果退化**：2023验证+3.45%（v3 +10.65%），OOS 2024–2026 **+52.84%** vs HS+26.87%，IR0.52、t0.87、Sharpe0.62、MDD−17.98%、换手189%、成本6.40%；v3为+290.11%/IR1.98/MDD−22.98%。v4甚至低于v2（+86.59%/IR0.73）。
- 结论：继续堆特征不是单调增强；第二批重复因子稀释有效信号+固定容量过拟合可能。**保留v3为展示主卡，v4只作失败记录**。下一步：消融（v3原特征+5seeds、分别只加行业/PIT/第二批）、相关性聚类/增量IC筛选，再决定；v3高收益对特征集/seed敏感性需5seed/walk-forward验证。文件 `studies/deep_tcn_strategy_v4/`，代码 `quantlab/deep/tcn_strategy_v4.py`。

## 24. TCN v3 5-seed 复验（2026-12-23）

- 同v3特征集，新增seed45/46（共5 seeds 42–46）：2023验证+9.41%（HS−19.29%），超额HS/月+2.96%，IR1.43，MDD−15.71%；**OOS 2024–2026 +219.26%** vs HS+26.87%/池+26.56%，月均净+3.86%，超额HS+2.95%，IR1.92，t3.22，Sharpe1.41，MDD−14.74%，换手165%，成本5.57%，月胜率58.8%，CAGR50.6%。
- 对照v3 3seed：+290.11%/IR1.98/MDD−22.98%；5seed更温和、MDD改善；**不是3seed运气**。v4（+52.84%/IR0.52）退化是特征集问题。对外主口径用v3 5seed；3seed作参考；v4不替换。仍为研究原型：单次OOS、无walk-forward、用户因子未独立审计、无容量/涨跌停。文件 `studies/deep_tcn_strategy_v3_5seed/`。

## 25. TCN v3 + 行业ETF日频背景（“增强3”，失败/回退）

- 79只行业ETF Baostock全历史日线（2019–2026-12-23，124,158行）+45个日频ETF背景特征（8组ret5/20/breadth、全行业宽度/离散/排名、风格价差、宽基ret20）加入v3 market channels（10→55）；股票特征仍44个；5seeds；其余同v3。
- 结果：2023验证+0.03%（v3 +9.41%）；OOS 2024–2026 **+95.40%** vs HS+26.87%，IR0.90、t1.52、Sharpe1.01、MDD−11.50%、换手146%、成本4.95%；v3 5seed为+219.26%/IR1.92/MDD−14.74%。**再退化，v3保持主卡**。
- 结论：与v4一致，行业/ETF/市场背景加进来不单调；不把5min ETF（2023-08+/2026+）用于训练；v3下一步做5seed walk-forward/用户因子审计。文件 `studies/deep_tcn_strategy_v3_etf/`。

## 26. D-TCN v1：全A日频训练（5日主标签）— A/B均失败

- 设计：2020–2022**每个交易日**采样（728天，日随机900只）；1/5/20日标签，5日为主；v3的44股票+10市场特征；2 seeds；2023月末早停；OOS 2024–2026。
- 结果：验证top20 5d超额仅+0.13%，best epoch 3–4；**A月频** +23.69% vs HS+26.87%/IR0.15/MDD−27.15%/换手185%；**A周频**（151周）+1.26% vs HS+21.67%/IR−0.03/MDD−38.99%/成本26.95%；**B日频弱调仓**（719天）**−20.16%** vs HS+16.21%/IR−1.17/年化换手100.7x/成本28.72%。均远低于v3 5seed（+219.26%/IR1.92/MDD−14.74%）。
- 结论：日频训练初版失败，5日标签太噪+日/周成本高；日频差异多为噪声。不是充分调参结论；下一步需多标签权重/高频验证早停/更多epoch、先预测横截面rank、更强换手约束。当前仍以月频v3为主。文件 `studies/deep_tcn_daily_train_v1/`；代码 `quantlab/deep/tcn_daily_train_v1.py`。

## 27. TCN v3 审计：Alpha183 全样本前视（重大，2026-12-23）

- **发现**：`user_alpha_factors.py` 的 Alpha183 = `(_cumsum(close−mean24).max() − .min()) / _std(close,24)`，`cum_sum.max()/.min()` 是**全样本**归约，不是滚动/expanding；t时刻用了未来。截断重算：sz.002130 2025-06-30 截断值168.927 vs 已存197.159（+16.7%）；sz.300750/sh.600519未变说明泄漏程度随个股/日期。
- 全库扫描：负向shift 0；全样本非滚动 max/min 仅Alpha183；21个全局rank已causal。其余19个已选因子抽样截断重算基本一致。
- **影响**：v3 +290.11%/+219.26%及v4、v3+ETF、D-TCN、日频弱调仓等**所有含Alpha183的结果作废**。
- **剔除Alpha183后 v3 5seed**：2023验证−3.25%；OOS **+47.28%** vs HS+26.87%，IR0.40、t0.67、MDD−10.71%、换手161%、成本5.43%；**不如v2 +86.59%/IR0.73**，也不如GQ基线+47.43%。文件 `studies/deep_tcn_strategy_v3_5seed_no183/`；代码 `tcn_strategy_v3_5seed_no183.py`。
- **当前主口径改回v2；v3旧数字全面撤回**；用户因子库须逐个截断重算审计；Alpha183禁用；dashboard已撤下v3卡并加审计警示。审计全文 `docs/TCN_v3_audit_v1.md`。

## 28. 论文驱动的结构条件TCN v1：市场regime FiLM（试点，未通过）

- 论文依据：Moreira & Muir (2017) vol-managed；Moskowitz et al. (2012) TS momentum；TCN Bai et al. (2018)；FiLM Perez et al. (2018)。特征仅v2的23自建+7市场（无用户因子/Alpha183）；PIT 4 regime（20d vol > 训练中位；close vs MA200）；3 seeds、20d标签、同v2组合；2023验证、2024–2026 OOS。
- 结果：验证−14.43% vs v2 −10.62%；OOS +89.13% vs v2 +86.59%，IR0.87 vs0.73，t1.47，MDD−18.36% vs−10.72%，换手136% vs109%，成本4.62% vs3.69%。regime训练月分布[7,11,9,9]，OOS高波下行仅3个月。
- 结论：小幅收益/IR提升但MDD几乎翻倍、验证更差、换手成本上升，**未通过**；不能算结构条件有效。下一步：同架构multi-task基线、HMM filtered/2状态、stock结构FiLM、5seed+walk-forward。文件 `studies/deep_tcn_structure_v1/`；代码 `quantlab/deep/tcn_structure_v1.py`。

## 29. 多尺度压缩TCN v1：日线T30 + 4日线T60 + 14日线T18（试点失败）

- 近端精细+远端压缩：日线T30（v2 23+7）、4日线T60≈240d、14日线T18≈252d（trailing压缩块，因果）；三分支TCN融合→20d超额；3seed；无用户因子/Alpha183；2023验证、2024–2026 OOS；v2组合。
- 结果：2023验证+3.68%、IR2.81、MDD−8.35%看似好；**OOS +22.16% vs HS+26.87%，IR−0.09、MDD−29.52%、换手140%、成本4.74%**；v2为+86.59%/IR0.73/MDD−10.72%。**失败**。
- 结论：压缩长度可行，但三分支OOS没有增量、验证不延续；先单分支消融（4d only/14d only）、long-horizon论文特征、walk-forward；5min全A无数据，只能做002130单股局部。文件 `studies/deep_tcn_multiscale_v1/`；代码 `quantlab/deep/tcn_multiscale_v1.py`。

## 30. 多尺度压缩TCN v2：加入4日/14日MA族（仍失败，但改善）

- 在v1上给4日线加MA5/10/20/60 gap、MA5/20斜率、MA5/10与MA20/60 gap、多头排列；14日线加MA5/10/20 gap、MA5/20斜率、MA5/10与MA10/20 gap、排列（MA60需840天，训练不足未加）；市场HS300同加MA5/20 gap/斜率；日线T30保留；无用户因子/Alpha183；3seed、20d、同v2组合。
- 结果：验证+1.43%/IR2.75/MDD−7.88%；OOS **+55.57%** vs HS+26.87%、月均超额HS+0.62%、IR0.47、t0.78、MDD−15.32%、换手128%、成本4.34%；比v1（+22.16%/IR−0.09/MDD−29.52%）明显改善，**但仍低于v2（+86.59%/IR0.73/MDD−10.72%）**。
- 结论：MA对压缩分支有增量（+22%→+56%），但多尺度整体不赢v2；验证好/OOS弱，36截面过拟合；下一步单分支消融、MA60/长期论文特征、walk-forward；5min仅002130。文件 `studies/deep_tcn_multiscale_v2/`；代码 `quantlab/deep/tcn_multiscale_v2.py`。

## 31. 量化库标准化 v1（参照正规量化，2026-12-24）

- 建立唯一**因子注册表** `data_lake/factors/FACTOR_REGISTRY.json` / `factor_registry.csv`：**154条**（自建32 + v2派生6 + 用户109 + planned7）；状态：**banned 1（Alpha183）**、pending_audit 108、legacy_unverified 38、planned7；**allowed_in_new_research=0**；白名单 `factor_whitelist.json` active=[]；v2的23特征只标 `baseline_legacy`，不是新研究白名单。
- 建立唯一规范评价入口 `quantlab.standard.factor_eval`：月度/日度rank IC、ICIR、Newey-West t、十分位多空/t、top decile换手、分年度IC、行业/规模代理中性化；全样本仅研究评价，不代表OOS、不做多重检验。
- 示例（全样本、行业中性、fwd_20）：EP t-tm IC+0.0335/NW t2.95/多空+0.82%/月；range_20 IC−0.0766/NW t−7.89/多空−0.97%/月（负向）。输出 `reports/factor_eval_example.json`。
- 标准文档 `docs/量化库标准化_v1.md`、`quantlab/standard/README.md`、测试 `tests/test_library_standard.py`（通过）。旧 `quantlab/deep/*` 与并行脚本标 legacy；失效实验全部列注册表 invalidated_experiments。
- 未完成：109用户因子截断重算审计→白名单、数据补齐（市值/PIT行业/退市/股息/应计/资产增速/SUE）、Barra-lite风险模型、约束优化器、walk-forward、2027+ OOS。

## 32. 软件栈标准化 v1（全栈，2026-12-24）

- canonical 层：`quantlab.core`（paths + `RunContext` 可复现manifest / run registry）、`quantlab.standard`（registry/factor_eval/inventory/verify/CLI）、`config/stack_standard.json`、`pyproject.toml`。
- **事故修复**：新标准包最初误建为 `quantlab/library/`，遮蔽了原 `quantlab/library.py`（219因子库）；已更名 `quantlab/standard/`，`quantlab.cli`/原 library 恢复；`verify` 加防回归检查。**不要再建 `quantlab/library/`。**
- 全栈 inventory：86个py、23,460行；canonical 9文件540行；`quantlab/deep` 14文件3,113行全标 `legacy_trial`；旧平台模块（56根级/全部）标 `legacy_platform`，不物理搬迁、保持 dashboard 可运行。清单 `reports/stack_inventory.json`/`.csv`。
- 命令：`python -X utf8 -m quantlab.standard {verify,inventory,registry,factor-eval ...}`；`verify` 全 true；`tests/test_stack_standard.py` 通过；旧 `python -m quantlab` 入口保持可用。文档 `docs/软件栈标准化_v1.md`。
- 规则：canonical 只能依赖 core/standard，禁止 import `quantlab.deep`；每个新回测/研究必须用 `RunContext` 写 manifest（config_hash/git/data_versions/seeds/artifacts/metrics）；新数据/风险/组合/执行层待建。

## 33. TTM前视审计：fullA_v1 的 EP/ROE/OCF 被未来年报污染，fullA_v2 已修复（2026-12-24）

- **发现**：`fullA_factors.py::_ttm_financials` 对Q1–Q3用**当年年报**（当年Q4才公告，属于未来）而非上年年报；如600519 2024Q1 EPS TTM 旧71.25 vs 修正62.10；EP旧0.0391→新0.0335，ROE旧38.2→新32.7。且2026-05起EP/ROE覆盖断崖（2026-05 843/86,642，2026-09 0，bp正常）。
- **修复**：`fullA_factors_v2.py`：`annual["year"] += 1`（Q1–Q3用上年年报；Q4用当年累计）；重建 `data_lake/factors/fullA_v2/`（8.92M行，financial_rows 7.56M）；覆盖恢复：2026-09 EP 102,955。`fullA_v1`标TTM INVALID，只归档。
- **影响**：v2旧+86.59%/IR0.73、v4、GQ、v3_etf、D-TCN等所有使用v1 TTM字段的结果**全部作废**；EP IC旧+0.0335/NW2.95→**+0.0175/NW1.55**；ROE **−0.01235/NW−1.13**。
- **重训 v2**：fullA_v2上3seed，`studies/deep_tcn_strategy_v2_ttmfix/`：2023验证−4.75%；**OOS TCN +47.89%/IR0.23/t0.39/MDD−7.83%/换手84%/成本2.83%**；ensemble +45.08%/IR0.21；base +42.08%。**不显著；旧+86.59不能引用**。
- **默认切换**：`factor_eval`、`risk.barra_lite` 默认 fullA_v2；注册表加 `data_version_warnings`/`ttm_bug_affected`；dashboard撤下v1/v2旧卡并加TTM审计banner。审计全文 `docs/TTM前视审计_2026-12-24.md`。
- **2027-01-01 补数重建后的限制**：`d1b018f` 严格公告日规则与 Eastmoney“最新公告日期=最新重述日”冲突；重建后 2019–2020 `ep_ttm`/`roe_ttm` 覆盖为空，`financial_rows=6,270,054`（此前7,561,312），`data-quality` gate 报 EP/ROE coverage cliff；需原始公告日才能恢复早期覆盖。详见 `docs/TTM前视审计_2026-12-24.md` §6。

## 34. 机构级层：Barra-lite风险模型 + 约束优化器 + 成本/容量 + 指标/walk-forward（2026-12-24）

- `quantlab/risk/barra_lite.py`：6风格（size=log amount代理、value、quality、vol、momentum、liquidity）+128行业；月度横截面回归；cov对角收缩0.3；特质方差；严格只用as_of之前36个月；输出组合年化波动/因子风险贡献。**不是CNE6**：无历史市值/PIT行业/beta。
- `quantlab/portfolio/optimizer.py`：SLSQP，long-only、sum=1、单票≤5%、行业≤25%、单边换手≤20%、风险厌恶+成本惩罚；输出预期收益/波动/换手/最大权重。`demo.py`在fullA_v2 as_of 2026-10-30（60只宇宙/初始top30等权）：初始α0.394%/月、vol23.07%→优化后**α0.498%/月、vol22.18%、换手14.31%、n32、maxW5%、maxInd25%**；单日dry-run、非回测。
- `quantlab/execution/costs.py`：线性7.5/12.5bp + sqrt冲击 + 10%ADV容量；`evaluation/metrics.py`：MDD/Sharpe/Newey-West/DSR；`backtest/walkforward.py`：expanding+embargo；`tests/test_risk_portfolio.py`通过。
- 仍未做：真实组合回测/归因、涨跌停/停牌/容量全模拟、Barra历史市值/PIT行业、walk-forward评估、2027+OOS。输出 `reports/risk_optimizer_demo.json`（RunContext manifest已写）。

## 35. 端到端吸收重放 v1 修复版：Ridge→Barra-lite→可行优化器→成本（仍失败，2026-12-24）

- 目标：吸收Qlib式流水线/Alphalens因子评价/Riskfolio约束优化/vectorbt·RQAlpha执行思路；数据fullA_v2；16论文因子；每月扩展Ridge λ30；每月重估风险；top60宇宙；5%单票/25%行业/20%换手；fwd_20+线性成本；46个月（2023验证+2024–2026已污染post-hoc）。代码 `quantlab/alpha/linear.py`、`quantlab/pipeline/walkforward_linear.py`。
- **修复**：① 优化器可行初始点/投影→**SLSQP成功率100%**（原39.1%），运行355秒（原1020秒）；② **历史自由流通市值** `float_mcap=close*volume/(turn/100)`，`fullA_v2/float_mcap.parquet` 8,045,646行，风险模型size改log float_mcap；③ `data-quality`门禁通过（TTM fixed/无覆盖断崖/float_mcap完整）。
- **重跑结果**：2023验证 −35.80% vs HS−22.65%（IR−1.54）；2024–2026 +13.88% vs HS+27.96%（IR−0.02）；全部−26.89%；MDD−37.64%；换手46.2%、成本1.79%；EW top30 gross −21.37%。**仍失败，且优于/差于修复前：−22.76%→−26.89%**，说明求解失败不是唯一问题。
- 结论：基础设施通过、策略失败；alpha弱/Barra-lite代理/执行简化仍是主因；仍缺PIT行业/beta/涨跌停/容量/干净OOS；2024–2026不可当OOS。文件 `studies/walkforward_linear_riskopt_v1/README.md`；结果 `reports/walkforward_linear_riskopt_v1.json`、`reports/data_quality_gate.json`。

## 36. 界面信息架构重构（2026-12-24）

- 新增统一入口 `reports/index.html`；全站9个HTML页面共用一条全局导航：**首页 / 研究台 / 标准研究 / 因子库 / 全市场 / 参考组合 / 实时 / 日报**；当前页高亮，参考策略页高亮“参考组合”。
- 旧各页 `.topbar-right`/`.topbar-back`/顶层 `.nav` 交叉链接由 `body.ql-nav-on` 隐藏，页内Tabs保留；所有模板加 `site_nav.js` 运行时兜底；`quantlab.standard.navigation` 单一数据源；`python -m quantlab.standard site` 可一键重建首页/标准页并归一化全部页面。
- 测试 `tests/test_navigation.py`；全站检查9页各1条全局导航、active高亮正确、旧交叉链接隐藏、所有导航目标存在；文档 `docs/界面信息架构_v1.md`；预览 `reports/index_preview.png`。

## 37. 因子库升级 v1（2026-12-24）

- 新增 canonical 因子库页 `reports/factors.html`（`quantlab/standard/factor_library.py`）：**154条注册表**、状态（banned/pending/legacy/planned）、审计、baseline、方向、IC、备注；**搜索 + 按状态/来源筛选**；顶部 KPI（白名单0、banned 1=Alpha183、pending 108、legacy 38、planned 7）。
- 标准评价区（fullA_v2，行业中性，全样本非OOS）：EP +0.0175/NW1.55、ROE −0.01235/NW−1.13、range_20 −0.0766/NW−7.89；同时展示 EP/ROE 的 v1→v2 修正对比（旧结论失效）。
- 导航“因子库”指向新 `factors.html`；旧219因子库 `library.html` 保留为 legacy 子页；首页增加“因子库·标准注册表”卡片；`tests/test_navigation.py` 扩至10页；`python -m quantlab.standard site` 重建全站。
- 当前**白名单仍为空**；页面明确“不能选股”；下一步：109用户因子逐个截断重算→白名单，fullA_v2重算全部自建因子IC。

## 38. 因子库开源扩展 v2：154 → 917 条候选（2026-12-24）

- 参考并导入：**Qlib Alpha158 158**（已实现待审计）、**Qlib Alpha360 360**（planned，60d×6字段）、**WorldQuant Alpha101 101**（22已实现+79计划）、**GTJA Alpha191 191**（78已实现+113计划）、**文献经典16**、旧平台内置15、自建38、用户Alpha/PV109、planned paper7。
- 注册表 `FACTOR_REGISTRY.json` 917条：**planned_import 552、pending_audit 304、legacy_unverified 53、planned 7、banned 1（Alpha183）**；`allowed_in_new_research=0`、`whitelist active=[]`。来源分布记录在 `source_counts`。
- 页面 `reports/factors.html` 升级：917行搜索/筛选、来源KPI、标准评价（EP/ROE/range）、v1→v2修正对照；完整表 `FACTOR_REGISTRY.json`；`python -X utf8 -m quantlab.standard site` 重建。
- **数量≠有效**：未实现条目只是 planned_import；已实现未审计只是 pending_audit；真正可用于新研究=白名单=0。下一步：在已实现候选358条中做截断重算/PIT审计→白名单；未实现552条按Alpha101/Alpha191→Alpha360优先级移植。

## 39. 因子审计 v1：用户因子抽样截断重算（2026-12-24）

- 静态扫描：user Alpha183 全样本cumsum（已banned）；Alpha158/101/classic 的`shift(-5)`是fwd标签需人工确认；fullA_v1 TTM前视是语义bug（已由TTM专项审计）。
- 截断重算抽样：5股票×2截断日（2024-06-28、2025-06-30），同代码重算对比：**tested 108 / passed 107 / warned 1（Alpha183）**；通过者状态 `audit_status=causal_truncation_sample_pass`，**仍 `allowed_in_new_research=false`、whitelist=[]**（需全量截断/PIT/多重检验/walk-forward）。
- 证据 `reports/factor_audit_v1.json`；页面顶部审计进度已更新；审计文档 `docs/因子审计_2026-12-24.md`；命令 `python -X utf8 -m quantlab.standard audit`。

## 40. 因子IC审计：141个×fullA_v2月度IC+BH-FDR（2026-12-24）

- 范围：自建32 + 用户109 =141；fullA_v2；2020-04~2026-10共79期月度信号；fwd_20；rank IC/t/BH-FDR；全样本非OOS。
- 结果：**FDR通过105**；加同号pre/post+|IC|≥0.015后 **stage2统计候选104**（Alpha183强制排除；仍不是白名单）；例如 Alpha42 IC+0.0748/t6.95、Alpha132 −0.1131/t−6.37、amount_20 −0.1131/t−6.37、Alpha32 +0.0425/t5.95。
- 注意：stage2候选高度相关（Alpha132与amount_20同IC）、全样本；不能选股，须相关性聚类→walk-forward/OOS→成本后组合；白名单仍0。文件 `reports/factor_ic_audit_v1.json`/`.csv`；命令 `python -X utf8 -m quantlab.standard.batch_ic`（模块）；页面显示审计进度。

## 41. 最终因子选择+组合验证：19个代表，IC强但组合失败（2026-12-24）

- 训练期FDR（2020–2022）→2023/后验同号→价值相关性聚类（|corr|≥0.8）→ **19个代表**（Alpha42、vol_20、amount_20、PV_price_volume_corr_10、turn_20、range_20、Alpha36、Alpha132、PV_high_volume_corr_10、PV_return_volatility_20、PV_volume_volatility_20、Alpha16、PV_price_volume_divergence_6、Alpha32、Alpha41、ma60_gap、Alpha34、PV_ma_ratio_12、PV_ma_bias_12）。
- 等权方向复合IC：训练0.1149/t5.64、2023验证0.1228/t3.07、2024–2026后验0.1063/t3.93。
- **组合回测仍失败**：2023 −39.34% vs HS−22.65%（IR−1.44、MDD−38.74%）；2024–2026 +15.18% vs HS+27.96%（IR0.15、MDD−50.04%）；全部−30.13%；换手70%、成本3.19%。
- **IC强≠可交易**；`factor_whitelist.active=[]`，`research_stage2`=19个仅研究候选。文件 `reports/factor_final_selection_v1.json`、`reports/factor_composite_v1.json`；代码 `quantlab/standard/final_selection.py`、`quantlab/pipeline/factor_composite.py`。

## 42. 多资产ETF趋势/风险平价v1：跨市场对冲有效，但不能救因子（2026-12-24）

- 数据：Baostock 15只ETF（宽基/红利/创业板/科创/国债/黄金/豆粕/纳指/标普/恒生/H股/中概），2019–2026；`multi_asset/etf_daily.parquet`。
- 策略：月度12m动量+10mMA；inverse 60d vol；单资产30%；12% vol target；无杠杆；成本7.5/12.5bp；研究回测。
- 结果：2020–2026 **+46.20%** vs HS300+13.93%、MDD−12.68%；**2023 −4.14%** vs HS−9.75%（因子多头−39.43%）；2024–2026 +30.13% vs +24.49%、Sharpe0.94。
- 合成（2023–2026 46月）：因子−29.68%/MDD−50.26%；多资产+24.73%/MDD−8.61%；**50/50 −0.22%/MDD−28.92%；70/30 +10.69%/MDD−19.48%**。多资产被因子拖累；跨市场解决坏市场，不解决因子Alpha崩盘。
- 文件 `studies/multi_asset_trend_v1/README.md`、`docs/多资产趋势_v1.md`、`reports/multi_asset_trend_v1.json`、`multi_asset_trades.csv`；代码 `quantlab/data/fetch_multi_asset_etf.py`、`quantlab/pipeline/multi_asset.py`。

## 43. 19因子复合增强v3：风格残差中性+MA200降仓（2026-12-25）

- v3：对19因子复合分数按Barra-lite **行业+Size/Value/Quality/Vol/Momentum/Liquidity** 做残差中性；再按HS300<MA200降仓（空仓）。
- 结果：2023 v1−39.34%→v2−39.43%→**v3−39.91%**→v3+overlay **−15.20%**；2024–2026 v1+15.18%→v3+15.75%→overlay +10.85%；全部v1−30.13%→v3−30.45%→overlay **−6.00%**；MDD v1−50.04%→overlay−31.83%。
- 结论：风格中性化无效；降仓有效仍负；**多资产趋势/风险平价 同46月+24.73%/MDD−8.61%**明显更优；增强方向改为多资产/CTA/多空，因子多头只小权重。
- 文件 `reports/factor_composite_v3.json`、`factor_composite_v3_trades.csv`；代码 `quantlab/pipeline/factor_composite_v3.py`；文档 `docs/增强结果_2026-12-25.md`。

## 44. P0-1 多空诊断：19因子复合是空头端alpha（2026-12-25）

- top500 amount；top30/bottom30等权；2023-01~2026-10（46月）；成本近似多头/空头各0.1%/月。
- **多空净 +197.91%**（mean+2.65%/月、Sharpe1.26、MDD−20.30%）；多头 −13.79%（MDD−37.05%）；空头 −80.26%（MDD−79.90%）。
- 分年度：2023多空+31.96%（多头−37.48%、空头−55.64%）；2024–2026多空+125.75%（多头+37.88%、空头−55.50%）。
- 结论：因子有预测力但**主要靠空头端**；A股纯多头无法兑现；应走指数期货/ETF对冲、long-short/融券池；前沿论文 Stambaugh et al.2012、Avramov et al.2013、Israel & Moskowitz2013一致。`reports/factor_long_short_v1.json`；代码 `quantlab/pipeline/factor_long_short.py`；文档 `docs/前沿论文升级_v1.md`。

## 45. 系统性结论（2026-12-25）

- 汇总：审计（Alpha183/TTM）、917候选/107抽样/105FDR/19代表、19因子多头v1-v3全失败、风格中性无效、MA200降仓仍负、多空净+197.91%/Sharpe1.26（空头端alpha）、多资产trend/RP 2020–2026 +46.20%/MDD−12.68%、2023 −4.14%。
- 结论：**IC高≠组合赚钱；空头端alpha；long-only无法兑现；当前唯一正收益方向=跨市场多资产趋势/风险平价；因子只能long-short/对冲研究；不再继续加因子/调top30多头**。完整文档 `docs/系统性结论_2026-12-25.md`。

## 46. 市场缺陷的数据现象（2026-12-25）

- top30/bottom30（46月）：多空净+197.91%、top−13.79%、bottom−80.26%；bottom beta1.60、alpha−36.52%/年；top beta1.23、alpha−2.13%/年；LS净beta−0.37、alpha+32.26%/年。
- 上涨月LS+2.07%（胜率50%）、下跌月+3.18%（75%）；bottom波动37.6% vs top26.6%；2026-06 bottom−30.7%。
- long-only v1−30.13、v2−29.68、v3−30.45；MA200空仓−6.00；EP/ROE弱；19代表偏量价/波动/流动性。
- 文档 `docs/缺陷的数据现象_v1.md`。

## 47. 论文强因子增强v1：paper_only long-only转正，混合19反而拖累（2026-12-25）

- paper composite：Value(EP/BP)、Quality(ROE/毛利/OCF/OCF-EPS)、Low-risk(vol/range/downside)、Reversal(5/20d)、MAX、52w high、Liquidity(turn/amount/amihud)、Growth；行业中性、等权类别；fullA_v2。
- 结果（46月，2023–2026）：**paper_only long +17.36%/MDD−17.50%**（2023 −16.26%、2024–26 +40.15%）；19_base −28.55%/MDD−41.89%；混合70/30 −30.32%、30/70 −16.43%，均被19拖累。
- paper_only LS +359.78%/Sharpe1.47/MDD−31.24%；19_base LS +176.03%/Sharpe1.19（本次统一buffer按score排名）。
- 多资产同期 +24.73%/MDD−8.61%/Sharpe0.64；paper+multi混合不改善Sharpe，多资产单跑最优。
- 结论：**增强不是把论文因子加到19上，而是paper-only单独替代19做long-only**；2023仍负、Sharpe0.35，下步补Accruals/SUE/asset growth+vol target。`reports/paper_enhance_v1.json`；代码 `quantlab/pipeline/paper_enhance.py`；文档 `docs/论文因子增强_2026-12-25.md`。

## 48. 允许空仓：paper_only + 市场状态overlay（2026-12-25）

- paper_only long-only：base +17.36%/MDD−17.50%/Sharpe0.35；2023−16.26%、2024–26+40.15%。
- 空仓规则：MA200<0、HS6<0、HS12<0、both(HS6<0或HS<MA200)，全现金/半现金；完整HS历史。
- 最佳风险调整：**both→半现金 +14.85%/MDD−10.50%/Sharpe0.41**（2023−9.74%、2024–26+27.24%）；**HS12<0→全现金 +11.35%/MDD−7.36%**（2023−2.19%）；both全现金+10.71%/MDD−9.66%（2023−2.85%）。
- 现金减损有效、收益下降；多资产同期+24.73%/MDD−8.61%/Sharpe0.64仍最优；配置：多资产核心+paper_only卫星。文件 `reports/paper_cash_v1.json`；代码 `quantlab/pipeline/paper_cash.py`；文档 `docs/允许空仓_2026-12-25.md`。

## 49. 绝对拐点分析+TCN动态仓位v1（2026-12-26）

- HS300 8% ZigZag：23拐点；trough中位 RSI31/breadth0.13/dd−18%/fwd20+5.9%；peak中位 RSI74/breadth0.78/dd−5.6%/fwd20−3.5%；拐点后验明显、提前信号弱。
- 当前2026-12-22：HS300 3956.55、dd−21.9%、RSI23.5（3.4%分位）、below200−12.5%；深度超卖但无右侧确认。
- TCN绝对收益（未来20d）2019–2022 train / 2023–2026 test：日IC0.040、方向准确率47.4%；HS300择时 tcn_bin−32.57%/Sharpe−0.82、tcn_cont−14.83%；paper_only TCN cont+17.35%/Sharpe0.41/MDD−11.64%（always+17.36%/0.35/−17.5%）；不如both半现金/多资产。
- 结论：TCN没学会绝对拐点；动态仓位应做风险预算而非预测顶底；多资产仍最优。文件 `reports/tcn_absolute_v1.json`；代码 `quantlab/deep/tcn_absolute_v1.py`；文档 `docs/绝对拐点分析_2026-12-26.md`。

## 50. 5分钟线能补多少（2026-12-26）

- 本地 `etf_5min_baostock`：79 ETF、1,286,926行；深市33只2023-08起(506日、24,288根)；沪市46只2026-01起(236日、11,328根)；2026全79只；**2020–2022=0、沪市2023–2025=0**；无HS300指数/全A个股5min。
- 若付费补全79 ETF 2019–2026≈720万根（当前5.6×）；HS300 5min≈9.28万根（日频48×）；top500≈4,560万根；全A≈4.56亿根不现实。
- 对TCN绝对拐点：**5min不能补2019–2022训练历史，也不增加独立拐点数**；只可用于2024–26深33/2026全79的日内特征增量验证；绝对拐点模型仍应低权重/风险预算为主。文档 `docs/5分钟数据评估_2026-12-26.md`。

## 18. 绝对底部触发条件（2026-12-23）

- 沪深300 2019–2026、绝对阈值（不是rank），T+1买入后20/60日；基线fwd20 +0.40%/胜率49%，fwd60 +0.92%/胜率50%。
- **有效组合**：`dd20(距252日高≥20%) & breadth20<=20% & amount_z>=0.5` → fwd20 +4.74%/中位+6.15%/胜率75%、fwd60 +8.17%/胜率100%；但仅8天/3段（2022-03-17、2023-12-08、2024-01-18）。`breadth20<=15%`：157天/29段，fwd20 +3.12%、fwd60 +6.24%、胜率66%/68%。
- **单独无效**：RSI<=30 +0.26%、near250low −0.75%、EP_pct>=80% −1.51%、amount_z>=1 −0.70%、limitdown>=50 +0.47%；“跌深/便宜/超卖”不等于绝对底部。
- 结论：绝对底部是多条件（深回撤+广度冰点+放量恐慌）；可做底部风险层，但不能单独择时；样本仅3–29段；文件 `studies/bottom_triggers_v1/`，代码 `quantlab/bottom_triggers.py`。

## 19. TCN策略v1（高流动池·约1小时原型，2026-12-23；已修正）

- 固定高流动500只（2019-01按amount_20降序、code升序）；23股票因子rank+7市场/多条件通道，T=30；周频训练2020–2022（142截面）、2023周频早停、2024-01~2026-10信号/持有到2026-11-30共34个月OOS；2 seeds；月频top30、buffer45、行业≤30%（PIT行业）、T+1、成本7.5/12.5bp。全流程71秒。
- **修正**：原行业分类取2019-01全缺失→行业cap只买约16只（非top30）；选池并列无tie-break→池不稳。已改PIT行业前填+`amount_20 DESC, code`；修正后严格top30。此前“+107%/IR1.10”数字作废。
- **2023验证（11月）**：TCN −1.85%/月均−0.13%/超额HS+1.76%/IR5.01/MDD−7.55%；GBDT +6.13%/超额+2.54%/IR2.70；base −0.98%。**TCN验证未胜GBDT**。
- **OOS 2024–2026（34月，到11/30）**：TCN +28.95%、月均+0.91%、超额HS−0.01%、IR−0.00、MDD−26.63%、月换手170%；**GBDT +75.41%、月均+1.85%、IR0.73、MDD−12.49%**；base +28.86%；池等权+32.09%；HS+26.87%；GQ EW +47.43%（34月）。
- 结论：**TCN v1未过Gate**；OOS低于池等权、无选股alpha；GBDT是更强基线；模型对选池/seed敏感（best epoch从34/26变16/4）。补上2026-10-30信号（持有到11/30）；11/30信号20日标签需到12月底，超出12/21数据故不纳入。不上线；下一步以GBDT基线，TCN作补充需更大数据/正则/稳定性检验。文件 `studies/deep_tcn_strategy_v1/`，代码 `quantlab/deep/tcn_strategy_v1.py`。
