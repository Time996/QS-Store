# Data Lake：全量因子、全量数据的可扩展底座

> 目标：把“全量因子 × 全量数据 → 阶段强因子 → 阶段网格”做成**可增量、可复现、可扩展**的数据工程，而不是一次性脚本。
> 当前已落地：Baostock 全A股票基础表（5,568只，含345只退市）、交易日历（2019-01-01~2026-12-21）、行业当前快照（5,565条）、全A日线抓取器（断点续抓）。**研究范围已按用户要求缩小为 2026年12月 日线（不做全历史，不再抓5分钟）；2026-12 月表完成：5,220/5,226只(99.9%)、78,269行、15个交易日**；6只无数据（停牌/接口）单列。另新增**按需1分钟切片层**（Sina，最多1500根≈一周），已取002130与515880各1500根（2026-12-11 13:47~12-21 15:00）。财务、历史行业、全市场5分钟/tick 是显式扩展槽位。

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
  - 已取 `sz002130` 与 `sh515880` 各1500根：2026-12-11 13:47~2026-12-21 15:00，落在 `data_lake/intraday/1min/<symbol>/week.parquet`，manifest `meta/intraday.json`。
  - 用法：`python -X utf8 -m quantlab.intraday_slice --symbols sz002130,sh515880 --bars 1500 --tag week`
- 12月容量估算（仅日线）：raw约3–5MB；219因子面板约72MB（float32）；月表+因子+中间件约0.5–1GB。1分钟一周1500根/只约0.1MB；全市场一周1分钟（5,467×1500≈820万行）raw约0.4–1GB，219因子面板约7.2GB——按需只取选定股票，不做全市场1分钟。
- **12月第一版因子快照已建立**：`quantlab/dec2026_study.py` 产出33个短窗价量/流动性因子 + 月内趋势阶段（强势/弱势/震荡）+ 每日截面IC；见 `studies/dec2026_snapshot/README.md`（数据面板 `factors/dec2026_short/v1/`、`stages/dec2026_trend5/v1/`）。仅15天、未含长回看因子与PIT财务，属描述性快照，不能称阶段强因子定论。

## 8. 全A全历史日线（2026-12-22 完成，主档）

- **5,423只 / 8,921,567行 / 1,933交易日**（2019-01-02~2026-12-21），Parquet `curated/daily_bars.parquet`；应有5,467只，**缺44只退市股**（Sina不支持退市历史；Baostock仍处黑名单，恢复后补；见 `QA_2026-12-22.md`）。
- 来源：Baostock 3,776只（含历史 `isST/tradestatus/preclose/pctChg`），Sina 1,646只（raw+qfq，`pctChg` 用qfq收盘算；`isST` 以当前名称近似并标记 `st_source=current_name_approx`）。
- QA：重复主键0；OHLC越界0；负成交量/额0；`pctChg`异常约0.13%；|pctChg|>35 约1,008行（多为IPO首日/无涨跌幅限制）；停牌行22,770；ST行261,143。
- **逐日研究池** `curated/daily_universe.parquet`：`eligible_base`、`eligible_ic`（tradestatus=1、amount≥1000万、pctChg<9.5、上市≥120天、非ST）；全样本 eligible_ic 覆盖约90.2%；分年84.8%–94.3%。这只是信号日初筛，次日可买性/涨跌停需回测层再加。
- 复现：`python -X utf8 -m quantlab.data_lake curate-daily` → `python -X utf8 -m quantlab.full_market_qa`；报告 `QA_2026-12-22.md`、`meta/daily_qa.json`。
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
