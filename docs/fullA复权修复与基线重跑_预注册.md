# fullA 复权修复与基线重跑：预注册方案

日期：2027-01-02 · 分支：`research/fullA-repair-baseline` · 状态：**在构建修复面板、重跑任何结果之前写入**
定位：**数据缺陷修复 + 基线敏感性重跑；不是新策略搜索，不改 v6、不进白名单、不宣称干净 OOS**

## 0. 背景与要回答的问题

PR #97 的审计发现：`quantlab/fullA_factors_v2.py` 在构造总收益价格 `tr` 时没有对缺失 `pctChg` 做 `coalesce`。DuckDB 中 `greatest(1 + NULL/100, 1e-6)` 返回 `1e-6`，于是停牌/无成交日的缺失 `pctChg` 被复利成约 −100%。这影响：

1. `ret_1/ret_5/ret_20/ret_60/ret_120/ret_250` 六个因子；
2. `fwd_1/fwd_5/fwd_20/fwd_t1` 四个标签；
3. 由上述字段派生的既有 `fullA_v2` 研究、v6 的选股/IC，以及 ML v1/v2/v3 的训练标签与组合收益（`fwd_1` 复利）。

已知计数（修复前，2027-01-01 审计）：原始日线缺失 `pctChg` 12,874 行 / 1,069 只；审计样本 351,223 条 eligible 月末行中 `ret_250<−50%` 14,932 行、`ret_20<−50%` 815 行；`fwd_1<−0.5` 12,246 行（全样本）、eligible 1,024 行。v6 季度高年化档已披露持仓中，2023Q2 的 `sh.601916` 有 6 个持有日 `fwd_1<−0.5`；balanced 同。

本轮要回答：**修正复权后，既有 32 因子、691 因子审计、v6 基线、ML v1/v2/v3 的结论是否仍然成立？** 不预设修复会变好或变差；如实报告变化。

## 1. 修复面板：`fullA_repair_v1`（不覆盖 fullA_v2）

- 位置：`data_lake/factors/fullA_repair_v1/factor_panel.parquet`（本地大文件，不入 Git）；`float_mcap.parquet` 从 fullA_v2 原样复制。
- 构造：保留 fullA_v2 的全部列、行、键和顺序，**只替换**以下 10 列：
  - `ret_1/ret_5/ret_20/ret_60/ret_120/ret_250`：用 `tr_corr` 计算 `tr_corr/lag(tr_corr,n)-1`；
  - `fwd_1/fwd_5/fwd_20/fwd_t1`：用 `tr_corr` 计算 `lead(tr_corr,n)/tr_corr-1`（`fwd_t1 = lead(tr,2)/lead(tr,1)-1`）；
  - `tr_corr = exp(sum(ln(greatest(1 + coalesce(pctChg,0)/100, 1e-6))) OVER (PARTITION BY code ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW))`。
- 其余列（`close`、`pctChg`、`eligible_*`、`vol_*`、`ma*`、财务因子、`industry` 等）从 fullA_v2 原样保留；`vol_*`/`rsi` 等本来按 `count(pctChg)` 处理缺失，不因 tr 修复而改变。
- 验收：
  - 行数、代码数、日期数与 fullA_v2 相同（9,012,385 行 / 5,470 只 / 1,941 日），`(date,code)` 唯一；
  - 非替换列与 fullA_v2 完全一致（抽样与汇总校验，必要时 `EXCEPT ALL`）；
  - 修复后 `fwd_1 < −0.5`、`fwd_20 < −0.5` 的行数应显著下降；若仍有，逐条检查是否为真实极端行情，不强行截断；
  - 变化行必须落在缺失 `pctChg` 的复权影响窗口内：`ret_n` 在缺失日及其后 n−1 行内；`fwd_n` 在缺失日前 n 行内；其余行应完全一致。
  - 5 只股票 × 2 cutoff 的 `fwd_1` 重算与修正后 panel 对齐（样本校验）。
- 已知边界：这是“把缺失收益当作 0 收益”的最小修复；不重算财务数据、不改变行业分类、不改变 universe、不改 32 因子定义或 v6 规则。`fullA_v2` 原文件保持不动，作为历史基线。

## 2. 重跑范围与规则（全部沿用原预注册规则）

### 2.1 691 因子审计（修复标签/既有32因子）

- 用 `quantlab.pipeline.all_factor_audit` 在同一 eligible 样本（2020-01～2026-11，351,223 行）上重跑：
  - 既有 32 因子读取 `fullA_repair_v1`；其余 659 个新因子面板不变（它们已用缺失收益=0构建），但标签 `fwd_20` 使用修复后的值；
  - 覆盖率/IC/BH-FDR/相关性/增量/候选规则与 PR #97 完全一致（覆盖≥80%、|全IC|≥0.01、q≤0.10、两子期同号）。
- 输出：`reports/all_factor_audit_repair_v1.json`、`all_factor_audit_repair_ic.csv`、`all_factor_audit_repair_ic_series.csv`。
- 不更改候选规则；不把 613 或修复后的候选数直接当白名单。

### 2.2 v6（全部 10 个变体，主看 quarterly_high / quarterly_balanced）

- 用 `composite_enhance_v6` 同一代码、同一因子引擎、同一构造/成本/DSR 口径，读取 `fullA_repair_v1`；
- 输出到新文件：`reports/fullA_repair_v6.json`、`fullA_repair_v6_trades.csv`、`fullA_repair_v6_selections.csv`；
- **不覆盖**已发布的 `composite_enhance_v6.*`；`comparison_to_v5` 不再作为有效比较（v5 仍为修复前），在结果 JSON 中标注/清空；
- 主端点：quarterly_high / quarterly_balanced 年化、Sharpe、月度路径回撤、换手、成本、2×成本、分年、DSR；与已发布 v6 的 24.82% / 22.97% 对比。
- 若修复后 v6 仍高，不改变其已披露的风险（集中度、2024 主导、无干净 OOS）；若变化大，先报告差异，不做晋升。

### 2.3 ML v1 / v2 / v3（全部 8 个策略；主看 fusion_high）

- 用原预注册规则在同一修复面板/标签上重跑：
  - v1（32 因子 + size，预注册 `docs/横截面机器学习选股研究_预注册.md`）；
  - v2（32 + 每子族前5 Alpha158 + 6 公告 + size = 68，预注册 `docs/因子库增强与横截面ML_v2_预注册.md`）；
  - v3（691 全池训练期选 30 + size，预注册 `docs/全因子导入与选强_预注册.md`）。
- 模型/组合/成本/折叠/选强规则全部不变；v6 基准使用**修复后 v6 选股**（同一修复面板），保证同口径；
- 输出到新文件：
  - `reports/fullA_repair_ml_selection_study.json`、`fullA_repair_ml_selection_predictions/picks/trades/monthly_ic.csv`；
  - `reports/fullA_repair_ml_selection_ext_study.json`、`fullA_repair_ml_selection_ext_predictions/picks/trades/monthly_ic.csv`；
  - `reports/fullA_repair_ml_selection_all_study.json`、`fullA_repair_ml_selection_all_predictions/picks/trades/monthly_ic.csv`；
- 不覆盖 v1/v2/v3 已发布结果；DSR trial 计数沿用原研究（v1 8/78、v2 8/86、v3 8/94），修复重跑是同一试验的敏感性重算，不新增因子/模型搜索；并在报告中说明。
- 主比较：修复后 v3 `fusion_high` vs 修复后 `v6_high`；同时列修复后 v1/v2 与修复后 v6，及修复前后变化。所有 8 个 ML 策略全部报告。
- 2027 数据继续保留；2023–2026 已反复观察，无干净 OOS。

## 3. 判定与披露

- **H0（修复不改变结论）**：修复后 v6 high 仍明显高于全部 8 个 ML 策略，691 审计的候选数量级与增量 IC 结论不变。
- **H1（修复改变结论）**：修复后 v6 或 ML 的排名/量级出现实质变化（例如某 ML 超过 v6，或 v6 与 ML 的相对差距方向改变）。
- 以修复后主端点为准报告，同时保留修复前数字作历史对照；不因修复后结果好坏改模型/规则，不把修复重跑包装成新 alpha。
- **数据质量/边界**：修复面板仍是研究用、非白名单；不修改 fullA_v2 原始数据、不改既有已发布报告；所有修复结果需与 published 区分。`fullA_v2` 的历史结果仍应视为带缺陷，不能作为晋升依据。
- 已知边界不变：无全A早盘/分钟/盘口；公告仅时点；成本/执行简化；静态行业；20日标签重叠；2023–2026 已观察。

## 4. 交付

- 修复面板：`data_lake/factors/fullA_repair_v1/`（本地，不入 Git）。
- 审计：`reports/all_factor_audit_repair_v1.json`、`all_factor_audit_repair_ic.csv`、`all_factor_audit_repair_ic_series.csv`。
- v6/ML：`reports/fullA_repair_v6*`、`reports/fullA_repair_ml_selection*`。
- 报告：`docs/fullA复权修复与基线重跑.md`；因子库/ML 页面加修复提示与链接；注册表仅增加修复审计引用/数据质量说明，不改变 allowed/白名单。
- 测试：修复面板构造与差异范围、fwd_1/fwd_20 异常下降、非替换列一致性、审计/v6/ML 修复输出 schema 与关键口径；全量测试、`check_research.py`、`standard verify`、站点重建。
- 代码应可复跑：新增 `quantlab/pipeline/fullA_repair.py` 与 `scripts/fullA_repair_study.py`（或等价模块），所有阶段不覆盖已发布基线。

> 预注册后不得因修复结果改规则；若发现修复范围遗漏（例如其他字段也依赖 tr），必须记录为偏离并在结果中同时报告“未修复”版本，不静默扩展。
