# fullA 复权修复与基线重跑（2027-01-02）

预注册：[fullA复权修复与基线重跑_预注册.md](fullA复权修复与基线重跑_预注册.md)
分支：`research/fullA-repair-baseline` · 定位：**数据缺陷修复 + 同一试验的敏感性重跑；不是新策略搜索，不改 v6、不进白名单、不宣称干净 OOS**

## 0. 结论摘要

1. **缺陷真实，但修复后原有结论没有翻转。** 仅修正 `fullA_v2` 缺失 `pctChg` 的复权（缺失收益=0），构建 `fullA_repair_v1`：行/键/38 个非替换列完全一致；`fwd_1<−50%` 全样本 12,246→89 行（剩余 89 行全部是 ineligible 的标的真实次日极端变动），eligible 月末 `fwd_1<−50%` 由 123→0。
2. **v6 修复后小幅上修：** quarterly_high 年化 **25.07%**（原 24.82%，**+0.25pp**）、quarterly_balanced **23.30%**（原 22.97%，**+0.33pp**）；月度档修复更明显（high 23.80%→25.14%、balanced 17.42%→19.04%）。quarterly 两档的 top30 选股名单与权重逐季不变，2023Q2 的 `sh.601916` 错误 −100% 日修复是 2023 年回报改善的主要来源（quarterly high 2023 18.07%→19.03%；balanced 18.17%→19.44%）。
3. **ML v1/v2/v3 修复后仍全部低于 v6。** 修复后 quarterly_high v6 25.07%；ML 高年化档：v1 fusion 15.04%、GBDT 16.38%；v2 fusion 13.96%、GBDT 15.97%；v3 fusion 14.86%、GBDT 18.76%。修复后 v3 fusion 比修复前 10.47% 改善 4.39pp，v3 GBDT/MLP 也从 18.74%/−2.87% 升至 18.76%/8.40%，但 8 个策略在 v1/v2/v3 三轮中仍全部低于同口径 v6；预注册主比较 v1 −10.03pp、v2 −11.11pp、v3 −10.21pp。修复没有把 ML 变成可晋升策略。
4. **691 因子审计几乎不变：** 候选 613→**612**（仅 `PV_volume_change_5` 掉出）；来源候选数仅用户因子 89→88，其余不变；增量 IC 最强仍是 `gap_open_20` +0.0196、`OPEN0` +0.0185、`VWAP0` +0.0184。既有 32 因子中 `ret_250` 全期 IC 由 −0.0493 变为 −0.0551，`ret_120` −0.0533→−0.0562，其余变化很小；审计结论“候选规则过宽、独立增量 alpha 有限”不变。
5. **不晋升、不改 v6、白名单仍为空；** 修复后数字更适合作为后续研究基线，但是否将 `fullA_repair_v1` 升为新的标准数据版本应由独立评审决定。已发布 fullA_v2 结果保留为带缺陷的历史基线，不能作为晋升依据；2027 数据仍保留，2023–2026 无干净 OOS。

## 1. 修复范围与验证

- 来源：`data_lake/factors/fullA_v2/factor_panel.parquet`；输出：`data_lake/factors/fullA_repair_v1/factor_panel.parquet`（本地大文件，不入 Git）；`float_mcap.parquet` 原样复制。
- 仅替换 10 列：`ret_1/5/20/60/120/250`、`fwd_1/fwd_5/fwd_20/fwd_t1`，由 `tr_corr = exp(sum(ln(greatest(1+coalesce(pctChg,0)/100,1e-6))))` 计算；其余 38 列原样保留，`pctChg` 列中的 NULL 保留。
- 校验（`data_lake/factors/fullA_repair_v1/manifest.json`）：

| 检查项 | 结果 |
|---|---|
| 行数/代码/日期 | 9,012,385 / 5,470 / 1,941，与 fullA_v2 一致 |
| `(date,code)` 重复 | 0 |
| 38 个非替换列哈希 | 0 个不一致 |
| 实质变化行（容差 1e-9） | 336,944 行 |
| 变化行中落在 250 日前/20 日后 NULL 窗口 | 336,676 |
| 窗口外变化 | 268 行；**全部**是源面板 NaN→修复后有限值（历史连续 NULL 使 tr 下溢/NaN，如 `sz.000670`），无法解释 0 行 |
| 全样本 `fwd_1<−50%` | 12,246 → 89（89 行均 pctChg=NULL 当日/次日真实极端变动，且 ineligible） |
| 全样本 `fwd_20<−50%` | 47,863 → 6,525 |
| eligible 月末 `fwd_1<−50%`（399,684 行） | 123 → 0 |
| eligible 月末 `fwd_20<−50%` | 1,148 → 108 |
| 审计样本 `ret_250<−50%` | 14,932 → 6,351（剩余为真实大幅回撤/极端值，未逐条剔除） |
| 审计样本 `ret_20<−50%` | 815 → 80 |

- 修复后仍存在极端值（例如审计样本 `ret_250<−50%` 6,351 行、全样本 `fwd_1<−50%` 89 行）；它们不是本次 NULL 复权缺陷造成的，但可能是数据错误、退市/重组或真实暴跌，后续若要用于选股应单独做极端值/异常行情审计，不能直接当干净收益。
- 最小修复边界：不重算财务数据、不改行业/universe/32 因子定义/v6 规则；`vol_*`、`rsi` 等仍保留 `count(pctChg)` 缺失语义。

## 2. v6 修复前后（同一因子引擎、构造、成本、DSR 70 trials）

| 变体 | 修复前年化 | 修复后年化 | Δ | 修复前 Sharpe | 修复后 Sharpe |
|---|---:|---:|---:|---:|---:|
| monthly_high | 23.80% | 25.14% | +1.34pp | 1.34 | 1.37 |
| **quarterly_high** | **24.82%** | **25.07%** | **+0.25pp** | 1.77 | 1.78 |
| semi_annual_high | 23.38% | 23.58% | +0.20pp | 1.14 | 1.14 |
| annual_high | 24.51% | 25.20% | +0.69pp | 1.61 | 1.56 |
| two_year_high | 20.20% | 21.06% | +0.86pp | 0.97 | 0.92 |
| monthly_balanced | 17.42% | 19.04% | +1.62pp | 1.06 | 1.09 |
| **quarterly_balanced** | **22.97%** | **23.30%** | **+0.33pp** | 1.44 | 1.47 |
| semi_annual_balanced | 22.87% | 22.87% | 0.00pp | 1.07 | 1.07 |
| annual_balanced | 20.41% | 21.99% | +1.58pp | 1.80 | 1.55 |
| two_year_balanced | 16.04% | 17.26% | +1.22pp | 0.69 | 0.67 |

- quarterly_high：月度路径回撤 −6.06% 不变，换手 1.040、总成本 1.64% 不变；2023 年 18.07%→19.03%，2024–2026 不变。
- quarterly_balanced：月度路径回撤 −5.94% 不变；2023 年 18.17%→19.44%，2024–2026 不变。
- quarterly_high/balanced 的逐季 top30 名单与权重完全一致；因子集合/符号相同，只是部分因子顺序不同（同集合）；quarterly high/balanced 的因子选择没有因修复而改变。
- v6 的集中度风险、2024 主导、DSR=0（70 trials）、无干净 OOS 等边界不变；修复只改变收益/标签数值，不构成新 alpha。
- 输出：`reports/fullA_repair_v6.json`、`fullA_repair_v6_trades.csv`、`fullA_repair_v6_selections.csv`；已发布 `composite_enhance_v6.*` 未覆盖；`comparison_to_v5` 置空（v5 未修复，不作同口径比较）。

## 3. ML v1 / v2 / v3 修复后（主看 fusion_high）

**修复后 v6 基准（同修复面板）：high 25.07%、balanced 23.30%。**

| 高年化档 | 修复前 | 修复后 | 修复后 Sharpe | 修复后月度路径回撤 | DSR(8) |
|---|---:|---:|---:|---:|---:|
| v6 high | 24.82% | **25.07%** | 1.78 | −6.06% | 0.039 |
| v1 fusion | 14.46% | 15.04% | 0.83 | −16.96% | 0.000 |
| v1 GBDT | 18.90% | 16.38% | 0.99 | −19.01% | 0.000 |
| v1 Ridge | 13.27% | 14.36% | 0.80 | −15.71% | 0.000 |
| v1 MLP | 4.57% | 6.39% | 0.34 | −15.48% | 0.000 |
| v2 fusion | 12.60% | 13.96% | 0.72 | −12.55% | 0.000 |
| v2 GBDT | 9.20% | 15.97% | 0.92 | −12.89% | 0.000 |
| v2 Ridge | 10.77% | 10.04% | 0.54 | −18.56% | 0.000 |
| v2 MLP | −3.59% | 4.56% | 0.27 | −16.74% | 0.000 |
| v3 fusion（预注册主比较） | 10.47% | 14.86% | 0.88 | −14.20% | 0.000 |
| v3 GBDT | 18.74% | 18.76% | 1.18 | −9.57% | 0.000 |
| v3 Ridge | 12.02% | 13.23% | 0.74 | −18.51% | 0.000 |
| v3 MLP | −2.87% | 8.40% | 0.55 | −14.14% | 0.000 |

- 均衡档修复后：v6 23.30%；v1 fusion/GBDT 10.30%/9.25%；v2 fusion/GBDT 9.38%/8.80%；v3 fusion 11.50%、GBDT 20.15%、Ridge 10.72%、MLP 7.49%；全部低于 v6。
- 修复后预注册主比较（fusion_high vs v6_high）：v1 季均净收益 −2.04pp、胜率 25%、区块 p=0.003；v2 −2.22pp、胜率 37.5%、p=0.008；v3 −2.13pp、胜率 31.2%、区块 p=0.014。
- 修复后月度 IC：v1 Ridge 0.0844 / GBDT 0.0957 / MLP 0.0300 / 融合 0.0827；v2 Ridge 0.1037 / GBDT 0.0849 / MLP 0.0510 / 融合 0.0971；v3 Ridge 0.0765 / GBDT 0.0732 / MLP 0.0461 / 融合 0.0762。
- **结论不变：** 不论修复前还是修复后，8 个 ML 策略全部低于同档 v6；修复后 v2 GBDT 从 9.20% 回升至 15.97%、MLP 从 −3.59% 回升至 4.56%，但 v1 GBDT 从 18.90% 降至 16.38%，v3 主比较仍未改善；没有一轮 ML 达到晋升标准。DSR 仍与原研究相同 trial 计数（v1 78、v2 86、v3 94）为敏感性重算，不新增模型搜索。

## 4. 691 因子审计修复（2020-01～2026-11，351,223 行）

- 候选规则完全相同：覆盖≥80%、|全期均值 IC|≥0.01、BH q≤0.10、两子期同号。
- 修复后候选 **612/691**（新导入 588）；修复前 613（新导入 589）。仅 `PV_volume_change_5` 从候选变为非候选；来源候选数：既有 24、Alpha158 122、公告 0、Alpha360 360、用户 88、Alpha101 12、派生 6。
- 增量 IC 最强（修复后）：`gap_open_20` +0.0196（t=5.29）、`OPEN0` +0.0185、`VWAP0` +0.0184、`PV_open_gap_1`/`Alpha15` +0.0180、`Alpha42` +0.0177、`wq006` +0.0169、`SUMP20`/`SUMD20` +0.0165、`Alpha136` +0.0155；与修复前结论一致。
- 既有 32 因子中受复权修复影响最大的 IC：`ret_250` −0.0493→−0.0551、`ret_120` −0.0533→−0.0562、`ret_60` −0.0649→−0.0663；`ret_5`、`ret_20` 变化较小；其余因子主要随 `fwd_20` 标签修正小幅变化，无方向性翻转。
- 修复后审计样本极端值计数：`ret_250<−50%` 6,351 行（修复前 14,932）、`ret_20<−50%` 80 行（修复前 815）、涉及 1,873 只（修复前 2,331）；`ret_250` 的 6,351 行仍需作为极端值单独审查，不宣称已完全干净。
- 说明：修复后审计的 `source` 列仍沿用原命名（existing_fullA_v2 等）；本报告与 JSON `repair` 字段明确区分修复面板。输出：`reports/all_factor_audit_repair_v1.json`、`all_factor_audit_repair_ic.csv`、`all_factor_audit_repair_ic_series.csv`。

## 5. 预注册遵守与边界

- **未改规则**：v6 的因子引擎、构造、成本、DSR trial 数全部不变；ML v1/v2/v3 的模型、特征规则、折叠、成本、选强规则全部不变；审计候选规则不变；没有因修复结果调参或加因子。
- **未覆盖已发布文件**：fullA_v2、composite_enhance_v6.*、ml_selection*.* 原文件均未覆盖；修复输出全部用 `fullA_repair_*` / `*_repair_*` 命名，便于对照。
- **偏离/解释记录**：
  1. 预注册要求变化行落在 NULL 影响窗口；实际有 268 行在窗口外，经核查全部为历史连续 NULL 使源 fullA_v2 的 tr 下溢/NaN、修复后恢复有限值（如 `sz.000670`）；0 行无法解释。已写入 manifest 与报告。
  2. 修复后全样本仍有 89 行 `fwd_1<−50%`、eligible 月末仍有 108 行 `fwd_20<−50%`、6,351 行 `ret_250<−50%`；它们不是 NULL 复权造成的，未在本轮强行截断或删除。
  3. 预注册的 691 因子审计在修复面板上重跑；`PV_volume_change_5` 掉出候选是修复标签后的真实变化，不是规则调整。
- **边界不变**：无全 A 早盘/分钟/盘口/逐笔；公告仅时点/次数/滞后；静态行业；top250 代理池；无盘中执行/涨跌停/停牌/整手/最低佣金/冲击/容量/税费；2023–2026 已反复观察、无干净 OOS，2027 保留。
- **不晋升、不改 v6、白名单仍为空**；本修复报告不改变注册表 `allowed_in_new_research=false` 与 whitelist active=[]。

## 6. 交付与复现

```powershell
cd E:\变现\系统量化研究平台
$env:PYTHONPATH='E:\变现\系统量化研究平台'
# 修复面板（约 4 分钟；验证+manifest）
python -X utf8 -m quantlab.pipeline.fullA_repair
# 修复审计（约 6 分钟）
python -X utf8 -m quantlab.pipeline.fullA_repair_study --stage audit
# 修复 v6 / ML v1 / v2 / v3（各约 1/10/12/10 分钟）
python -X utf8 -m quantlab.pipeline.fullA_repair_study --stage v6
python -X utf8 -m quantlab.pipeline.fullA_repair_study --stage ml1
python -X utf8 -m quantlab.pipeline.fullA_repair_study --stage ml2
python -X utf8 -m quantlab.pipeline.fullA_repair_study --stage ml3
# 页面、注册表、验收
python -X utf8 -m quantlab.standard registry
python -X utf8 -m quantlab.standard site
```

- 预注册：[fullA复权修复与基线重跑_预注册.md](fullA复权修复与基线重跑_预注册.md)
- 修复面板：`data_lake/factors/fullA_repair_v1/`（本地，不入 Git；`manifest.json`、`factor_panel.parquet`、`float_mcap.parquet`）
- 修复审计：[all_factor_audit_repair_v1.json](../reports/all_factor_audit_repair_v1.json)、[IC](../reports/all_factor_audit_repair_ic.csv)、[逐月IC](../reports/all_factor_audit_repair_ic_series.csv)
- 修复 v6：[fullA_repair_v6.json](../reports/fullA_repair_v6.json)、[trades](../reports/fullA_repair_v6_trades.csv)、[selections](../reports/fullA_repair_v6_selections.csv)
- 修复 ML：[v1](../reports/fullA_repair_ml_selection_study.json)、[v2](../reports/fullA_repair_ml_selection_ext_study.json)、[v3](../reports/fullA_repair_ml_selection_all_study.json)（含对应 predictions/picks/trades/monthly_ic）
- 代码：`quantlab/pipeline/fullA_repair.py`、`fullA_repair_study.py`；测试 `tests/test_fullA_repair.py`
- 页面：[因子库](../reports/factors.html)、[ML 选股](../reports/ml.html) 已加修复敏感性提示；`README`、当前研究结论、v6/ML 报告与数据刷新文档同步链接。

> 修复后数字与修复前数字同时保留；后续任何晋升/白名单讨论应先决定是否以 `fullA_repair_v1` 为新的研究基线，并在 2027 上做真正前瞻检验。
