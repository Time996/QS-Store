# 端到端 walk-forward 线性 alpha + Barra-lite 风险 + 约束优化 + 成本重放 v1（修复后）

> 目标：吸收 Qlib（数据→模型→回测）、Alphalens（因子评价）、Riskfolio/skfolio（约束优化）、vectorbt/RQAlpha（回测/执行）思路进 canonical 流程。  
> **结论：流程已跑通且优化器100%成功，但策略仍失败；2024–2026已污染，不是OOS。**

## 流程（v1修复版）

- 数据：**fullA_v2**（TTM修复）；无用户因子/Alpha183
- **新增历史自由流通市值**：`volume/(turn/100)*close`，`fullA_v2/float_mcap.parquet`（8,045,646行）；风险模型size改用 `log(float_mcap)`，不再用amount代理
- 特征：16个论文因子（EP/BP、ROE/毛利、OCF、1M反转、低波、range、turnover、52周高、12-1动量、RSI、Amihud、amount_ratio、ret60、close_pos）
- 预处理：每日横截面 winsorize 1/99 → 行业 demean → zscore；目标 `_y`=每日demean fwd_20
- Alpha：每月扩展窗口 **Ridge λ=30**；46个测试月（2023–2026-10）；无特征选择
- 风险：每月 `fit_risk_model(as_of)`，只用之前36月；Barra-lite：6风格（size=log float_mcap）、行业、cov对角收缩0.3、特质方差
- 组合：top60 amount宇宙；**可行初始点/可行投影 + SLSQP**；single≤5%、industry≤25%、one-way turnover≤20%、risk_aversion=1、cost_aversion=0.002
- 成本：买7.5bp/卖12.5bp；无冲击/容量；收益用fwd_20（T+1近似）
- 修复前：**SLSQP成功率39.1%、46月1020秒**；修复后：**成功率100%、355秒**

## 结果（修复后）

| 期间 | 月份 | 策略净 | HS300 | 月均超额 | IR | t | MDD | 换手 | 成本 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023（验证） | 12 | **−35.80%** | −22.65% | −1.49% | −1.54 | −1.54 | −33.29% | 46.5% | 0.46% |
| 2024–2026（**已污染**） | 34 | +13.88% | +27.96% | −0.03% | −0.02 | −0.04 | −37.64% | 46.1% | 1.32% |
| 全部 | 46 | −26.89% | −1.02% | −0.41% | −0.28 | −0.55 | −37.64% | 46.2% | 1.79% |

- **SLSQP成功率 100%**（修复前39.1%）；运行355秒（修复前1020秒）
- EW top30 alpha gross：−21.37%；策略仍没跑赢等权
- 修复后策略反而更差（−22.76%→−26.89%）：说明**优化器求解失败不是唯一问题；alpha本身弱/风险模型不准**
- **结论：基础设施通过；策略v1失败；2024–2026不能当OOS。**

## 本次补齐/仍缺

**已补**：可行初始点+行业/换手投影→优化器100%成功；历史自由流通市值代理→size因子；数据质量门禁 `data-quality`（fullA_v2通过、无覆盖断崖、TTM fixed）。

**仍缺**：
1. 历史自由流通市值来自turn反推（代理，需核对）；PIT行业、beta、退市/ST/涨跌停/停牌/股息/应计/资产增速/SUE仍缺；
2. 优化器仍是SLSQP（虽可行100%），未换cvxpy/skfolio/Riskfolio-Lib凸优化；
3. 真实执行：fwd_20+线性成本，无冲击/容量/涨跌停/停牌；
4. alpha弱：16因子Ridge λ固定、无特征选择/IC不稳；2023验证−35.80%；
5. 干净OOS/新2027数据未做；2024–2026只能post-hoc。

文件：`reports/walkforward_linear_riskopt_v1.json`、`reports/walkforward_linear_riskopt_trades.csv`、`reports/data_quality_gate.json`；代码 `quantlab/alpha/linear.py`、`quantlab/pipeline/walkforward_linear.py`、`quantlab/portfolio/optimizer.py`、`quantlab/data/float_mcap.py`。
