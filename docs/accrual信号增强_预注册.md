# accruals 信号增强 v1：TTM、年度、每股与收入口径（预注册）

日期：2027-01-02 · 分支：`research/accruals-enhance` · 状态：**在增强/组合回测之前写入**
定位：围绕当前新因子中唯一 A 级 `accruals` 做构造增强；不是再加新因子簇，也不改 v6/691/50。**同一样本内探索；Cycle 2 的 A10_high 已失败（−0.79pp），本轮只检验更稳的应计口径能否提高信号质量与 v6 转化。**

## 1. 背景

- 现有 `accruals`：`(net_profit − ocf_cum)/total_assets`，YTD 累计、业绩快照净利润、同一报告期；A 级（IC −0.0184、t −2.48；G2a t −2.52、G2b t −2.41；与 691 最大月均相关 0.470）。
- 已知问题：① YTD 累计不是年度/TTM；② 只用当前总资产，不是平均总资产；③ 现金流 `ocf_cum` 的公告日很多是重述日，严格公告日+1 会让应计在时间上偏晚；④ 银行/金融总资产分母可能压低应计；⑤ 原始 accruals 与 `ocf_to_eps`/`ocf_yield` 有重叠。
- 本轮四类增强都围绕同一个会计机制（利润与现金的差），不做行业中性化/权重优化，不偷换成新因子。

## 2. 四个预注册增强信号

数据：既有 `pit_fill_v1` 的 `fundamentals_pit`、`balance_pit`、`cashflow_pit`；PIT 规则不变：`effective_date=notice_date+1自然日`；每期只用 `effective_date<=t` 的报告；不补造、不使用未来报告；无负向 shift。

| 名称 | 公式 | 预期 | 作用 |
|---|---|---:|---|
| `accruals_ttm` | 最近 4 个连续季度的单季净利润之和 − 单季经营现金流之和，除以最新总资产；单季值由 YTD 差分得到（Q1=YTD，Q2=YTD_Q2−YTD_Q1，Q3=YTD_Q3−YTD_Q2，Q4=YTD_Q4−YTD_Q3）；4 个季度均须 `effective<=t` | − | 把 12 个月应计而非 YTD 作为主信号，降低季节性 |
| `accruals_annual` | 最近年度报告（report_date=12-31）的 YTD 净利润 − YTD 经营现金流，除以（当前总资产+上年同期总资产）/2；两期总资产与年报均须 `effective<=t` | − | 最接近 Sloan 年度总资产应计；平均总资产分母 |
| `accruals_ps` | `(eps − ocf_ps)/bps`；同一业绩快照报告；`bps>0`；只用 `fundamentals_pit`（其公告日通常比现金流表更及时） | − | 每股口径的应计/账面价值；规避现金流表公告日滞后和总资产规模差异 |
| `accruals_sales` | `(net_profit − ocf_cum)/revenue`；同一报告期；`revenue>0` | − | 收入分母版本；检验总资产分母是否被银行/金融结构扭曲 |

说明：`accruals_ttm` 与 `accruals_annual` 的 PIT 生效日取所有组成报告/报表的较晚者；`accruals_ps` 用 yjbb 的 `eps`/`ocf_ps`/`bps`，是“每股应计/账面”的代理，不是 Sloan 总资产应计；`accruals_sales` 收入分母不是标准 Sloan，但作为稳健性口径。

## 3. 因子审计与组合检验

- 因子审计：4 个增强信号各自对 691 因子做覆盖、IC/t/q/区块、G2a（既有32+规模）、G2b（+前30增量）、novelty；BH 只在 4 个内；评级同前，A=G1+方向确认+G2a+G2b+novelty。**不把原 accruals A 直接继承给增强版本。**
- 组合：只对当前最强的 v6 月度 high（25.14% 日线基准）做 10% tilt；4 个账户：`TTM10_high`、`Annual10_high`、`PS10_high`、`Sales10_high`；主比较 `TTM10_high` vs v6_monthly_high，次要 `Annual10_high`；`PS10_high`/`Sales10_high` 为敏感性。w=0 必须复现 v6 全部 48 月 picks/权重/收益；不调权重；不追加 w=20% 或 balanced（避免事后挑）。
- 新增 trials=4；保守 DSR=134（此前 130+4）；按 4/134 报告；不新增策略评级、不改 50 策略表；不晋升；无 P4/分钟。
- 判定：净年化 > v6 且 Sharpe > v6 才算主/次比较通过；若失败，如实保留；若通过，也只是同一样本探索，需 2027 OOS/独立复现/分钟 P4。

## 4. 边界与交付

- 仍然是 A 股 2020–2026 样本内；2023–2026 已被多轮观察；不宣称干净 OOS；不因结果改公式/方向/控制集/权重。
- 现金流公告日可能含重述；TTM/Annual 会因此延迟生效；`accruals_ps` 是替代口径，不是严格 Sloan；收入分母对银行不具经济含义；这些限制都披露。
- 交付：`quantlab/pipeline/accrual_enhance.py`、`docs/accrual信号增强_v1.md`、`reports/accrual_enhance_study.json`、`accrual_enhance_audit.csv`、`accrual_enhance_monthly_ic.csv`、`accrual_enhance_portfolio_study.json`、`accrual_enhance_portfolio_results.csv`、`_picks.csv`、`_trades.csv`；注册表/评估标准/页面/README/测试；PR。

> 本轮只回答“accrual 的构造能不能增强”；不回答“accrual 是否已被证明可交易”。最强簇仍是 v6，若增强失败不改变该结论。
