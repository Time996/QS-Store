# 论文驱动的结构条件 TCN v1（市场 regime FiLM）试点

> “试一下”的结果：**FiLM regime 条件版相对 v2 只有很小收益/IR提升，但MDD明显变差、验证更差，不能算通过**。没有用用户因子/Alpha183，审计安全。

## 论文依据

- Regime：Moreira & Muir (2017) volatility-managed portfolios；Moskowitz, Ooi & Pedersen (2012) time-series momentum；Hamilton (1989) 状态
- 架构：TCN（Bai, Kolter & Koltun 2018）+ FiLM（Perez et al. 2018）
- 特征：仅 v2 的23自建股票因子+7市场通道（无用户因子、无GQ、无Alpha183）
- 标签/组合：20日超额、top20% loss、动态高流动500→top30、buffer45、行业≤30%、T+1、7.5/12.5bp；3 seeds 42–44；2023验证、2024–2026 OOS

## Regime定义（PIT，t收盘已知）

- `vol_high`：HS300 20日已实现波动 > **训练期(≤2022-12-31)中位数**（0.173）
- `trend_down`：HS300 close ≤ MA200
- 4状态：低波上行/低波下行/高波上行/高波下行
- 训练月数分布 [7,11,9,9]；OOS月数 [16,7,8,3]（高波下行OOS仅3个月，样本薄）

## 结果

| 指标 | v2 3seed（基准） | **FiLM regime TCN** |
|---|---:|---:|
| 2023验证 | −10.62% | **−14.43%** |
| OOS 2024–2026 | +86.59% | **+89.13%** |
| 月均净 | +2.25% | +2.29% |
| 月均超额HS | +1.34% | +1.38% |
| IR | 0.73 | **0.87** |
| t | 1.23 | 1.47 |
| Sharpe | 0.78 | 0.80 |
| MDD | **−10.72%** | **−18.36%** |
| 月换手 | 109% | 136% |
| 成本 | 3.69% | 4.62% |

- FiLM OOS top2：2024-08 +48.6%、2024-01 +18.5%；收益集中。
- 验证2023更差（−14.43% vs −10.62%），MDD几乎翻倍，换手/成本更高。
- **结论：当前FiLM市场regime条件不算有效增强；只提升一点IR，代价是更差验证/回撤/换手。**

## 判断

- “市场regime条件”这件事有论文依据，但这一版**没有通过**：月频36个训练截面，4个regime切分后每格样本很小；FiLM能过拟合。
- 下一步若继续：
  1. **B1 multi-task TCN**（5/20/60）作为同架构基线，先确认多任务是否有用；
  2. 至少用**HMM filtered状态**而非规则4格；减少regime数（如2个：高/低波）；
  3. **stock结构FiLM**（paper因子定义的value/quality cluster）需在训练集拟合；不能拍脑袋；
  4. 必须5seed+walk-forward；当前只有3seed、单次OOS。
- 当前：**v2仍是最佳基准；结构条件TCN试点未改善**。

文件：`report.json`；代码 `quantlab/deep/tcn_structure_v1.py`。研究记录，不构成投资建议。
