# Rank 风格指标 · 文献笔记（检索于 2026-12）

> 目的：为 `rank_indicators.md` 的扩编找学术依据；区分“直接rank方法”“rank/排序损失”“经典rank风格指标”与“过拟合警告”。

## 1. 直接比较/使用 rank-based 模型

| 文献 | 与本框架的关系 |
|---|---|
| **Molinaro (2025), *The Cross-Section of Stock Returns: Rank-Based, Linear, and Non-Linear Models*, SSRN** — Russell 1000，40+特征，比较 rank-based（model-free）、线性、非线性模型和long-only因子组合 | 最直接：rank-based 特征/组合与线性/机器学习在同一样本比较；说明rank并非只是预处理，本身就是一种模型假设。[DOI](https://doi.org/10.2139/ssrn.5402583) |
| **Feng, He, Polson & Xu (2023/2024), *Deep Learning in Characteristics-Sorted Factor Models*, JFQA** — 传统特征排序/分组（sorting）是非线性建模，用深度网络泛化完整机制；含 rank-weighted portfolios（Frazzini-Pedersen式） | 支持“特征分组/排序→风险因子”作为非线性结构；适合我们的 rank 风格组合 + DL 因子模型。[Cambridge](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/abs/deep-learning-in-characteristicssorted-factor-models/DD410814792E49E271957E8C87C1D763) |
| **Chen, Chou, Ko & Rhee (2021), *Non-parametric momentum based on ranks and signs*, Journal of Empirical Finance 60, 94–109** — 用日收益的 rank 和 sign 构造动量，减少极端值影响 | 直接支持 `rank_mom`、`sign_mom`、`rank变化/rank动量` 指标；可加入我们的趋势/动量 rank 库。[ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0927539820300852) |
| **Frazzini & Pedersen (2014), *Betting Against Beta*, JFE 111(1), 1–25** — BAB使用 rank-weighted portfolio construction（按beta rank相对中位数的偏离赋权） | rank加权是常见组合构造法；但见下方 Novy-Marx & Velikov 的批评，不能盲目用。[JFE](https://doi.org/10.1016/j.jfineco.2013.10.005) |

## 2. 排序学习 / rank-based loss（对应“学习目标”）

| 文献 | 与本框架的关系 |
|---|---|
| **Poh, Lim, Zohren & Roberts (2020), *Building Cross-Sectional Systematic Strategies By Learning to Rank*, arXiv:2012.07149** — 将横截面选股作为 learning-to-rank；用21日之后收益训练；比较pointwise/pairwise/listwise | 直接对应我们的“排序→组合”；可参考其rank loss与评价；也提示rank loss不等于组合收益，仍需组合层损失。[arXiv](https://arxiv.org/abs/2012.07149) |
| **Feng, He, Wang, Luo, Liu & Chua (2019), *Temporal Relational Ranking for Stock Prediction*, ACM TOIS 37(2), Article 27** — RSR：时序关系+股票排序，使用ranking loss | 说明“排序目标+时序关系网络”可行；对应我们的横截面排序与TCN/attention。[DOI](https://doi.org/10.1145/3309547) |
| **Kwiatkowski & Chudziak (2025), *On Evaluating Loss Functions for Stock Ranking: An Empirical Analysis With Transformer Model*, arXiv:2510.14156 / ACM** — 在Transformer上比较pointwise/pairwise/listwise等排序损失 | 预印本；对“用何种rank损失”有直接参考，但尚未经过时间检验，作为方法参考而非结论。[arXiv](https://arxiv.org/abs/2510.14156) |
| **Cao, Qin, Liu, Tsai & Li (2007), *Learning to Rank: From Pairwise Approach to Listwise Approach*, ICML** — ListNet；listwise概率分布损失 | 排序损失的经典起点；我们的RankIC/soft-top-k组合损失可以与之对照。 |

## 3. 经典 rank/分位风格指标（扩编指标的依据）

| 指标 | 来源 | 说明 |
|---|---|---|
| 52周高点距离 `high_250_gap` | **George & Hwang (2004), *The 52-Week High and Momentum Investing*, JF 59(5)** | 距52周高点越近，未来收益越强；可直接rank化 |
| MAX/彩票 `max_ret_20` | **Bali, Cakici & Whitelaw (2011), *Maxing Out: Stocks as Lotteries and the Cross-Section of Expected Returns*, JFE 99(2)** | 过去最大单日收益高→未来低；适合做负向rank |
| 低波/特质波动 | **Ang, Hodrick, Xing & Zhang (2006), *The Cross-Section of Volatility and Expected Returns*, JF 61(1)** | 低波动/低特质波动 rank |
| 非流动性 `amihud_20` | **Amihud (2002), *Illiquidity and Stock Returns*, JFM 5(1)** | 非流动性溢价；需与小微盘剥离 |
| 应计/盈利质量 `accruals` | **Sloan (1996), *Do Stock Prices Fully Reflect Information in Accruals and Cash Flows...*, The Accounting Review** | 高应计→未来低；质量rank |
| 质量 `quality_composite` | **Asness, Frazzini & Pedersen (2019), *Quality Minus Junk*, Review of Accounting Studies 24** | 盈利/成长/安全/分红多维质量 |
| 价值/规模/动量/反转 | Fama-French (1992/1993), Jegadeesh & Titman (1993), Jegadeesh (1990) | rank组合的经典基础 |
| 极端收益与微盘 | **Bessembinder (2018), *Do Stocks Outperform Treasury Bills?*, JFE 129(3)** | 收益高度集中/极端值；警示用“极端超额”证明策略正确 |

## 4. 必须读的批评（防踩坑）

- **Novy-Marx & Velikov (2022), *Betting Against Betting Against Beta*, JFE** — 专门批评rank-weighted portfolio等“非标准方法”：rank weighting会放大极端值、换手/成本高、结果对构造敏感。→ 我们做rank加权时要同时跑**市值加权/等权/rank加权**三种，并扣成本。
- **Feng, Giglio & Xiu (2020), *Taming the Factor Zoo*, Journal of Finance 75(3)** — 从大量候选中选因子有多重检验问题；expanded rank库不能按IC/回测挑最好的上。
- **Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*** 及 **Bailey et al., *The Probability of Backtest Overfitting*** — 多试验/多风格选择后的Sharpe要打折；OOS只评一次。
- **Molinaro (2025)是SSRN工作论文/slides，Kwiatkowski (2025)是预印本**：可作方法参考，不能当定论。

## 5. 对框架的直接落地

1. Rank特征库扩编（`rank_indicators.md` ~60个）全按截面 percentile rank → 行业内rank/规模组内rank/历史分位；
2. 增加 **rank动量**（过去5/20/60日 rank 变化）、**sign动量**（正收益天数占比）、**double-sort**（value within growth、low-vol within small）与 **rank-weighted组合** 对照；
3. 排序损失：ListNet/softmax/listwise 与 soft-top-k组合损失做A/B；最终仍以**扣成本组合净回报/IR**为准；
4. 质量/价值/低波/52周高点/MAX/应计这些“rank指标”的原始经济含义都有经典文献；但**rank变换本身不创造alpha**，必须做中性化、去微盘、成本与OOS检验。
