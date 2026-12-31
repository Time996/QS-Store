# 因子体检：现有证据先过关，再谈新增

生成方式：`python -X utf8 -m quantlab.factorlab.health`。输入是已发布的 `factors.csv` 与 `factor_years.csv`，不重新生成因子值。

## 结论

- 检验记录：**74** 行，**37** 个因子，期限 [5, 20]。
- 通过全部经济/稳定性/覆盖门槛的候选：**0** 个（无）；观察名单 3 行。
- 高 IC 不等于高分组有收益；判断以高分组、同市值调整、稳定性和近期同时通过为准。

## 分期限汇总

| 期限 | 记录 | IC校正显著 | 高分组校正显著 | 同市值校正显著 | 候选 | 冗余簇 |
|---|---:|---:|---:|---:|---:|---:|
| 5日 | 37 | 21 | 1 | 0 | 0 | 3 |
| 20日 | 37 | 17 | 0 | 0 | 0 | 1 |

## 高分组最强的因子（按20日/5日）

### 20日高分组

| factor | family | ic | high | size_adj | high_adjusted_p | size_adj_adjusted_p | years_positive | recent | status | cluster |
|---|---|---|---|---|---|---|---|---|---|---|
| money | price_volume | 0.0848 | 0.0077 | 0.0056 | 0.0542 | 0.109 | 6 | 0.0096 | watch | 1 |
| illiquidity | price_volume | 0.0369 | 0.006 | 0.0032 | 0.194 | 0.6422 | 6 | 0.0096 | weak | 1 |
| daytime | price_volume | 0.0808 | 0.0043 | 0.004 | 0.5154 | 0.3958 | 7 | 0.0052 | weak | 1 |
| trend20 | price_volume | 0.071 | 0.0032 | 0.0027 | 0.7786 | 0.7908 | 6 | 0.0032 | weak | 1 |
| downside_share | price_volume | 0.0778 | 0.0032 | 0.0037 | 0.7814 | 0.4622 | 5 | 0.0046 | weak | 1 |
| bp | valuation | 0.0749 | 0.0031 | 0.0041 | 0.4862 | 0.2414 | 5 | -0.0004 | weak | 1 |
| dry | price_volume | 0.0451 | 0.0024 | 0.0017 | 0.9508 | 0.9854 | 4 | 0.0013 | weak | 1 |
| pullback | price_volume | 0.0632 | 0.0023 | 0.0019 | 0.9622 | 0.9618 | 4 | 0.0017 | weak | 1 |
| low_max | price_volume | 0.0839 | 0.002 | 0.003 | 0.98 | 0.6854 | 5 | -0.0001 | weak | 1 |
| volume_jump | price_volume | 0.0419 | 0.0018 | 0.0012 | 0.9928 | 0.9994 | 5 | 0.0017 | weak | 1 |

### 5日高分组

| factor | family | ic | high | size_adj | high_adjusted_p | size_adj_adjusted_p | years_positive | recent | status | cluster |
|---|---|---|---|---|---|---|---|---|---|---|
| money | price_volume | 0.0527 | 0.0023 | 0.0017 | 0.041 | 0.1596 | 6 | 0.0028 | watch | 1 |
| shock_risk | price_volume | 0.0214 | 0.0016 | 0.0014 | 0.3312 | 0.3336 | 6 | 0.0032 | weak | 1 |
| distance52 | price_volume | 0.0195 | 0.0015 | 0.0012 | 0.374 | 0.5454 | 6 | 0.0016 | weak | 1 |
| shock | price_volume | 0.0265 | 0.0014 | 0.0011 | 0.4492 | 0.6498 | 5 | 0.0033 | weak | 1 |
| bp | valuation | 0.0519 | 0.0014 | 0.0016 | 0.1678 | 0.0736 | 4 | 0.0005 | watch | 1 |
| illiquidity | price_volume | 0.0126 | 0.0014 | 0.0005 | 0.482 | 0.9966 | 5 | 0.0025 | weak | 1 |
| downside_share | price_volume | 0.0612 | 0.0014 | 0.0015 | 0.5114 | 0.2776 | 5 | 0.0017 | weak | 2 |
| high55 | price_volume | 0.0161 | 0.0013 | 0.0011 | 0.531 | 0.6222 | 5 | 0.001 | weak | 1 |
| trend20 | price_volume | 0.0572 | 0.0013 | 0.0013 | 0.552 | 0.4594 | 5 | 0.0014 | weak | 1 |
| daytime | price_volume | 0.0592 | 0.0012 | 0.0012 | 0.6388 | 0.5074 | 6 | 0.001 | weak | 1 |

## 冗余簇（按年度IC路径的相关性，阈值0.7）

### 20日

- 簇1（37个）：bp, calm, closing_pressure, continuity, daytime, distance52, downside_share, dry, early_share, ep, fade1, fade5, formation, gap35, high55, illiquidity, last15, late_drift, late_share, location, low_downside, low_max, low_rv, momentum, money, open_move, overnight, overnight_reversal, pullback, quiet, release55, shock, shock_risk, size, support, trend20, volume_jump

### 5日

- 簇1（35个）：bp, calm, closing_pressure, continuity, daytime, distance52, dry, early_share, ep, fade1, fade5, formation, gap35, high55, illiquidity, last15, late_drift, late_share, location, low_downside, low_max, low_rv, momentum, money, open_move, overnight, pullback, quiet, release55, shock, shock_risk, size, support, trend20, volume_jump
- 簇2（1个）：downside_share
- 簇3（1个）：overnight_reversal

## 使用规则

1. `status=candidate` 才算通过第一阶段；当前若为0，不得把任何现有因子称为新增 alpha。
2. `watch` 只代表值得复核，不进入组合或白名单。
3. 同一冗余簇只保留一个代表；不得把相关因子重复加到模型里虚增“因子数量”。
4. 新因子必须再做增量检验、成本/容量、独立留出；本页不替代这些步骤。

## 明细

- `factor_health.csv`：逐因子标志、年度稳定性、冗余簇。
- `factor_clusters.csv`：冗余簇与年度IC路径相关。

