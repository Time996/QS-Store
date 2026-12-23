# 截面 Rank 风格指标库（扩编 v0.2）

> 所有指标默认先转成**当日全A可投池截面 percentile rank（0–1，或 rank→gauss）**；
> 方向统一为“rank越高越看多”，反向指标取 `1-rank` 或负号。
> 可分组：全市场rank、行业内rank、规模组内rank、时间序列历史分位。
> `[现有]`=当前面板可算；`[待补]`=需要新数据。

## A. 规模/流动性/换手（Size & Liquidity）

| 指标 | 定义 | 方向 |
|---|---|---:|
| `size_ff` 自由流通市值 | 收盘×自由流通股本 `[待补]`；暂用 amount_20 代理 | 小市值通常正溢价，需单列 |
| `size_total` 总市值 | 收盘×总股本；可用 net_profit/eps 估股本 `[现有近似]` | — |
| `amount_20_r` / `amount_60_r` | 20/60日平均成交额 | 低流动性溢价，但微盘风险 |
| `turn_20_r` / `turn_5_r` | 换手率 | 高换手常反向（投机/拥挤） |
| `turn_accel` | turn_5 / turn_20 − 1 | 换手加速 |
| `amihud_20_r` | 非流动性（收益/成交额） | 非流动溢价 |
| `price_level_r` | 股价绝对水平 | 低价股/投机属性 |
| `amount_cv_20` | 成交额波动率 | — |
| `liquidity_rank` | amount_20, turn_20, amihud 的合成 | 防守/容量 |

## B. 价值（Value）

| 指标 | 定义 | 方向 |
|---|---|---:|
| `bp` / `ep_ttm` / `ocf_yield` | 账面市值比/盈利收益率/OCF收益率 | 正 |
| `sales_yield` | 营收TTM / 市值（股本用 net_profit/eps 估） | 正 |
| `sp_ttm` | 营收TTM/股 ÷ 股价 | 正 |
| `peg` | PE_TTM / 净利同比（g>0；截尾） | 负（越低越好） |
| `dividend_yield` | 股息率 `[待补]` | 正 |
| `ev_ebitda`、`fcf_yield` | 需负债/现金/资本开支 `[待补]` | 反向 |
| `value_composite` | bp,ep,ocf_yield,sales_yield 的rank合成 | 正 |

## C. 成长（Growth）

| 指标 | 定义 | 方向 |
|---|---|---:|
| `revenue_yoy` / `net_profit_yoy` | 营收/净利同比 | 正 |
| `revenue_accel` | rev_yoy_t − rev_yoy_{t−1} | 正 |
| `profit_accel` | np_yoy_t − np_yoy_{t−1} | 正 |
| `rev_cagr_3y` / `np_cagr_3y` | 3年复合增速（PIT历史） | 正 |
| `roe_change_yoy` | ROE_TTM − 去年ROE_TTM | 正 |
| `gross_margin_change` | 毛利率同比变化 | 正 |
| `growth_composite` | 成长指标rank合成 | 正 |

## D. 质量（Quality）

| 指标 | 定义 | 方向 |
|---|---|---:|
| `roe_ttm` / `gross_margin` | 已有 | 正 |
| `net_margin` | 净利/营收 | 正 |
| `ocf_to_eps` / `ocf_yield` | 已有 | 正 |
| `accruals` | −(净利−OCF)/|净利|（近似） | 正（低应计好） |
| `earnings_stability` | −std(过去8季ROE) | 正 |
| `profit_stability` | −std(过去8季净利同比) | 正 |
| `ocf_stability` | −std(过去8季OCF/净利) | 正 |
| `quality_composite` | 上述合成 | 正 |
| `roic` / `leverage` / `interest_cover` | 需资产/负债数据 `[待补]` | — |

## E. 趋势/动量（Trend & Momentum）

| 指标 | 定义 | 方向 |
|---|---|---:|
| `ret_5/20/60/120/250` | 已有；短周期可能反转 | 视horizon |
| `mom_12_1` | ret_250 − ret_20 | 正 |
| `mom_6_1` | ret_120 − ret_20 | 正 |
| `rel_mom_60/120` | 个股收益 − 行业/沪深300收益 | 正 |
| `rs_250` | 相对沪深300的250日强弱 | 正 |
| `ma20_gap/60_gap/200_gap` | 均线偏离 | 趋势正/反转负 |
| `trend_alignment` | (close>MA20)+(MA20>MA60)+(MA60>MA200) | 正 |
| `ma200_slope` | MA200 20日变化 | 正 |
| `high_250_gap` | 距52周高点 | 正（接近高点强） |
| `breakout_20` | close/20日最高−1 | 正 |
| `rank_mom_20/60` | 自身rank的20/60日变化 | 正 |

## F. 反转/波动/风险（Reversal, Vol, Risk）

| 指标 | 定义 | 方向 |
|---|---|---:|
| `ret_1` / `ret_5` | 短期反转 | 负 |
| `ret_20` / `ret_60` | 中期反转/趋势 | 视horizon |
| `vol_20/60`、`downside_vol_20` | 已有 | 负（低波） |
| `range_20`、`ATR14/close`、`vol_of_vol_20` | 振幅/波动 | 负 |
| `beta_60`、`idio_vol_60` | 对HS300 beta/特质波动 | 低beta/低idiosyncratic |
| `max_ret_20` | 过去20日最大单日收益（彩票） | 负 |
| `skew_20`、`kurt_20` | 收益偏度/峰度 | 负偏/高峰度谨慎 |
| `max_drawdown_60`、`tail_5pct_20` | 尾部回撤/5%分位收益 | 正（风险小） |
| `rsi_14`、`rsv_20`、`close_pos`、`upper/lower_wick` | 已有 | 视horizon |

## G. 量价/情绪/拥挤（Volume, Sentiment, Crowding）

| 指标 | 定义 | 方向 |
|---|---|---:|
| `PV_abnormal_volume_20` | 已有（异常成交量） | 正（低量） |
| `amount_ratio_20` / `turn_ratio_5_20` | 已有 | 负 |
| `pv_corr_20` | corr(close, volume) 20日 | 视情况 |
| `gap_open` | (open/prev_close−1) | 情绪 |
| `intraday_strength` | (close−open)/range | 正 |
| `amplitude_20` | 20日振幅 | 负/投机 |
| `limit_up_20` | 20日涨停次数 `[现有近似]` | 投机；单列 |
| `limit_up_strength` | 封板/连板强度 `[待补]` | 投机 |
| `turn_z60`、`amount_z60` | 换手/成交额相对自身60日分位 | 拥挤反向 |
| `pv_divergence` | 价新高但量不新高/反过来 | 压力/背离 |

## H. 行业/主题/风格轮动

| 指标 | 定义 | 方向 |
|---|---|---:|
| `ind_mom_20/60/120/250` | 行业等权收益动量 | 正 |
| `ind_rs_60/120` | 行业相对沪深300强弱 | 正 |
| `ind_breadth` | 行业内>MA20/60占比 | 正 |
| `ind_valuation_r` | 行业BP/EP中位数rank | 视周期 |
| `ind_roe_r` / `ind_growth_r` | 行业ROE/成长rank | 正 |
| `ind_rank_mom` | 行业收益rank的6–12月变化 | 正 |
| `style_mom_value/growth/quality/lowvol/size` | 用rank构建纯风格组合，取6–12月收益 | 轮动 |
| `defensive_rank` | 银行/红利/低波/公用事业的相对趋势 | 防守时超配 |

## I. 大盘/压力位/市场状态（Regime & Resistance）

| 指标 | 定义 | 方向 |
|---|---|---:|
| `mkt_ma20/60/200` | HS300 close vs MA | 趋势 |
| `mkt_mom_20/60/120` | HS300收益 | 趋势 |
| `mkt_rsi_14` | HS300 RSI | 过热反向 |
| `dist_high_120/250` | close/rolling max(high) − 1 | 越接近0压力越大 |
| `range_pos_250` | (close−low250)/(high250−low250) | 高分位=压力 |
| `mkt_dd_250` | 距250日高回撤 | 趋势弱 |
| `breadth_ma20` | 全A>MA20占比 | 正/顶背离 |
| `new_high_low_ratio` | 新高/新低家数 | 正 |
| `mkt_turn_z60` / `mkt_amount_z60` | 成交额/换手历史分位 | 过热反向 |
| `mkt_vol20` / `vol_change` | 波动率及变化 | 负 |
| `pressure_score` | 距前高+RSI+量价背离+宽度走弱的合成 | 高→降仓 |
| `microcap_turnover_share` / `limitup_count_mkt` | 微盘成交占比/涨停家数 `[待补]` | 投机拥挤 |

## J. 小微盘投机（Sleeve C 专用）

`spec_composite = mean(rank(-size_ff), rank(turn_20), rank(vol_20), rank(-price_level), rank(ret_1 reversal), rank(limit_up_20), rank(amplitude_20), rank(gap_open))`

- 必须做**正交化**：对 size/liquidity/vol/短反转 回归取残差，避免与普通小盘/低波风格重叠。
- 市场级：`microcap_turnover_share`、微盘相对强弱、涨停家数、连板高度、退潮日。
- 默认不并入A/B；独立Sleeve C、独立风险预算、独立回测。

## K. Rank 变换/扩展（同一原始指标的多种用法）

- 当日全市场 percentile rank；
- **行业内 rank**（中性化行业）；
- **规模组内 rank**（中性化size）；
- 时间序列分位（过去252/504日百分位）；
- **rank变化**（Δrank_5/20/60）与**rank动量**；
- 滚动IC加权rank合成（只用训练期IC/ICIR）；
- top/bottom decile dummy、rank→gauss（DL输入）；
- rank与另一rank的交互/双排序（如 value within growth、small-cap within low-turnover）。

## L. 可用性/优先级

- **当前可直接算（~50个）**：value 5、growth/quality 10、trend 10、reversal/vol 10、volume/price 8、industry 5、market 8、microcap 6（size用amount代理；limit-up近似）。
- **优先补数据**：历史自由流通/总股本、股息率、资产负债/ROE细节、涨停/连板、宏观（PMI/M2/社融/10Y）、北向/融资/分析师（可选）。
- **实现顺序**：A→B→E→L（现有数据）→ H/I（行业/大盘）→ J（微盘，单列）→ 需补数据项。

代码归属：`quantlab/deep/features.py`（rank计算）；`quantlab/deep/README.md` 双引擎设计。
