# data_lake/wealth — 财富/制度风险层输入契约

这是评价层的外部输入目录；**不放入任何用合成值、拍脑袋估值或未来修订值冒充的序列**。文件放好后运行：

```powershell
python -X utf8 -m quantlab.wealth status
python -X utf8 -m quantlab.wealth
```

`quantlab/wealth/contracts.py` 会逐项检查存在性与列名，结果写入 `reports/wealth/layer_status.json`，并在 `reports/wealth.html` 的 B/C/D 区展示。数据文件（parquet）被 `.gitignore` 忽略；只保留本 README。

## 期望文件与字段

### B 层：ERP / 制度性风险溢价

| 文件 | 层 | 必需列 | 说明 |
|---|---|---|---|
| `cn10y.parquet` | B | `date, yield_10y` | 中国 10Y 国债收益率；小数（0.025=2.5%）；月末或日频 |
| `equity_total_return.parquet` | B | `date, index, total_return` | 宽基全收益指数（含分红）；小数简单收益 |
| `csi300_earnings.parquet` | B | `date, earnings_ttm, market_cap, payout, growth_expectation` | PIT 安全 TTM 盈利/估值输入；必须用原始首次公告日，不能用修订后财报回溯 |
| `ah_pairs.parquet` | B | `date, code, industry, a_price, h_price, cny_per_hkd, a_shares, h_shares` | 同一公司 A/H 配对；A 价 CNY、H 价 HKD、汇率 CNY/HKD |
| `cn_us_matched.parquet` | B | `date, industry, country, pe, pb, roe, growth` | 行业匹配的中美估值面板；控制增长/ROE/会计/无风险利率 |
| `enforcement_events.parquet` | B | `date, code, event_type, amount, status` | 实际执法、处罚、赔偿、诉讼、退市等 de facto 数据 |

### C 层：投资者实际收益

| 文件 | 层 | 必需列 | 说明 |
|---|---|---|---|
| `fund_flows.parquet` | C | `date, fund, contribution, nav` | 基金/ETF 申赎与份额净值；contribution 负=投资者投入 |
| `account_returns.parquet` | C | `date, account_id, return` | 匿名账户收益分布；账户收益中位数/盈利占比不可由行情反推 |

### D 层：宏观 / 政策

| 文件 | 层 | 必需列 | 说明 |
|---|---|---|---|
| `etf_flows.parquet` | D | `date, code, shares, nav, flow` | 宽基 ETF 份额/流量；持有人结构另表 |
| `m2.parquet` | D | `date, m2` | M2/社融/居民资产；需记录单位与口径 |

### F 层：交易公平 / 微观结构

| 文件 | 层 | 必需列 | 说明 |
|---|---|---|---|
| `order_messages.parquet` | F | `date, time, code, event_type, order_id, participant_id, price, volume, latency_ms` | 订单消息（含失败下单/撤单、成交）；时延套利测量必需；普通十档不够 |
| `route_latency.parquet` | F | `date, participant, route, venue, p50_ms, p90_ms, p99_ms, n` | 端到端时延分布（按参与者/路线），不是只有 WAN 最低时延 |
| `exchange_access.parquet` | F | `date, service, participant, fee_bps, latency_floor_ms, colocation` | 交易所托管、专线/专属网关、Level-2/增值行情、收费/返佣 |
| `retail_execution.parquet` | F | `date, code, order_size, effective_spread_bps, price_impact_bps, fill_rate` | 普通投资者/按订单规模分层的执行成本 |
| `reform_events.parquet` | F | `date, event_type, source, status, description` | 2024–2026 程序化交易、托管/网络改革；区分官方文件与媒体报道 |

### G 层：资本流动性 / 耐心资本

| 文件 | 层 | 必需列 | 说明 |
|---|---|---|---|
| `insurance_balance_sheet.parquet` | G | `date, total_assets, stock_balance, equity_fund_balance, bond_balance, long_term_equity, bank_deposit, other` | 险资分项；记录人身险+财产险/更宽口径，余额变化含价格/重估，不等于净买入 |
| `long_term_capital_flows.parquet` | G | `date, institution_type, equity_holding, net_purchase, liability_duration_years, assessment_period_years, turnover` | 长期机构存量、净买入与耐心质量 |
| `corporate_payout.parquet` | G | `date, dividends, buybacks, equity_issuance, total_market_cap` | 净现金回报分子/分母 |
| `capital_policy_events.parquet` | G | `date, policy_type, source, status, description` | 30% 新保费、长周期考核等；区分“力争/实施/落实” |

### H 层：市场供给 / 四大力量

| 文件 | 层 | 必需列 | 说明 |
|---|---|---|---|
| `ipo_issuance.parquet` | H | `date, code, proceeds, shares, price, status` | IPO 审批/发行/募资；区分过会、注册、完成 |
| `share_reductions.parquet` | H | `date, code, holder, planned_amount, completed_amount, method, status` | 重要股东减持计划/完成；区分毛额/净额、计划/完成 |
| `refinancing.parquet` | H | `date, code, type, amount, shares, price, status` | 定增/配股/可转债等；统一口径与完成日 |
| `share_unlocks.parquet` | H | `date, code, shares, ratio, holder_type` | 解禁时间表与潜在供给 |
| `reverse_mechanisms.parquet` | H | `date, mechanism_type, code, balance, volume, status` | 做空/融券、退市分开记录；“反向机制”有歧义 |
| `supply_policy_events.parquet` | H | `date, policy_type, source, status, description` | IPO/减持/再融资/做空/退市政策变化；区分官方与媒体 |

## 强制口径

- ERP：用全收益与同期无风险利率；`E/P − rf` 只是代理，不是纯 ERP；不能把股债利差叫“制度性风险溢价”。
- 制度性风险：规则变化、实际执行、市场定价分开；A-H、中美匹配、事件研究、暴露公司定价是多维证据，单一指标不能定论。
- 投资者收益：TWR 用于管理业绩，MWR/IRR 用于投资者真实现金流体验，两者并列；不得用个股收益中位数代替账户收益中位数。
- 交易公平：区分量化、高频做市、时延套利与违法操纵；2ms 是线路最低时延，不是端到端相等；样本、来源、完成状态和反事实设计必须写清；BIS 英国估计不能直接当 A 股结论。
- 资本流动性：M2 ≠ 长期风险资本；保险余额变化含价格重估，≠净买入；长期资金≠耐心资本；分母口径（40.22 vs 41.64 万亿）要对齐；不能把余额、政策发布或指数上涨当估值结论。
- 市场供给：IPO/减持/再融资/解禁/反向机制是不同变量；“尚未大规模推进”是政策状态，不是永久支撑；2026 年 IPO 已明显增长；毛/净减持、计划/完成、官方/媒体要分开。
- 所有外部数据必须记录来源、抓取日期、复权/汇率/单位、样本与偏差；未来修订数据不得用于历史 PIT 回测。

完整设计见 `docs/财富分布评价层.md`、`docs/制度性风险溢价与股债利差.md`、`docs/财富与制度风险_文献与架构参考.md`。
