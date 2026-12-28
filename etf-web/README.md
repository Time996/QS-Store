# ETF 研究台

下载 index.html 后用支持 JavaScript 的浏览器打开。可单独复制到任意静态目录，无需 API、外部字体、CDN 或指定域名。没有配置线上发布或 DNS。文件包含历史研究数据，更新前请核实数据使用权限。

## 更新

在 QS-Store 中刷新 reports/report_data.json 后运行 `python etf-web/build.py`。使用 Python 标准库，仅提取 ETF 快照、市场状态、策略净值与期末持仓。校验快照日期、代码唯一性、净值顺序及两条曲线的累计收益。修改模板 page.html.in 后重新构建，勿手改生成文件。

当前快照为 2026-12-22，29 只 ETF，1 只未评级。2026-12-21 策略净值 0.463479，对应累计 −53.65%，与旧 README 同日 −33.29% 的差异待核实。不能将该差异归因于多了一个交易日。

## 检查

安装 Playwright 和 Chromium 后运行 `python etf-web/check.py`。测试按当前归档快照断言数量与收益，刷新快照后需核查并更新期望值。浏览器断网加载 HTML 内容，覆盖桌面和移动宽度、区间切换、未评级明细、代码搜索及 CSV 导出。

## 批量研究版

只需下载 index.html 即可使用。所有检索、排序、组合试算和 CSV 导出均在浏览器内完成。没有云端存储，组合刷新后清空。

- 全市场页读取 full_market_universe.csv、full_market_scores.csv 与 full_market_summary.json。1,755 只 ETF 有当日行情，85 只有候选深度评分及多日指标。热力图用名称规则对 A 股权益 ETF 分组，未穿透持仓。不同期限的有效成员可能不同。固定池和深度池的分数不能直接比较。
- 粘贴多只代码后按当前页加入组合，每页最多 25 只。支持等权、波动率倒数及现金留存。波动率缺失时停用倒数分配。多日加权展示按当前权重回看，未模拟调仓和交易费用。
- 因子检验使用 factor_ic.csv 和三份因子库 JSON 的 ETF 记录。201 项中含四项评分维度。用归档 t 值按双侧正态分布近似，再对所有条目统一做 Holm 校正。筛选不会缩小检验家族。结果未校正样本自相关和存活偏差。
- 回测核查对比 report_data.json、backtest_summary.csv、backtest_etf_rotation_equity.csv 和 backtest_etf_rotation_trades.csv。相同来源的导出一致不能证明原始行情和复权正确。
- 运行 python etf-web/test_batch.py 检查归档一致性和异常拦截。页面源文件包含 page.html.in、desk.html、desk.css 和 desk.js，构建与测试需要仓库 reports 目录中的对应归档。
