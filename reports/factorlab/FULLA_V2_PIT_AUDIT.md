# fullA_v2 TTM 因子 PIT 审计：强信号不可直接采用

日期：2027-01-01 · 输入：`data_lake/factors/fullA_v2/factor_panel.parquet`、`data_lake/curated/fundamentals_pit.parquet`、`fullA_v2/manifest.json`

## 发生了什么

继续测试 fullA_v2 的 TTM/现金流字段（`ep_ttm`、`bp`、`roe_ttm`、`ocf_yield`、`ocf_to_eps`、`gross_margin` 等，82个月度截面）后，出现了迄今最强的首轮筛查结果：

| 因子 | 中性高分组 | 高分组 BH p | 首轮 screen_pass |
|---|---:|---:|---|
| `all_ttm` | +0.376pp/20日 | 0.016 | True（暂时） |
| `bp` | +0.337pp | 0.016 | True（暂时） |
| `ocf_yield` | +0.332pp | 0.021 | True（暂时） |

但这是**未做 PIT 审计的结果，不能作为候选**。

## 审计发现

fullA_v2 的 `manifest.json` 明确写着：

- `PIT merged via ASOF on effective_date=min(notice,legal_deadline); values may include restatements.`
- `TTM FIX 2026-12-24...` 修复的是 TTM 计算口径，不等于修复了公告日时点。

对照 `fundamentals_pit.parquet` 的 154,217 条财报记录：

| 指标 | 值 |
|---|---:|
| `notice_date` 晚于 `effective_date` 的记录 | **86.5%**（133,467 / 154,217） |
| 两者相等 | 13.5% |
| 晚于 effective 的中位天数 | **362 天** |

例：某股票 2024Q1 报告：`report_date=2024-03-31`、`effective_date=2024-04-30`、`notice_date=2025-04-26`。若用 `effective_date`，等于在 2024-04-30 就把后来修订的数据用了。

**因此 fullA_v2 的财务/TTM 字段不能证明在公告时点可见；上述 TTM 筛查通过项被拒绝，待用 `notice_date` 重新构建 PIT-safe TTM 后再测。** 这不是说 fullA_v2 的价量字段有问题；它的财务字段不能直接做 PIT 因子。

## 结论

- 停用 `bp` / `ocf_yield` / `all_ttm` 的 TTM 候选资格；不进入 L4、不进入 whitelist；
- `fundamentals_pit` 用 `notice_date` 构建的 PIT 因子流程本身是保守/安全的，但公告数据可能滞后（因为 notice 可能是修订后日期），所以上一轮 PIT `value` 的 11.9% 也不能被 TTM 结果取代；
- 下一步若继续 TTM：必须从 `notice_date` 严格重算 TTM（或取得原始首次公告日），重新做全量筛查、L4 执行、增量与留出；
- **不能用 fullA_v2 的 effective_date 口径绕过。**

## 附

- `fulla_v2_pit_audit.csv`：审计计数
- 复现：`data_lake/curated/fundamentals_pit.parquet` 的 `notice_date` vs `effective_date`
- 相关文档：`docs/TTM前视审计_2026-12-24.md`、`docs/因子数据缺口与采集清单.md`
