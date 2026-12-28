# TCN v2 — TTM修复后 fullA_v2 重训（2024–2026）

> 原因：fullA_v1 的 `ep_ttm`/`roe_ttm`/`ocf_*` 在Q1–Q3使用当年年报（未来信息）；v2旧 +86.59%/IR0.73 失效。  
> 本目录：在修复后的 **fullA_v2** 上重训 v2（3seed，TCN/GBR/ensemble/base）；**OOS TCN +47.89%、IR0.23、MDD−7.83%**，不显著。

| 指标 | v2旧（fullA_v1，失效） | **v2 TTM修复** |
|---|---:|---:|
| 2023验证 TCN | −10.62% | −4.75% |
| OOS TCN | +86.59% | **+47.89%** |
| TCN IR / t | 0.73 / 1.23 | **0.23 / 0.39** |
| TCN MDD | −10.72% | −7.83% |
| TCN 换手/成本 | 109% / 3.69% | 84% / 2.83% |
| OOS ensemble | — | +45.08%（IR0.21） |
| OOS base | — | +42.08%（IR0.18） |

- 旧 v2（`deep_tcn_strategy_v2/`）全部旧结果作废，仅归档；**不可引用旧+86.59**。
- 本次只做TTM修复重训，未walk-forward；v2修复版是**新基线**，不是已验证策略。
- 审计全文 `docs/TTM前视审计_2026-12-24.md`；代码 `quantlab/deep/tcn_strategy_v2_ttmfix.py`。
