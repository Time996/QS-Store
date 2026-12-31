# quantlab package map (software stack standard)

| Layer | Path | Status | Notes |
|---|---|---|---|
| core | `quantlab/core/` | **canonical** | paths, RunContext/artifact manifests |
| standard | `quantlab/standard/` | **canonical** | factor registry/eval, inventory, verify, CLI |
| risk / portfolio / execution | `quantlab/risk/`, `portfolio/`, `execution/` | **canonical layer** | Barra-lite; constrained optimizer; costs/capacity |
| evaluation / walkforward | `quantlab/evaluation/`, `quantlab/walkforward/` | **canonical layer** | DSR/NW/drawdown; expanding+embargo splits |
| wealth / institutional | `quantlab/wealth/` | **canonical evaluation layer** | market breadth/concentration/flip, conditional factor/strategy evaluation, indicator self-evaluation, ERP bridge, investor MWR/TWR, trading fairness/microstructure, capital liquidity/patient capital, equity supply/"four forces", data contracts, dashboard; **not alpha** |
| alpha / pipeline | `quantlab/alpha/linear.py`, `quantlab/pipeline/walkforward_linear.py` | **canonical layer** | Qlib-style Ridge alpha→risk→optimizer→cost walk-forward replay |
| data | `quantlab/data_lake.py`, `db.py`, `fetch_*.py`, `providers/` | legacy platform | PIT lake and providers |
| factors | `quantlab/scoring.py`, `classic_factors.py`, `alpha101.py`, `alpha158.py`, `library.py`, `user_alpha_factors.py` | legacy platform | old 219-factor library; do not shadow `library.py` |
| alpha/backtest | `quantlab/backtest.py`, `cnn_*.py`, `deep/*` | legacy / trial | deep experiments are trial only |
| reporting | `build_*`, `excel_report.py`, `templates/` | legacy platform | dashboard/report builders |
| interface | `quantlab/cli.py`, `__main__.py`, `config.py` | legacy platform | existing `python -m quantlab ...` unchanged |

Canonical commands:

```powershell
python -X utf8 -m quantlab.standard verify
python -X utf8 -m quantlab.standard inventory
python -X utf8 -m quantlab.standard registry
python -X utf8 -m quantlab.standard factor-eval --factor ep_ttm --neutralize industry
python -X utf8 -m quantlab.standard site     # 重建 首页+标准研究台，并统一全站全局导航
python -X utf8 -m quantlab.wealth            # 重建财富结构/制度风险评价台与 A 层数据
python -X utf8 -m quantlab.standard wealth   # 同上（标准入口）
python -X utf8 -m quantlab.refresh status    # 数据新鲜度检查
python -X utf8 -m quantlab.refresh run       # 收盘后补数 + 重建全链路
```

Standards: `docs/软件栈标准化_v1.md`, `docs/量化库标准化_v1.md`, `docs/正规量化框架_v1.md`.
Wealth layer design: `docs/财富分布评价层.md`, `docs/制度性风险溢价与股债利差.md`, `docs/财富与制度风险_文献与架构参考.md`.
**Do not create `quantlab/library/` or `quantlab/backtest/`**: those would shadow existing `quantlab/library.py` and `quantlab/backtest.py` (both preserved). New walk-forward utilities live in `quantlab/walkforward/`. `verify` checks both anti-shadow invariants.

**Data warning**: `fullA_v1` TTM fields (ep_ttm/roe_ttm/ocf_*) are invalid (same-year annual lookahead; coverage cliff). Defaults now use **fullA_v2**; see `docs/TTM前视审计_2026-12-24.md`.
