# quantlab.standard — canonical factor/research interfaces

- `registry.py`: build `data_lake/factors/FACTOR_REGISTRY.json` + `factor_registry.csv` + `factor_whitelist.json`
- `factor_eval.py`: monthly/daily rank-IC + decile long-short + turnover + Newey-West t + optional industry/size-proxy neutralization
- Old `quantlab/deep/*` and ad-hoc factor scripts are **legacy/trial**; do not use them as new-research entry points.
- Current whitelist is empty; Alpha183 banned; v2's 23 features are **baseline-only** (not new-research whitelist).
- Standard: `docs/量化库标准化_v1.md`; governance: `docs/正规量化框架_v1.md`.

```powershell
python -X utf8 -m quantlab.standard.registry
python -X utf8 -m quantlab.standard.factor_eval --factor ep_ttm range_20 --neutralize industry
```
