"""Alpha model layer (paper-factor linear baselines; deep models in legacy/trial only)."""
from .linear import FEATURES, load_monthly_panel, prepare_features, fit_ridge, predict_ridge

__all__ = ["FEATURES", "load_monthly_panel", "prepare_features", "fit_ridge", "predict_ridge"]
