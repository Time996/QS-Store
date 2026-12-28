"""Backtest utilities (walk-forward splits; legacy backtest remains in quantlab/backtest.py)."""
from .walkforward import expanding_walkforward_splits

__all__ = ["expanding_walkforward_splits"]
