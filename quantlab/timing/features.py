"""All information available at 10:00. End-of-day columns are lagged here."""

import numpy as np
import pandas as pd

from .style import DRIVERS


def risk_scale(d):
    px = (d.close*d.factor).ffill()
    r = px.pct_change(fill_method=None)
    return (.5*r.rolling(20).std() + .5*r.rolling(60).std()).shift().clip(.008,.10)


def rolling_style(r, market):
    corr = {}
    for n in (20,120):
        corr[n] = market[DRIVERS].rolling(n, min_periods=int(n*.8)).corr(r)
    diff = corr[20]-corr[120]
    distance = diff.pow(2).mean(axis=1).pow(.5)
    base = distance.rolling(252,min_periods=120)
    return pd.DataFrame({
        "drift":distance,
        "drift_trigger":base.quantile(.75).shift(),
        "drift_rank":base.rank(pct=True),
        "driver":corr[20].abs().fillna(-1).idxmax(axis=1).where(corr[20].notna().any(axis=1)),
        **{f"corr_{k}":corr[20][k] for k in DRIVERS},
        **{f"shift_{k}":diff[k] for k in DRIVERS},
    }, index=r.index)


def features(d, market):
    if not market.index.equals(d.index):
        raise ValueError("Misaligned information clocks")
    px = (d.close*d.factor).ffill()
    r = px.pct_change(fill_method=None)
    style = rolling_style(r, market)
    raw = {}
    vol = r.rolling(20).std().clip(.008,.10)
    for n in (1,5,20,60,120,240):
        raw[f"mom{n}"] = (px/px.shift(n)-1) / (np.sqrt(n)*vol)
        if n > 1:
            raw[f"risk{n}"] = r.rolling(n).std()
            raw[f"draw{n}"] = px/px.rolling(n).max()-1
            raw[f"eff{n}"] = r.rolling(n).sum()/r.abs().rolling(n).sum()
    raw["range_pos"] = (2*d.close-d.high-d.low)/(d.high-d.low)
    raw["vol_surge"] = np.log(d.amount.rolling(5).mean().replace(0,np.nan)/d.amount.rolling(60).mean().replace(0,np.nan))
    raw["turn_surge"] = np.log(d.amount.where(d.amount>0)/d.amount.rolling(20).median().replace(0,np.nan))
    for n in (5,20,60):
        raw[f"volume_sync{n}"] = r.rolling(n).corr(np.log(d.amount.where(d.amount>0)))
    for k in ("market","breadth","tail","panic","dispersion","cash_surge"):
        raw[f"m_{k}"] = market[k]
        raw[f"m5_{k}"] = market[k].rolling(5).mean()
    raw["m_trend"] = market.market.rolling(60).sum()
    raw["m_vol"] = market.market.rolling(20).std()
    daily = pd.DataFrame(raw).shift()
    sig = risk_scale(d)
    shock = d.px600*d.factor/px.shift()-1
    morning = {
        "shock":shock/sig, "overnight":(d.px571*d.factor/px.shift()-1)/sig,
        "impulse":(d.px575/d.px571-1)/sig, "follow":(d.px585/d.px575-1)/sig,
        "last15":(d.px600/d.px585-1)/sig, "last5":(d.px600/d.px595-1)/sig,
        "location":(2*d.px600-d.am_high-d.am_low)/(d.am_high-d.am_low),
        "range":(d.am_high/d.am_low-1)/sig, "variation":np.sqrt(d.range2)/sig,
        "activity":np.log(d.am_vol.where(d.am_vol>0)/d.am_vol.rolling(20).median().shift().replace(0,np.nan)),
        "last_frac":d.last_vol/d.am_vol,
        "signed_bars":d.signed_bar_vol/d.am_vol,
        "vs_marks":(d.px600*d.am_vol/d.marked_cash-1)/sig,
        "break60":(d.px600*d.factor/(d.high*d.factor).rolling(60).max().shift()-1)/sig,
        "y_rv":d.rv_bps.shift(), "y_left":(d.down_rv_bps/d.rv_bps).shift(),
        "y_early":d.early_bps.shift(), "y_late":d.late_bps.shift(),
        "y_vol_break":(d.rv_bps/d.rv_bps.rolling(20).mean()).shift(),
    }
    weekly = market[DRIVERS].rolling(5).sum()
    regime = {"drift":style.drift, "drift_rank":style.drift_rank}
    for k in DRIVERS:
        regime[f"tilt_{k}"] = style[f"corr_{k}"]
        regime[f"flow_{k}"] = weekly[k]
        regime[f"attribution_{k}"] = weekly[k]*style[f"corr_{k}"]
        regime[f"rotation_{k}"] = weekly[k]*style[f"shift_{k}"]
    panels = (daily, pd.DataFrame(morning), pd.DataFrame(regime).shift())
    return tuple(t.replace([np.inf,-np.inf],np.nan) for t in panels), style.shift()


def outcomes(d, horizons=(1,5,20)):
    # Missing fills are not manufactured by forward filling.
    px = (d.px606*d.factor).where(d.qty606.gt(0))
    return pd.DataFrame({n:px.shift(-n)/px-1 for n in horizons})
