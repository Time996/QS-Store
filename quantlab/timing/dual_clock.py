"""Inventory and observations for the morning and pre-close decision clocks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..intraday.grid import CLOCK
from .execution import LOT, Assumptions, adjust, execute, order, tradable
from .features import risk_scale
from .deep_data import past_z

AM, PM = 30,210  # indices of 10:00 and 14:30 in CLOCK, including the separate opening observation


@dataclass
class MinuteGrid:
    price: np.ndarray
    quantity: np.ndarray
    flag: np.ndarray
    high: np.ndarray
    low: np.ndarray
    dates: pd.DatetimeIndex


def aligned(raw, dates):
    if raw.symbol.nunique()!=1 or raw.duplicated(["date","minute"]).any():
        raise ValueError("Expected unique minutes for one stock")
    ix=dates.get_indexer(pd.to_datetime(raw.date))
    slot=np.searchsorted(CLOCK,raw.minute.to_numpy())
    if np.any(slot>=len(CLOCK)) or not np.array_equal(CLOCK[slot],raw.minute.to_numpy()):
        raise ValueError("Unrecognized exchange time")
    ok=(ix>=0)&raw.close.between(raw.low,raw.high).to_numpy()&(raw.low.to_numpy()>0)
    ok&=raw.open.between(raw.low,raw.high).to_numpy()
    def dense(key, factor=1):
        z=np.full((len(dates),len(CLOCK)),np.nan)
        z[ix[ok],slot[ok]]=raw[key].to_numpy()[ok]*factor
        return z
    return MinuteGrid(dense("close",.01),dense("shares"),dense("flags"),dense("high",.01),dense("low",.01),dates)


def afternoon_input(g,d):
    """At 14:30, the last complete observation has index 210. No close or full-day volume."""
    if not g.dates.equals(d.index):
        raise ValueError("Clock mismatch")
    p,h,l,v=[a[:,1:PM+1] for a in (g.price,g.high,g.low,g.quantity)]
    sig=risk_scale(d).to_numpy()
    current=p[:,-1]
    previous=(d.close*d.factor).ffill().shift().to_numpy()/d.factor.to_numpy()
    daily_returns = current/previous-1
    last_amount=(p*v).sum(axis=1)
    with np.errstate(divide="ignore",invalid="ignore"):
        features={"pm_move":daily_returns/sig,"pm_mark":(current*v.sum(axis=1)/last_amount-1)/sig,
                  "am_to_pm":(current/p[:,AM-1]-1)/sig}
        for n in (5,15,30,60,120,209):
            scale=sig*np.sqrt(n/240)
            base=p[:,-n-1]
            hi,lo=h[:,-n:].max(axis=1),l[:,-n:].min(axis=1)
            q=v[:,-n:].sum(axis=1)
            ref=pd.Series(q).rolling(20,min_periods=15).median().shift().to_numpy()
            bar_flow=np.sign(np.diff(p[:,-n-1:],axis=1))*v[:,-n:]
            features.update({f"ret{n}":(current/base-1)/scale,f"rv{n}":(hi/lo-1)/scale,
                             f"loc{n}":(2*current-lo-hi)/(hi-lo),f"rel{n}":np.log((q+100)/(ref+100)),
                             f"flow{n}":bar_flow.sum(axis=1)/q})
        # Six features per five-minute bar, for 42 bars spanning both sessions.
        reshape=(len(p),42,5)
        px=p.reshape(reshape)
        close=px[:,:,-1]
        last=np.c_[previous,close[:,:-1]]
        high=h.reshape(reshape).max(axis=2)
        low=l.reshape(reshape).min(axis=2)
        qty=v.reshape(reshape).sum(axis=2)
        hist=pd.DataFrame(qty).rolling(20,min_periods=15).median().shift().to_numpy()
        seq=np.stack([(close/last-1)*100,(close/px[:,:,0]-1)*100,
                      (high/low-1)*100,(close/previous[:,None]-1)*25,
                      np.log((qty+100)/(hist+100)), (2*close-low-high)/(high-low)],axis=-1)
    state=past_z(pd.DataFrame(features,index=d.index).replace([np.inf,-np.inf],np.nan))
    return {"pm_context":np.nan_to_num(state.to_numpy(),nan=0.).astype("float32"),
            "afternoon":np.nan_to_num(seq.clip(-5,5),nan=0.).astype("float32")}


def clocks(g,d,delay=6):
    am,pm=(pd.Series(g.price[:,s+delay],index=g.dates).where(g.quantity[:,s+delay]>0)*d.factor for s in (AM,PM))
    return pd.DataFrame(dict(am=pm/am-1,pm=am.shift(-1)/pm-1,day=am.shift(-1)/am-1),index=d.index)


@dataclass(frozen=True)
class MorningResponse:
    """Trade a share of the morning gap, after testing the original full gap."""
    fraction: float | pd.Series = 1.
    buy_buffer: float = 0.

    def schedule(self, dates, band):
        if not 0 <= self.buy_buffer < 1 - band:
            raise ValueError("Invalid additional entry band")
        x = self.fraction
        if isinstance(x, pd.Series):
            if not x.index.is_unique or not dates.isin(x.index).all():
                raise ValueError("Missing or duplicate response dates")
            speed = x.reindex(dates).to_numpy(dtype=float)
        elif np.ndim(x) == 0:
            speed = np.full(len(dates), float(x))
        else:
            raise ValueError("Use a dated series for varying response speeds")
        if not ((speed > 0) & (speed <= 1)).all():
            raise ValueError("Invalid response fraction")
        return speed

    def size(self, requested, target, price, shares, cash, band, speed):
        if not requested or target == 0:
            return requested
        if requested > 0 and self.buy_buffer:
            gap = target - shares * price / (shares * price + cash)
            if gap <= band + self.buy_buffer:
                return 0
        lots = int((abs(requested) // LOT) * speed)
        return lots * LOT if requested > 0 else -lots * LOT


class DualBook:
    """Two parent orders. A child can consume only pre-existing sellable inventory."""

    def __init__(self,code,d,g,start,minutes=1,delay=6,cfg=Assumptions()):
        if not 1<=minutes<=10 or not 1<=delay<=16 or not d.index.equals(g.dates):
            raise ValueError("Unsupported order window or calendar")
        self.cfg=cfg
        self.grid=g
        self.index=d.loc[start:].index
        self.slots=(AM,PM)
        self.offset=len(d)-len(self.index)
        self.delay=delay
        self.minutes=minutes
        ratio=d.factor.ffill().pct_change(fill_method=None).fillna(0)+1
        ref=d.close.ffill().shift()/ratio
        adv=d.amount.rolling(20,min_periods=15).mean().shift()
        st=d.is_st.astype("boolean").fillna(True).to_numpy(dtype=bool)
        limit=np.where((d.index>="2020-08-24") & code.startswith("30"),.198,np.where(st,.048,.098))
        tax=np.where(d.index>="2023-08-28",5.,10.)
        am=tradable(d).to_numpy(dtype=bool)
        pm=(np.isfinite(g.price[:,1:PM+1]).sum(axis=1)>=205)&(g.quantity[:,PM]>0)&d.is_st.notna().to_numpy()
        self.schedule=list(zip(ratio,ref,d.close.ffill(),adv,st,limit,tax,am,pm,strict=True))[self.offset:]

    def run(self, morning, afternoon, multiplier=1, *, response=None):
        if multiplier<0:
            raise ValueError("Negative costs")
        def as_values(x):
            if isinstance(x,pd.Series):
                if not self.index.isin(x.index).all():
                    raise ValueError("Missing decision times")
                return x.reindex(self.index).to_numpy()
            return np.broadcast_to(x,len(self.index))
        goals=zip(as_values(morning),as_values(afternoon),strict=True)
        if response is not None:
            speeds = response.schedule(self.index, self.cfg.band)
        prev=cash=self.cfg.capital
        shares=0
        records=[]
        g=self.grid
        for i,(slot,targets) in enumerate(zip(self.schedule,goals,strict=True),self.offset):
            ratio,ref,mark,adv,st,limit,tax,am_ok,pm_ok=slot
            shares,cash=adjust(shares,cash,ref,ratio)
            initial=sellable=shares
            turnover=fees=trades=locked=0
            am_fill=pm_fill=0
            stages=[]
            for stage,(t,target,available) in enumerate(zip(self.slots,targets,(am_ok,pm_ok),strict=True)):
                now=g.price[i,t]
                qty=order(shares,cash,now,0 if st else target,self.cfg.band) if available else 0
                if stage == 0 and not st and response is not None:
                    qty = response.size(qty, target, now, shares, cash, self.cfg.band, speeds[i-self.offset])
                if qty < -sellable:
                    locked+=-qty-sellable
                    qty=-sellable
                pending=qty
                for minute in range(t+self.delay,t+self.delay+self.minutes):
                    if not pending:
                        break
                    price=g.price[i,minute]
                    volume=g.quantity[i,minute]
                    flag=g.flag[i,minute]
                    if not (np.isfinite(price) and price>0 and np.isfinite(adv)):
                        continue
                    available_cash=max(0.,self.cfg.adv_fraction*adv-turnover)
                    max_qty=available_cash/price
                    if abs(pending)>max_qty:
                        request=int(np.sign(pending))*int(max_qty//100)*100
                    else:
                        request=pending
                    delta,fee,_=execute(request,sellable,cash,price,volume,flag,ref,adv,limit,tax,multiplier,self.cfg)
                    if not delta:
                        continue
                    cash-=delta*price+fee
                    fees+=fee
                    turnover+=abs(delta*price)
                    sellable+=min(delta,0)
                    shares+=delta
                    pending-=delta
                    trades+=1
                    if min(cash,shares,sellable)<-1e-7 or sellable>shares:
                        raise ArithmeticError("Cash, T+1 inventory or long-only violation")
                traded=qty-pending
                if stage==0:
                    am_fill=traded
                else:
                    pm_fill=traded
                mark_after=g.price[i,t+self.delay+self.minutes-1]
                if not np.isfinite(mark_after):
                    mark_after=now if np.isfinite(now) else ref
                position=shares*mark_after if shares else 0.
                stages.extend((qty,traded,position/(position+cash)))
            if shares and not (mark>0):
                raise ArithmeticError("Missing mark")
            nav=cash+(shares*mark if shares else 0.)
            if initial+am_fill+pm_fill!=shares:
                raise ArithmeticError("Unreconciled inventory")
            records.append((nav/self.cfg.capital,nav/prev-1,1-cash/nav,turnover/prev,fees,trades,locked,initial,
                            shares,sellable,cash,*stages))
            prev=nav
        columns="nav ret exposure turnover fee fills locked initial shares sellable cash am_order am_fill am_exposure pm_order pm_fill pm_exposure"
        return pd.DataFrame(records,index=self.index,columns=columns.split())
