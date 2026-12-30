"""Predictable risk estimates and a long-only, inventory-aware CSI tracking allocation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

GROSS=.995
TE=.04
SCALE=1000.
FACTORS=("beta","float","amount","trend","risk","growth","shanghai")
LIMIT=np.array([.055,.08,.08,.08,.08,.05,.05])


@dataclass(frozen=True)
class Risk:
    loadings: np.ndarray
    residual: np.ndarray
    style: np.ndarray

    def tracking(self,d):
        common=self.loadings@d
        return np.sqrt(common@common+self.residual@(d*d))


def score(x):
    """Center the available subset. Unobserved members do not receive a directional view."""
    ok=np.isfinite(x)
    out=np.zeros(len(x))
    if ok.sum():
        out[ok]=(pd.Series(np.asarray(x)[ok]).rank(method="average").to_numpy()-.5)*2./ok.sum()-1.
    return out


def risk_window(returns,b,cap,amount,symbols,n_components=12):
    """Truncated principal components plus diagonal shrinkage and a residual volatility floor."""
    x=np.asarray(returns,dtype=float)
    if (x.ndim!=2 or x.shape[0]<22 or x.shape[1]!=len(b) or not np.isclose(b.sum(),1.)
            or not (b>0).all() or n_components<1):
        raise ValueError("Invalid risk sample")
    ok=np.isfinite(x)
    n=ok.sum(axis=0)
    x=np.where(ok,np.clip(x,-.21,.21),0.)
    basket=(x@b)/np.maximum(ok@b,.25)
    x=np.where(ok,x,basket[:,None])
    momentum=np.log1p(x[-21:]).sum(axis=0)
    x=(x-x.mean(axis=0))*np.sqrt(252./(len(x)-1))
    benchmark=x@b
    beta=(benchmark@x)/max(benchmark@benchmark,1.e-9)
    beta=np.clip(np.where(n>=60,beta,1.),0.,3.)
    variance=(x*x).sum(axis=0)
    _,axes=np.linalg.eigh(x@x.T)
    factors=(axes[:,-n_components:].T@x)*np.sqrt(.75)
    # Preserve marginal variance when possible. Unobserved and flat histories receive extra risk.
    floor=np.where(n>=60,.15,.35)
    specific=np.maximum(variance-(factors*factors).sum(axis=0),floor**2)
    board=symbols.str.startswith(("SH68","SZ30"))
    venue=symbols.str.startswith("SH")
    style=np.vstack((beta,score(cap),score(amount),score(momentum),score(variance),board,venue))
    if not all(np.isfinite(y).all() for y in (factors,specific,style)):
        raise ArithmeticError("Nonfinite risk estimate")
    return Risk(factors,specific,style)


def history(m,t,sid,b):
    if t<127:
        raise ValueError("Insufficient risk history")
    p=m.close[t-127:t,sid].astype(float)*m.factor[t-127:t,sid]
    r=p[1:]/np.where(p[:-1]>0,p[:-1],np.nan)-1.
    flow=m.amount[t-20:t,sid].astype(float)
    count=np.isfinite(flow).sum(axis=0)
    adv=np.nansum(flow,axis=0)/np.where(count>0,count,np.nan)
    return risk_window(r,b,m.cap[t-1,sid],adv,m.symbols[sid])


def inventory(book,day,ids):
    """Value the existing inventory before parent sizes are set, including corporate actions."""
    use=np.flatnonzero(book.shares)
    adjusted=book.shares[use]*day.ratio[use]
    whole=np.floor(adjusted)
    cash=book.cash+(adjusted-whole)@day.prior[use]
    marks=np.where(day.signal[use]>0,day.signal[use],day.prior[use])
    values=np.zeros_like(day.prior,dtype=float)
    values[use]=np.where(day.terminal[use],0.,whole*marks)
    wealth=cash+values.sum()
    if not np.isfinite(wealth) or wealth<=0 or np.any(values<0):
        raise ValueError("Invalid pretrade inventory")
    return values[ids]/wealth,wealth


def diagnostics(w,b,prior,risk):
    delta=w-GROSS*b
    return dict(estimated_te=risk.tracking(delta),target_active=.5*abs(delta).sum(),
                max_deviation=abs(delta).max(),target_gross=w.sum(),target_names=int((w>1.e-7).sum()),
                requested_change=abs(w-prior).sum(),**dict(zip(FACTORS,risk.style@delta)))


def allocate(b,alpha,prior,risk,fee=.002,limit=TE,penalty=45.,strength=.015):
    """Monthly relative view, annual risk, proportional one-way switching penalty.

    v is active weight in per mille. h is the absolute change from the actual holding.
    z is the factor exposure. A feasible benchmark is always available.
    """
    import osqp
    from scipy import sparse as sp
    n=len(b)
    k=len(risk.loadings)
    if (n<2 or alpha.shape!=(n,) or prior.shape!=(n,) or (b<=0).any() or not np.isclose(b.sum(),1.)
            or (prior<0).any() or prior.sum()>1.+1.e-7 or fee<0 or limit<=0 or penalty<=0 or strength<=0
            or not np.isfinite([*b,*prior,*alpha,fee,limit,penalty,strength]).all() or
            (np.abs(alpha)>1.00001).any()):
        raise ValueError("Invalid tracking allocation")
    anchor=GROSS*b
    old=(prior-anchor)*SCALE
    lower=-np.minimum(anchor,.004)*SCALE
    upper=np.minimum(.004,2.*anchor)*SCALE
    identity=sp.eye(n,format="csc")
    factor=sp.csc_matrix(risk.loadings)
    nstyle=len(LIMIT)
    a=sp.bmat([[identity,None,None],
               [identity,-identity,None],
               [-identity,-identity,None],
               [factor,None,-sp.eye(k)],
               [sp.csc_matrix(np.ones((1,n))),None,None],
               [sp.csc_matrix(risk.style),None,None]],format="csc")
    lo=np.r_[lower,np.full(2*n,-np.inf),np.zeros(k+1),-LIMIT*SCALE]
    hi=np.r_[upper,old,-old,np.zeros(k+1),LIMIT*SCALE]
    if a.shape!=(3*n+k+1+nstyle,2*n+k):
        raise ValueError("Bad tracking matrix")
    quadratic=np.r_[risk.residual,np.zeros(n),np.ones(k)]*(penalty/(12.*SCALE*strength))
    q=np.r_[-alpha,np.full(n,fee/strength),np.zeros(k)]
    solver=osqp.OSQP()
    solver.setup(P=sp.diags(quadratic,format="csc"),q=q,A=a,l=lo,u=hi,verbose=False,
                 eps_abs=2.e-5,eps_rel=1.e-6,max_iter=6000,polishing=True)
    fit=solver.solve(raise_error=False)
    if fit.info.status_val!=1:
        raise ArithmeticError(f"Tracking solver failed: {fit.info.status}")
    v=fit.x[:n]/SCALE
    ex_ante=risk.tracking(v)
    if ex_ante>limit:
        v*=limit/ex_ante
    w=np.maximum(0.,anchor+v)
    w*=GROSS/w.sum()
    d=w-anchor
    if (abs(w.sum()-GROSS)>1.e-8 or not np.isfinite(w).all() or risk.tracking(d)>limit+1.e-5
            or (d<lower/SCALE-1.e-5).any() or (d>upper/SCALE+1.e-5).any()
            or (np.abs(risk.style@d)>LIMIT+1.e-5).any()):
        raise ArithmeticError("Target violates active risk, style or weight limits")
    return w
