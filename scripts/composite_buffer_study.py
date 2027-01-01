"""Partial-rebalance / buffer study, v2 (read-only).

Unified engine: same annual factor sets as v6, same top250 universe and caps;
weekly/monthly/quarterly review with close-to-close returns and weight drift.
First validates that a quarterly full-reset run reproduces the official v6
quarterly numbers, then runs buffer / partial-replacement variants.
"""
import json
import sys
import numpy as np
import pandas as pd
import duckdb
import sqlite3

from quantlab.pipeline.composite_enhance_v4 import (
    _load_monthly, _score_and_select, _turnover_cost, _metrics, _block_bootstrap_p,
    FACTORS, COST_BUY, COST_SELL,
)
from quantlab.pipeline.composite_enhance_v5 import _signals, _nearest_dec
from quantlab.core.paths import ROOT

PANEL = ROOT / "data_lake/factors/fullA_v2/factor_panel.parquet"
FM = ROOT / "data_lake/factors/fullA_v2/float_mcap.parquet"
d6 = json.loads((ROOT / "reports/composite_enhance_v6.json").read_text(encoding="utf-8"))
FH = d6["factor_history"]
FH_DATES = sorted(FH)
RESULTS: list[dict] = []

PROFILES = {
    "high": {"max_stock": 0.20, "max_ind": 0.80},
    "balanced": {"max_stock": 0.10, "max_ind": 0.35},
}
UNIVERSE = 250
HOLD_N = 30
FINAL = "2026-12-31"

d_m, me, _ind, breadth, fwd_panel = _load_monthly()
q_sigs = _signals(me, "quarterly")
q_set = set(q_sigs)
all_month_ends = [m for m in me if m >= "2022-12-01"]
print("month ends", len(all_month_ends), "quarter signals", len(q_sigs), q_sigs[0], q_sigs[-1], flush=True)

con = duckdb.connect()
all_dates = [r[0] for r in con.execute(
    f"SELECT DISTINCT date FROM read_parquet('{PANEL.as_posix()}') WHERE date BETWEEN '2022-12-01' AND '2026-12-31' ORDER BY date").fetchall()]
start_i = all_dates.index("2022-12-30")
weekly_base = all_dates[start_i::5]
weekly = sorted(set(weekly_base) | q_set)
monthly = sorted(set(all_month_ends[:-1]))  # exclude 2026-12-31, no forward period
quarterly = sorted(q_set)
print("weekly", len(weekly), weekly[0], weekly[-1], "monthly", len(monthly), monthly[0], monthly[-1], "quarterly", len(quarterly), flush=True)

# all signal dates across grids
sig_all = sorted(set(weekly) | set(monthly) | set(quarterly))
con.register("sigs", pd.DataFrame({"date": sig_all}))
cols = ",".join("f." + c for c in FACTORS)
d_rev = con.execute(f"""
    SELECT f.date, f.code, f.eligible_ic, f.amount_20, f.industry, {cols}, f.close, f.fwd_5
    FROM read_parquet('{PANEL.as_posix()}') f JOIN sigs USING (date)
    WHERE f.eligible_ic = 1
""").df()
fm = con.execute(f"""
    SELECT f.date, f.code, f.float_mcap FROM read_parquet('{FM.as_posix()}') f JOIN sigs USING (date)
""").df()
d_rev = d_rev.merge(fm, on=["date", "code"], how="left")

# union of codes ever in the top-250 at any signal (for close prices)
top_codes = set()
for dt, g in d_rev.groupby("date", sort=False):
    x = pd.to_numeric(g["float_mcap"], errors="coerce")
    top_codes.update(g.loc[x.nlargest(UNIVERSE).index, "code"].astype(str))
print("top-250 union codes", len(top_codes), flush=True)
con.register("tc", pd.DataFrame({"code": sorted(top_codes)}))
px = con.execute(f"""
    SELECT f.date, f.code, f.close, f.fwd_1 FROM read_parquet('{PANEL.as_posix()}') f
    JOIN tc USING (code)
    WHERE f.date BETWEEN '2022-12-19' AND '2026-12-31'
""").df()
con.close()
px["date"] = px["date"].astype(str)
close_px = px.pivot(index="date", columns="code", values="close").sort_index()
close_px = close_px.reindex(sorted(set(close_px.index) | set([FINAL])))
close_px = close_px.ffill()
fwd1_px = px.pivot(index="date", columns="code", values="fwd_1").sort_index()
fwd1_px = fwd1_px.reindex(sorted(set(fwd1_px.index) | set([FINAL])))
fwd1_px = fwd1_px.reindex(close_px.index)
tot_idx = (1.0 + fwd1_px.fillna(0.0)).cumprod()
base_idx = tot_idx.shift(1)
base_idx.iloc[0] = 1.0
print("close panel", close_px.shape, "missing at final", int(close_px.loc[FINAL].isna().sum()), flush=True)

hs_con = sqlite3.connect(str(ROOT / "data/quant.db"))
hs_pd = pd.read_sql_query("SELECT date, close FROM index_daily WHERE index_code='000300' ORDER BY date", hs_con)
hs_con.close()
hs_pd["date"] = hs_pd["date"].astype(str)
hs = hs_pd.set_index("date")["close"].astype(float)

MONTH_END_SET = set(all_month_ends)


def signal_frame(sig, refresh="daily"):
    """Month-end signals use the official v6 monthly frame; other weekly
    reviews use the daily panel values at that date (same annual factors)."""
    if sig in MONTH_END_SET:
        return d_m[d_m.date == sig]
    if refresh == "monthly":
        ds = [m for m in all_month_ends if m <= sig]
        g = d_m[d_m.date == ds[-1]].copy()
        g["date"] = sig
        return g
    return d_rev[d_rev.date == sig]


def factor_set(sig):
    ds = [x for x in FH_DATES if x <= sig]
    fd = ds[-1]
    entries = FH[fd]
    return [{"factor": x["factor"], "sign": x["sign"], "weight": 1.0 / len(entries)} for x in entries], fd


def build_grid(review):
    if review == "weekly":
        sigs = weekly
    elif review == "monthly":
        sigs = monthly
    elif review == "quarterly":
        sigs = quarterly
    else:
        raise ValueError(review)
    out = []
    for k, sig in enumerate(sigs):
        end = sigs[k + 1] if k + 1 < len(sigs) else FINAL
        if sig >= FINAL:
            continue
        out.append((sig, end))
    return out


def cap_weight(rows, max_stock, max_ind):
    w = pd.to_numeric(rows["float_mcap"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if w.sum() <= 0:
        w = np.ones(len(rows), dtype=float)
    w = w / w.sum()
    inds = rows["industry"].astype(str).to_numpy()
    for _ in range(100):
        changed = False
        over = w > max_stock + 1e-12
        if over.any():
            excess = float((w[over] - max_stock).sum()); w[over] = max_stock
            free = w < max_stock - 1e-9
            if free.any():
                w[free] += excess * w[free] / w[free].sum(); changed = True
        sums = pd.Series(w).groupby(inds).sum()
        over_ind = sums[sums > max_ind + 1e-12]
        if len(over_ind):
            for name, tot in over_ind.items():
                mask = inds == name; w[mask] *= max_ind / tot
            excess = 1.0 - float(w.sum())
            free = ~pd.Series(inds).isin(over_ind.index).to_numpy()
            if excess > 1e-12 and free.any():
                w[free] += excess * w[free] / w[free].sum(); changed = True
        if not changed:
            break
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def cap_partial(retained_w, entrant_weights, g, max_stock, max_ind, max_count):
    """Keep retained weights, add entrants; respect caps where possible.

    Returns weights dict and diagnostics.  If retained weights already breach a
    cap, they are left as-is (reported as drift); entrants are only added while
    stock and industry caps have room.
    """
    w = {c: float(retained_w[c]) for c in retained_w}
    ents = dict(entrant_weights)
    inds = {c: str(g.loc[c, "industry"]) if c in g.index else "?" for c in list(w) + list(ents)}
    for c, x in list(ents.items()):
        if x <= 0:
            continue
        ind = inds[c]
        cur_ind = sum(v for k, v in w.items() if inds[k] == ind)
        room_ind = max_ind - cur_ind
        if room_ind <= 1e-12:
            continue
        x = min(x, max_stock, room_ind)
        if x <= 0:
            continue
        w[c] = w.get(c, 0.0) + x
    return w


def simulate(review="quarterly", B=60, reset="quarter", weight_mode="partial", profile="high",
             label="", enforce_caps=False, max_ind_cap=True, hold_n=HOLD_N, verbose=False,
             ret_mode="fwd1", replace="buffer", quarter_weight_reset=False, refresh="daily",
             blend=1.0):
    """Review frequency + replacement rule + weight rule.

    replace: 'buffer' keeps held names with rank <= B at non-reset reviews;
             'full' picks top-N at every review.
    reset:   'quarter'/'year' forces full top-N replacement + target weights on
             those dates; 'none' never forces it.
    weight_mode: 'target' resets all weights every review; 'partial' keeps
             retained positions' drifted weights and only trades dropouts.
    quarter_weight_reset: at quarter-end reviews reset weights to caps-based
             target weights for the (possibly buffered) target list.
    """
    cfg = PROFILES[profile]
    max_stock, max_ind = cfg["max_stock"], cfg["max_ind"]
    max_count = max(1, int(np.floor(max_ind * hold_n)))
    rows = []
    old_w = {}
    for k, (sig, end) in enumerate(build_grid(review)):
        selected, fd = factor_set(sig)
        g_all = signal_frame(sig, refresh=refresh)
        pool, picks = _score_and_select(
            g_all, sig, selected, universe_top=UNIVERSE, hold_n=hold_n,
            universe_col="float_mcap", neutralize_industry=False, apply_caps=True,
            max_stock_weight=max_stock, max_industry_weight=max_ind)
        if pool.empty:
            continue
        pool = pool.sort_values(["score", "float_mcap"], ascending=[False, False]).reset_index(drop=True)
        pool["rank"] = np.arange(1, len(pool) + 1)
        rank = dict(zip(pool["code"].astype(str), pool["rank"]))
        g = g_all.set_index("code")
        target_picks = picks["code"].astype(str).tolist()
        target_w = dict(zip(picks["code"].astype(str), picks["weight"].astype(float)))

        is_q = sig in q_set
        is_y = is_q and sig[5:7] == "12"
        is_full = False
        if not old_w:
            is_full = True
        elif reset == "quarter" and is_q:
            is_full = True
        elif reset == "year" and is_y:
            is_full = True

        if is_full or replace == "full":
            target = target_picks
        else:
            old_names = [c for c in old_w if c != "__cash__"]
            retained = [c for c in old_names if rank.get(c, 10**9) <= B]
            target = list(retained)
            ind_count = {}
            for c in retained:
                ind = str(g.loc[c, "industry"]) if c in g.index else "?"
                ind_count[ind] = ind_count.get(ind, 0) + 1
            for r in pool.itertuples():
                if len(target) >= hold_n:
                    break
                c = str(r.code)
                if c in target:
                    continue
                ind = str(r.industry)
                if ind_count.get(ind, 0) >= max_count:
                    continue
                target.append(c); ind_count[ind] = ind_count.get(ind, 0) + 1
            if len(target) < hold_n:
                # fill without count cap from pool
                for r in pool.itertuples():
                    if len(target) >= hold_n:
                        break
                    c = str(r.code)
                    if c not in target:
                        target.append(c)

        full_weight = (not old_w) or weight_mode == "target" or (
            weight_mode != "blend" and (is_full or (quarter_weight_reset and is_q)))
        if full_weight:
            if target == target_picks:
                new_w = dict(target_w)
            else:
                w = cap_weight(g.reindex(target), max_stock, max_ind)
                new_w = dict(zip(target, w))
        elif weight_mode == "blend":
            if target == target_picks:
                tgt_w = dict(target_w)
            else:
                w = cap_weight(g.reindex(target), max_stock, max_ind)
                tgt_w = dict(zip(target, w))
            keys = set(old_w) | set(tgt_w)
            new_w = {c: (1.0 - float(blend)) * float(old_w.get(c, 0.0)) + float(blend) * float(tgt_w.get(c, 0.0))
                     for c in keys}
            new_w = {c: v for c, v in new_w.items() if v > 1e-12 or c == "__cash__"}
            tot = sum(new_w.values())
            if tot > 0:
                new_w = {c: v / tot for c, v in new_w.items()}
        else:
            old_names = [c for c in old_w if c != "__cash__"]
            retained = [c for c in old_names if c in set(target)]
            retained_set = set(retained)
            dropped = [c for c in old_names if c not in retained_set]
            entrants = [c for c in target if c not in old_w]
            sold_w = sum(old_w[c] for c in dropped) + float(old_w.get("__cash__", 0.0))
            ent_raw = pd.to_numeric(g.reindex(entrants)["float_mcap"], errors="coerce").fillna(0.0) if entrants else pd.Series(dtype=float)
            if ent_raw.sum() <= 0:
                ent_raw = pd.Series(1.0, index=entrants)
            ent_w = {c: float(sold_w * x / ent_raw.sum()) for c, x in ent_raw.items()} if entrants else {}
            new_w = {c: float(old_w[c]) for c in retained}
            inds = {c: str(g.loc[c, "industry"]) if c in g.index else "?" for c in target}
            for c in [c for c in target if c in ent_w]:
                x = ent_w[c]
                ind = inds[c]
                cur_ind = sum(v for kk, v in new_w.items() if inds.get(kk) == ind)
                room_ind = max_ind - cur_ind
                if room_ind <= 1e-12:
                    continue
                x = min(x, max_stock, room_ind)
                if x > 0:
                    new_w[c] = new_w.get(c, 0.0) + x
            # invest residual in existing positions up to caps; otherwise cash
            tot = sum(new_w.values())
            if tot < 1.0 - 1e-9:
                residual = 1.0 - tot
                for c in list(new_w):
                    ind = inds.get(c, "?")
                    cur_ind = sum(v for kk, v in new_w.items() if inds.get(kk) == ind)
                    room = min(max_stock - new_w[c], max_ind - cur_ind)
                    if room > 0:
                        add = min(room, residual); new_w[c] += add; residual -= add
                    if residual <= 1e-9:
                        break
                if residual > 1e-9:
                    new_w["__cash__"] = residual
            tot = sum(new_w.values())
            if abs(tot - 1.0) > 1e-9:
                for c in new_w:
                    new_w[c] /= tot
        # turnover: old drifted weights (or empty first period) vs new target weights
        turnover, cost = _turnover_cost(old_w, new_w)
        # returns over interval: daily fwd_1 compounded (total return) or close ratio
        if ret_mode == "fwd1":
            p0 = base_idx.loc[sig] if sig in base_idx.index else None
            p1 = base_idx.loc[end] if end in base_idx.index else None
        else:
            p0 = close_px.loc[sig] if sig in close_px.index else None
            p1 = close_px.loc[end] if end in close_px.index else None
        rets = {}
        miss = 0
        for c in new_w:
            if c == "__cash__":
                rets[c] = 0.0
                continue
            if p0 is not None and p1 is not None and c in p0.index and c in p1.index and np.isfinite(p0[c]) and np.isfinite(p1[c]) and p0[c] > 0:
                rets[c] = float(p1[c] / p0[c] - 1.0)
            else:
                rets[c] = 0.0; miss += 1
        gross = float(sum(new_w[c] * rets[c] for c in new_w))
        net = (1 + gross) * (1 - cost) - 1
        net2 = (1 + gross) * (1 - 2 * cost) - 1
        ind_w = {}
        for c, v in new_w.items():
            if c == "__cash__":
                continue
            ind = str(g.loc[c, "industry"]) if c in g.index else "?"
            ind_w[ind] = ind_w.get(ind, 0.0) + float(v)
        max_ind_obs = max(ind_w.values()) if ind_w else 0.0
        # HS300 and pool returns
        hs_r = float(hs.get(end, np.nan) / hs.get(sig, np.nan) - 1.0) if sig in hs.index and end in hs.index else np.nan
        pool_codes = g.sort_values("float_mcap", ascending=False).head(UNIVERSE).index.astype(str)
        pr = []
        for c in pool_codes:
            if c in p0.index and c in p1.index and np.isfinite(p0[c]) and np.isfinite(p1[c]) and p0[c] > 0:
                pr.append(float(p1[c] / p0[c] - 1.0))
        pool_r = float(np.mean(pr)) if pr else 0.0
        rows.append({"sig": sig, "end": end, "year": str(end[:4]), "net": net, "net_stress2": net2,
                     "hs300": hs_r, "pool": pool_r, "turnover": turnover, "cost": cost,
                     "exposure": 1.0, "n": len([c for c in new_w if c != "__cash__"]),
                     "n_new": len([c for c in new_w if c != "__cash__" and c not in old_w]),
                     "n_drop": len([c for c in old_w if c != "__cash__" and c not in new_w]), "full": int(is_full),
                     "max_w": max([v for c, v in new_w.items() if c != "__cash__"] or [0.0]),
                     "max_ind_w": max_ind_obs, "cap_breach": int(max_ind_obs > max_ind + 1e-6),
                     "cash": float(new_w.get("__cash__", 0.0)), "missing": miss})
        # drift weights to end for next period
        old_w = {}
        for c, w in new_w.items():
            if c == "__cash__":
                old_w[c] = w
            else:
                old_w[c] = w * (1.0 + rets[c]) / (1.0 + gross) if (1.0 + gross) > 0 else w
    r = pd.DataFrame(rows)
    if r.empty:
        return None
    years = (pd.Timestamp(r.end.iloc[-1]) - pd.Timestamp(r.sig.iloc[0])).days / 365.25
    ppy = len(r) / years
    m = _metrics(r, ppy); val = _metrics(r[r.year == "2023"], ppy); post = _metrics(r[r.year.astype(int) >= 2024], ppy)
    m2 = _metrics(r, ppy, cost_mult=2.0)
    boot = _block_bootstrap_p((r.net - r.hs300).to_numpy(), block=4 if review == "weekly" else max(1, len(r) // 4))
    out = {"label": label, "review": review, "B": B, "reset": reset, "weight_mode": weight_mode,
           "replace": replace, "quarter_weight_reset": bool(quarter_weight_reset), "blend": float(blend),
           "profile": profile, "rows": len(r), "cagr": m.get("cagr"), "total": m.get("total"),
           "sharpe": m.get("sharpe"), "mdd": m.get("mdd"), "ex_hs": m.get("excess_hs_mean"),
           "t_hs": m.get("excess_hs_t"), "turnover": m.get("avg_turnover"), "cost": m.get("total_cost"),
           "cagr_stress2": m2.get("cagr"), "sharpe_stress2": m2.get("sharpe"),
           "val23": val.get("total"), "post": post.get("total"), "boot": boot,
           "avg_new": round(float(r.n_new.mean()), 2), "avg_drop": round(float(r.n_drop.mean()), 2),
           "full_resets": int(r.full.sum()), "max_w_obs": round(float(r.max_w.max()), 4),
           "max_ind_obs": round(float(r.max_ind_w.max()), 4), "cap_breach_periods": int(r.cap_breach.sum()),
           "avg_cash": round(float(r.cash.mean()), 4), "missing": int(r.missing.sum()),
           "yearly": {k: round(float((1 + gg.net).prod() - 1), 4) for k, gg in r.groupby("year")}}
    print(json.dumps(out, ensure_ascii=False), flush=True)
    out = dict(out)
    out["sub_2023_24"] = round(float((1 + r[r.year.astype(int) <= 2024].net).prod() - 1), 4)
    out["sub_2025_26"] = round(float((1 + r[r.year.astype(int) >= 2025].net).prod() - 1), 4)
    RESULTS.append(out)
    return out, r


_QUARTER_TARGET_CACHE: dict[str, dict[str, dict[str, float]]] = {}


def _quarterly_targets(profile: str) -> dict[str, dict[str, float]]:
    """Quarterly top-N target weights for the execution-transition engine."""
    if profile in _QUARTER_TARGET_CACHE:
        return _QUARTER_TARGET_CACHE[profile]
    cfg = PROFILES[profile]
    out: dict[str, dict[str, float]] = {}
    for sig, _end in build_grid("quarterly"):
        selected, _fd = factor_set(sig)
        g = signal_frame(sig)
        _pool, picks = _score_and_select(
            g, sig, selected, universe_top=UNIVERSE, hold_n=HOLD_N,
            universe_col="float_mcap", neutralize_industry=False, apply_caps=True,
            max_stock_weight=cfg["max_stock"], max_industry_weight=cfg["max_ind"])
        out[sig] = {str(c): float(w) for c, w in zip(picks["code"], picks["weight"])}
    _QUARTER_TARGET_CACHE[profile] = out
    return out


def simulate_execution_transition(profile="high", duration=1, delay=0, label=""):
    """Daily execution of a quarterly target: trade 1/duration of the gap each day.

    The target is fixed at the quarterly signal.  After `delay` trading days
    without trading, weights are interpolated linearly from the first execution
    day's close to the target over `duration` trading days.  Returns are daily
    fwd_1 total returns; costs are charged on every daily trade.
    """
    targets = _quarterly_targets(profile)
    dates = [d for d in all_dates if d >= "2022-12-30"]
    if dates[-1] != FINAL:
        dates = dates + [FINAL]
    base_daily = base_idx.reindex(dates).ffill().fillna(1.0)
    w: dict[str, float] = {}
    pending = None
    rows = []
    first_sig = dates[0]
    for i, d in enumerate(dates[:-1]):
        nxt = dates[i + 1]
        turnover, cost = 0.0, 0.0
        if d in targets:
            if d == first_sig:
                target = dict(targets[d])
                turnover, cost = _turnover_cost(w, target)
                w = target
                pending = None
            else:
                pending = {"target": dict(targets[d]), "start": None, "j": 0,
                           "N": max(1, int(duration)), "delay_left": max(0, int(delay))}
        if pending is not None:
            if pending["delay_left"] > 0:
                pending["delay_left"] -= 1
            else:
                if pending["start"] is None:
                    pending["start"] = dict(w)
                j = pending["j"] + 1
                p0, p1 = pending["start"], pending["target"]
                keys = set(p0) | set(p1)
                sched = {c: p0.get(c, 0.0) + (j / pending["N"]) * (p1.get(c, 0.0) - p0.get(c, 0.0)) for c in keys}
                sched = {c: v for c, v in sched.items() if v > 1e-12}
                tot = sum(sched.values())
                if tot > 0:
                    sched = {c: v / tot for c, v in sched.items()}
                turnover, cost = _turnover_cost(w, sched)
                w = sched
                pending["j"] = j
                if j >= pending["N"]:
                    pending = None
        # daily total return from close of d to close of nxt
        r = {}
        miss = 0
        for c in w:
            if c in base_daily.columns and np.isfinite(base_daily.at[d, c]) and np.isfinite(base_daily.at[nxt, c]) and base_daily.at[d, c] > 0:
                r[c] = float(base_daily.at[nxt, c] / base_daily.at[d, c] - 1.0)
            else:
                r[c] = 0.0
                miss += 1
        gross = float(sum(w[c] * r[c] for c in w))
        net = (1.0 + gross) * (1.0 - cost) - 1.0
        rows.append({"date": d, "end": nxt, "gross": gross, "net": net, "turnover": turnover, "cost": cost,
                     "n": len(w), "missing": miss})
        w = {c: w[c] * (1.0 + r[c]) / (1.0 + gross) for c in w} if (1.0 + gross) > 0 else dict(w)
    r = pd.DataFrame(rows)
    years = (pd.Timestamp(r["end"].iloc[-1]) - pd.Timestamp(r["date"].iloc[0])).days / 365.25
    nav = (1.0 + r["net"]).cumprod()
    total = float(nav.iloc[-1] - 1.0)
    cagr = float(nav.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else np.nan
    vol = float(r["net"].std(ddof=1) * np.sqrt(252.0)) if len(r) > 1 else np.nan
    sharpe = float(r["net"].mean() * 252.0 / vol) if vol and vol > 0 else None
    mdd = float((nav / np.maximum.accumulate(nav) - 1.0).min())
    year = r["end"].str[:4]
    hs_start = float(hs.loc[dates[0]]) if dates[0] in hs.index else np.nan
    hs_end = float(hs.loc[dates[-1]]) if dates[-1] in hs.index else np.nan
    out = {
        "label": label, "profile": profile, "duration": int(duration), "delay": int(delay),
        "rows": len(r), "cagr": round(cagr, 4), "total": round(total, 4), "vol": round(vol, 4) if np.isfinite(vol) else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None, "mdd": round(mdd, 4),
        "turnover_total": round(float(r["turnover"].sum()), 3), "total_cost": round(float(r["cost"].sum()), 4),
        "avg_daily_turnover": round(float(r["turnover"].mean()), 5), "missing": int(r["missing"].sum()),
        "hs300_total": round(float(hs_end / hs_start - 1.0), 4) if np.isfinite(hs_start) and np.isfinite(hs_end) else None,
        "yearly": {str(k): round(float((1.0 + g["net"]).prod() - 1.0), 4) for k, g in r.groupby(year)},
    }
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def run_transition():
    execution = []
    print("## execution transition (quarterly target, daily partial trading)", flush=True)
    for duration, delay in [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (10, 0), (20, 0), (40, 0),
                            (10, 5), (10, 20), (20, 10), (20, 20)]:
        execution.append(simulate_execution_transition(
            profile="high", duration=duration, delay=delay, label=f"exec_N{duration}_D{delay}"))
    for duration, delay in [(1, 0), (20, 0)]:
        execution.append(simulate_execution_transition(
            profile="balanced", duration=duration, delay=delay, label=f"exec_bal_N{duration}_D{delay}"))

    fractional = []
    print("## fractional review (blend toward target)", flush=True)
    specs = [
        ("weekly_full", dict(review="weekly", B=30, replace="full"), [0.25, 0.5, 0.75, 1.0]),
        ("weekly_B45", dict(review="weekly", B=45, replace="buffer"), [0.25, 0.5, 0.75, 1.0]),
        ("monthly_B60", dict(review="monthly", B=60, replace="buffer"), [0.25, 0.5, 0.75, 1.0]),
        ("quarterly_B35", dict(review="quarterly", B=35, replace="buffer"), [0.25, 0.5, 0.75, 1.0]),
    ]
    for name, kw, alphas in specs:
        for alpha in alphas:
            out, r = simulate(weight_mode="blend", blend=alpha, reset="none", profile="high",
                              label=f"{name}_a{alpha}", **kw)
            if out is None:
                continue
            row = dict(out)
            y = row.get("yearly", {})
            row["sub_2023_24"] = round((1 + y.get("2023", 0.0)) * (1 + y.get("2024", 0.0)) - 1, 4)
            row["sub_2025_26"] = round((1 + y.get("2025", 0.0)) * (1 + y.get("2026", 0.0)) - 1, 4)
            fractional.append(row)

    payload = {
        "schema": "composite_enhance_transition_v1",
        "generated_at": str(pd.Timestamp.now(tz="Asia/Shanghai")),
        "source": "research-only transition / partial-rebalance study; v6 factor sets and construction caps",
        "caveats": [
            "Exact total returns: quarterly/daily execution uses daily fwd_1 compounded from signal-day close; review blends use exact interval total returns.",
            "Execution transition: first signal builds target instantly for every duration; subsequent quarterly targets are traded linearly over `duration` trading days after `delay` trading days. Costs are charged on every daily trade.",
            "Fractional review: each review moves `alpha` of the way from current drifted weights to target weights; alpha=1 is the target-weight baseline.",
            "No clean OOS; many duration/delay/alpha combinations were inspected on 2023-2026. Results are research sensitivities, not validated strategies.",
            "Daily-transition drawdown is a daily NAV MDD; review-blend drawdown is review-frequency NAV-point MDD. Not directly comparable.",
        ],
        "execution_transition": execution,
        "fractional_review": fractional,
    }
    out_path = ROOT / "reports" / "composite_enhance_transition.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out_path, "execution", len(execution), "fractional", len(fractional), flush=True)


def validate():
    from pathlib import Path
    sel_csv = pd.read_csv(ROOT / "reports/composite_enhance_v6_selections.csv")
    sh = sel_csv[(sel_csv["profile"] == "high") & (sel_csv["cycle"] == "quarterly")]
    ok = 0; tot = 0
    for _, row in sh.iterrows():
        sig = str(row["signal_date"])
        selected, fd = factor_set(sig)
        g = signal_frame(sig)
        pool, picks = _score_and_select(g, sig, selected, universe_top=UNIVERSE, hold_n=HOLD_N,
                                        universe_col="float_mcap", neutralize_industry=False,
                                        apply_caps=True, max_stock_weight=0.20, max_industry_weight=0.80)
        official_picks = row["picks"]
        official_w = json.loads(row["weights"]) if isinstance(row["weights"], str) else row["weights"]
        off = official_picks.split("|") if isinstance(official_picks, str) else list(official_picks)
        got = picks["code"].astype(str).tolist()
        tot += 1
        same = set(off) == set(got)
        ok += int(same)
        if not same:
            print("DIFF", sig, "off", off, "got", got, flush=True)
        else:
            wdiff = max(abs(float(official_w.get(c, 0)) - float(picks.set_index("code").loc[c, "weight"])) for c in off)
            if wdiff > 1e-8:
                print("WDIFF", sig, wdiff, flush=True)
    print("validate quarterly_high picks", ok, "/", tot, flush=True)


def run_batch():
    print("## BASELINE (corrected exact total return, drift-aware turnover)", flush=True)
    simulate("quarterly", B=30, reset="quarter", weight_mode="target", replace="full",
             profile="high", label="q_full_target")
    simulate("quarterly", B=30, reset="quarter", weight_mode="target", replace="full",
             profile="balanced", label="qbal_full_target")
    simulate("monthly", B=30, reset="none", weight_mode="target", replace="full",
             profile="high", label="m_full_target")
    simulate("weekly", B=30, reset="none", weight_mode="target", replace="full",
             profile="high", label="w_full_target")

    print("## QUARTERLY review: buffer replacement", flush=True)
    for B in [30, 35, 40, 45, 60, 90]:
        simulate("quarterly", B=B, reset="none", weight_mode="partial", replace="buffer",
                 profile="high", label=f"q_B{B}_partial")
        simulate("quarterly", B=B, reset="none", weight_mode="target", replace="buffer",
                 profile="high", label=f"q_B{B}_target")
    for B in [30, 45, 60]:
        simulate("quarterly", B=B, reset="none", weight_mode="partial", replace="buffer",
                 quarter_weight_reset=True, profile="high", label=f"q_B{B}_partial_qwreset")

    print("## MONTHLY review: buffer replacement, no forced quarter reset", flush=True)
    for B in [30, 45, 60, 90]:
        simulate("monthly", B=B, reset="none", weight_mode="partial", replace="buffer",
                 profile="high", label=f"m_B{B}_partial")
        simulate("monthly", B=B, reset="none", weight_mode="target", replace="buffer",
                 profile="high", label=f"m_B{B}_target")
    print("## MONTHLY review: buffer, forced quarter full reset", flush=True)
    for B in [45, 60]:
        simulate("monthly", B=B, reset="quarter", weight_mode="partial", replace="buffer",
                 profile="high", label=f"mq_B{B}_partial")

    print("## WEEKLY review: buffer replacement, no forced quarter reset", flush=True)
    for B in [30, 45, 60, 90, 120]:
        simulate("weekly", B=B, reset="none", weight_mode="partial", replace="buffer",
                 profile="high", label=f"w_B{B}_partial")
    for B in [45, 60, 70, 90, 100]:
        simulate("weekly", B=B, reset="none", weight_mode="target", replace="buffer",
                 profile="high", label=f"w_B{B}_target")
    print("## WEEKLY review: buffer, forced quarter full reset", flush=True)
    for B in [45, 60, 90]:
        simulate("weekly", B=B, reset="quarter", weight_mode="partial", replace="buffer",
                 profile="high", label=f"wq_B{B}_partial")
    print("## WEEKLY review: full top30 selection, partial trading (only trade changes)", flush=True)
    simulate("weekly", B=30, reset="none", weight_mode="partial", replace="full",
             profile="high", label="w_full_partialtrading")

    print("## BALANCED", flush=True)
    for B in [30, 45, 60, 90]:
        simulate("quarterly", B=B, reset="none", weight_mode="partial", replace="buffer",
                 profile="balanced", label=f"qbal_B{B}_partial")
        simulate("quarterly", B=B, reset="none", weight_mode="target", replace="buffer",
                 profile="balanced", label=f"qbal_B{B}_target")
    for B in [45, 60, 90]:
        simulate("weekly", B=B, reset="none", weight_mode="partial", replace="buffer",
                 profile="balanced", label=f"wbal_B{B}_partial")
        simulate("weekly", B=B, reset="quarter", weight_mode="partial", replace="buffer",
                 profile="balanced", label=f"wqbal_B{B}_partial")
    simulate("weekly", B=90, reset="none", weight_mode="target", replace="buffer",
             profile="balanced", label="wbal_B90_target")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if mode == "validate":
        validate()
    elif mode == "transition":
        run_transition()
    else:
        hold_b = HOLD_N
        run_batch()
        payload = {
            "schema": "composite_enhance_buffer_v1",
            "generated_at": str(pd.Timestamp.now(tz="Asia/Shanghai")),
            "source": "research-only buffer / partial-rebalance study; factor sets from v6",
            "caveats": [
                "Exact total return: daily fwd_1 compounded over the exact interval; same annual factor sets and construction caps as v6.",
                "Baseline q_full_target uses drift-aware turnover and gives 24.80% CAGR; official v6 target-weight turnover gives 24.82%. The buffer table should be compared within this engine.",
                "mdd here is drawdown at review-frequency NAV points (weekly / monthly / quarterly), not v6 mdd_monthly_path; they are not directly comparable.",
                "Many buffer sizes and review frequencies were explored on the same 2023-2026 sample; no clean OOS, no DSR/trial penalty, not a validated strategy.",
                "Pure partial (weights not reset) and target-weight buffer runs are both reported; pure partial often has lower turnover but weaker returns.",
                "Partial variants may show small cap breaches from drift; target-weight variants respect caps at rebalance.",
            ],
            "variants": {x["label"]: x for x in RESULTS},
        }
        out_path = ROOT / "reports" / "composite_enhance_buffer.json"
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved", out_path, "variants", len(RESULTS), flush=True)
