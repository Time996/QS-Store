"""Shared daily cross-sectional diagnostics for full-A panels."""
import pandas as pd


def daily_ic(con, factor, minimum=100):
    # Rank both variables on exactly the same pairs, including average ties.
    col = '"' + factor.replace('"', '""') + '"'
    return con.execute(f"""
        WITH pairs AS (
            SELECT date, {col} AS x, fwd_t1 AS y FROM base
            WHERE isfinite({col}) AND isfinite(fwd_t1)
        ), ranks AS (
            SELECT date,
                rank() OVER (PARTITION BY date ORDER BY x)
                  + (count(*) OVER (PARTITION BY date,x)-1)/2.0 AS rx,
                rank() OVER (PARTITION BY date ORDER BY y)
                  + (count(*) OVER (PARTITION BY date,y)-1)/2.0 AS ry
            FROM pairs
        )
        SELECT date, corr(rx,ry) AS ic, count(*) AS n FROM ranks
        GROUP BY date HAVING count(*) >= ? AND min(rx)<max(rx) AND min(ry)<max(ry)
        ORDER BY date
    """, [minimum]).df()


def summarize(factor, daily):
    ic = daily.ic
    sd = ic.std()
    ratio = ic.mean() / sd if sd > 1e-12 else None
    rec = dict(factor=factor, n_days=len(ic), avg_n=round(daily.n.mean()) if len(ic) else None,
               mean_ic=ic.mean(), std_ic=sd, icir=ratio,
               t_stat=ratio * len(ic)**0.5 if ratio is not None else None,
               positive_rate=(ic > 0).mean())
    for year, group in ic.groupby(daily.date.astype(str).str[:4]):
        rec[f"ic_{year}"] = group.mean()
    return rec
