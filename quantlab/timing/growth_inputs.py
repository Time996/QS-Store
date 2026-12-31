"""Input contracts for the 10:00 timing experiment."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from ..intraday.ingest import read_state
from ..intraday.sources import digest
from . import END, FIRST, PRIMARY
from .dual_clock import AM, aligned


def inputs(root, minutes):
    meta = json.loads((root / "inputs.json").read_text(encoding="utf8"))
    if meta["end"] != END.isoformat() or any(digest(root / f"{key}.parquet") != meta[key]
                                             for key in ("sessions", "style")):
        raise ValueError("Unexpected daily data or cutoff")
    info, market = read_state(minutes)
    del market
    if info["policy"]["revision"] != meta["minute_revision"]:
        raise ValueError("Changed minute input revision")
    files = []
    for key, expected in meta["files"].items():
        shard = minutes / "minutes" / f"{key}.parquet"
        if key not in info["shards"] or digest(shard) != expected:
            raise ValueError("Minute checksum mismatch")
        files.append(str(shard))
    style = pd.read_parquet(root / "style.parquet")
    if not style.index.is_monotonic_increasing or not style.index.is_unique or style.index[-1].date() != END:
        raise ValueError("Invalid market session index")
    return meta, style, ds.dataset(files, format="parquet")


def sessions(root, code, market, end):
    part = pd.read_parquet(root / "sessions.parquet", filters=[("code", "=", code)], use_threads=False)
    d = part.loc[code].loc[:end]
    if not d.index.equals(market.loc[:end].index):
        raise ValueError("Daily market calendar differs")
    return d


def morning_grid(tape, code, d, start=FIRST):
    """Read only 10:00 and the largest potential execution window. PM access is disabled."""
    symbol = ("SH" if code.startswith("6") else "SZ") + code
    mask = ((ds.field("symbol") == symbol) & (ds.field("date") >= pd.Timestamp(start).date())
            & (ds.field("date") <= d.index[-1].date()) & (ds.field("minute") >= 600)
            & (ds.field("minute") <= 625))
    columns = "symbol date minute open high low close shares flags".split()
    raw = tape.to_table(filter=mask, columns=columns, use_threads=False, fragment_readahead=1,
                        batch_readahead=1).to_pandas(use_threads=False)
    g = aligned(raw, d.index)
    dates = d.index >= start
    for t in (600, 606, 616):
        actual = g.price[dates, AM + t - 600]
        expected = d.loc[dates, f"px{t}"].to_numpy()
        if not np.allclose(actual, expected, rtol=0., atol=1e-8, equal_nan=True):
            raise ValueError(f"Observed prices disagree at {t}")
    return g


def frozen_primary(root, meta, d):
    """Verify the earlier network's warm-up and reconstruction without fitting it again."""
    from .comparison import policies, reference
    from .duration import targets
    from .train import YEARS

    years = d.index[d.index.year >= min(YEARS)]
    votes = reference(root, meta, years)
    check = targets(d, policies(votes.rename("net").to_frame(), d).net_trim)
    frozen = pd.read_parquet(root / "duration_weights.parquet")
    pd.testing.assert_frame_equal(check, frozen, check_exact=True)
    return frozen


def peer_windows(meta):
    from .deep_validate import variants

    for code, first, last, group in variants(meta):
        if last >= FIRST and code != PRIMARY:
            yield code, first, last, group


def frozen_peer(root, meta, d, code, first, last):
    from .alert_transfer import cached
    from .duration import targets
    from .risk_budget import threshold_signal
    from .trim_check import actionable

    vote = actionable(cached(root, meta, code, first, last), d)
    return targets(d, threshold_signal(vote))
