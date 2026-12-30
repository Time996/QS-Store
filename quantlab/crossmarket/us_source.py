"""Pinned Kenneth French return tables. Do not redistribute portfolio histories."""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

from . import END, REPORT

MANIFEST = REPORT / "us_manifest.csv"
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
# Inclusive lags in return periods (oldest, newest). The filename 1_0 means 1-1.
LAGS = {"1_0": ((1, 1), (20, 1)), "12_2": ((12, 2), (250, 21)), "60_13": ((60, 13), (1250, 251))}
DECILES = ["Lo PRIOR", *(f"PRIOR {i}" for i in range(2, 10)), "Hi PRIOR"]
SIZE = [f"ME{i} PRIOR{j}" for i in range(1, 6) for j in range(1, 6)]
SIZE[0], SIZE[4], SIZE[20], SIZE[24] = "SMALL LoPRIOR", "SMALL HiPRIOR", "BIG LoPRIOR", "BIG HiPRIOR"


def _archive(cache, spec, download):
    name = spec["file"]
    if Path(name).name != name or spec["url"] != BASE + name:
        raise ValueError("Unexpected French archive location")
    path = Path(cache) / name
    if download and not path.exists():
        import requests
        with requests.get(spec["url"], timeout=30) as response:
            response.raise_for_status()
            data = response.content
    else:
        data = path.read_bytes()
    if len(data) != int(spec["bytes"]) or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"Release mismatch for {name}. The library updates history. Supply the original ZIP.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        member, = archive.infolist()
        return archive.read(member).decode("latin1").splitlines()


def _table(lines, header, columns, daily):
    if [s.strip() for s in lines[header].split(",")] != ["", *columns]:
        raise ValueError("Unexpected order of French portfolios")
    stop = header + 1
    while stop < len(lines) and lines[stop].strip():
        stop += 1
    raw = lines[header + 1:stop]
    if not raw or any(row.count(",") != len(columns) for row in raw):
        raise ValueError("Empty or malformed return table")
    df = pd.read_csv(io.StringIO("\n".join(raw)), header=None, index_col=0, dtype=str)
    dates = df.index.astype(str).str.strip()
    fmt = "%Y%m%d" if daily else "%Y%m"
    if not dates.str.fullmatch(r"\d{8}" if daily else r"\d{6}").all():
        raise ValueError("Unexpected date frequency")
    df.index = pd.to_datetime(dates, format=fmt)
    if not daily:
        df.index += pd.offsets.MonthEnd(0)
    df.columns = columns
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError("Duplicate or unordered French observations")
    return df.astype(float).replace([-99.99, -999.0], np.nan) / 100


def parse_archive(lines, spec):
    """Read only the desired return sections, excluding annual and characteristics tables."""
    daily = spec["sample"] == "daily"
    kind = "Daily" if daily else "Monthly"
    horizon = spec["horizon"]
    if f"{spec['vintage']} CRSP database" not in lines[0]:
        raise ValueError("Unexpected vintage")
    if horizon == "market":
        header = next(i for i, s in enumerate(lines) if s.strip() == ",Mkt-RF,SMB,HML,RF")
        ff = _table(lines, header, ["Mkt-RF", "SMB", "HML", "RF"], daily)
        result = pd.DataFrame({"market": ff["Mkt-RF"] + ff.RF, "rf": ff.RF})
    else:
        intro = " ".join(lines[:8])
        lag = re.search(r"PRIOR_RET is from -\s*(\d+) to -\s*(\d+)", intro)
        if (f"constructed {kind.lower()}" not in intro or lag is None
                or tuple(map(int, lag.groups())) != LAGS[horizon][int(daily)]):
            raise ValueError("Wrong frequency or prior return horizon")
        size = spec["sample"] == "size"
        parts = []
        for weight, label in [("VW", "Value"), ("EW", "Equal")]:
            if size and weight == "EW":
                continue
            # Source spelling varies, including 'Aerage Value Weighted Returns'.
            pattern = re.compile(rf"{label} Weight(?:ed)? Returns -- {kind}$")
            hits = [i + 1 for i, s in enumerate(lines) if pattern.search(s.strip())]
            if len(hits) != 1:
                raise ValueError(f"Missing or ambiguous {kind} {weight} section")
            df = _table(lines, hits[0], SIZE if size else DECILES, daily)
            if size:
                df.columns = [f"{horizon}_ME{i}_Q{j}" for i in range(1, 6) for j in range(1, 6)]
            else:
                df.columns = [f"{horizon}_{weight}_D{j}" for j in range(1, 11)]
            if parts and not df.index.equals(parts[0].index):
                raise ValueError("Different VW and EW calendars")
            parts.append(df)
        result = pd.concat(parts, axis=1)
    fmt = "%Y%m%d" if daily else "%Y%m"
    if (result.index[0].strftime(fmt) != spec["first"] or result.index[-1].strftime(fmt) != spec["last"]
            or len(result) != int(spec["observations"])):
        raise ValueError("Wrong observation interval")
    return result


def load_panel(cache, frequency="daily", *, size_cache=None, download=False, cutoff=END):
    """Validated daily / monthly deciles or monthly size intersections, expressed as fractions."""
    if frequency not in ("monthly", "daily", "size"):
        raise ValueError("Unknown sample")
    frames = {}
    with MANIFEST.open(encoding="utf8") as handle:
        for spec in csv.DictReader(handle):
            sample = "monthly" if frequency == "size" and spec["horizon"] == "market" else frequency
            if sample == spec["sample"]:
                folder = size_cache if sample == "size" and size_cache is not None else cache
                lines = _archive(folder, spec, download)
                frames[spec["horizon"]] = parse_archive(lines, spec)
    if set(frames) != {"market", *LAGS}:
        raise ValueError("Incomplete source list")
    # The size panel has empty portfolios through 1938. Start at the next decade.
    first = "1940-01-01" if frequency == "size" else "1931-01-01"
    panel = common_panel(frames, first, cutoff)
    panel.attrs["frequency"] = frequency
    return panel


def common_panel(frames, first, cutoff):
    """The market calendar is authoritative. Never patch a missing return with cash."""
    blocks = [frame.loc[first:pd.Timestamp(cutoff)] for frame in frames.values()]
    dates = blocks[0].index
    if not len(dates) or any(not dates.equals(b.index) for b in blocks[1:]):
        raise ValueError("Inconsistent common trading calendar")
    months = dates.to_period("M").unique()
    if not months.equals(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("Non-contiguous months")
    panel = pd.concat(blocks, axis=1, verify_integrity=True)
    if not np.isfinite(panel.to_numpy()).all() or (panel <= -1).any().any():
        raise ValueError("Missing or non-compoundable return")
    return panel
