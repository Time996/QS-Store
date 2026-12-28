"""Public, immutable Parquet inputs. Verify content *before* materialising features."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
import time

import requests

MINUTES = "dwjoeikr/cn-ashare-1min"
REVISION = "872912736ee7ff2925d3cb4dc382838877505d9f"
HUB = "https://huggingface.co"


@dataclass(frozen=True)
class Object:
    repo: str
    revision: str
    name: str
    size: int
    sha: str

    def __post_init__(self):
        parts = PurePosixPath(self.name)
        if (not re.fullmatch("[0-9a-f]{40}", self.revision) or not re.fullmatch("[0-9a-f]{64}", self.sha)
                or not re.fullmatch(r"[\w.-]+/[\w.-]+", self.repo) or ".." in parts.parts
                or not re.fullmatch(r"[\w./=-]+\.parquet", self.name) or parts.is_absolute() or self.size <= 0):
            raise ValueError("Invalid source descriptor")

    @property
    def url(self):
        return f"{HUB}/datasets/{self.repo}/resolve/{self.revision}/{self.name}"

    @property
    def key(self):
        return self.name.removesuffix(".parquet").replace("/", "_")


def inventory(meta, repo=MINUTES, revision=REVISION):
    if meta.get("sha") != revision or meta.get("id") != repo:
        raise ValueError("Unexpected dataset or revision")
    rows = [Object(repo, revision, i["rfilename"], i["size"], i["lfs"]["sha256"])
            for i in meta["siblings"] if i["rfilename"].endswith(".parquet")]
    if not rows or len({r.key for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate file inventory")
    return rows


def manifest(repo=MINUTES, revision=REVISION):
    r = requests.get(f"{HUB}/api/datasets/{repo}/revision/{revision}", params={"blobs": "true"}, timeout=90)
    r.raise_for_status()
    return r.json()


def digest(path: Path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def fetch(item: Object, path: Path, tries=3):
    """No token, no partial success. A disk cache may contain other revisions."""
    if path.is_file() and path.stat().st_size == item.size and digest(path) == item.sha:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    for attempt in range(tries):
        try:
            with requests.get(item.url, stream=True, timeout=(15, 150)) as r:
                r.raise_for_status()
                h = sha256()
                with tmp.open("wb") as f:
                    for block in r.iter_content(2**20):
                        f.write(block)
                        h.update(block)
                        if f.tell() > item.size:
                            raise ValueError(f"Oversized download: {item.name}")
            if tmp.stat().st_size != item.size or h.hexdigest() != item.sha:
                raise ValueError(f"Checksum mismatch: {item.name}")
            tmp.replace(path)
            return path
        except requests.RequestException as exc:
            response = exc.response
            if (attempt + 1 == tries or (response is not None and response.status_code < 500
                                         and response.status_code not in (408, 429))):
                raise
            retry = response.headers.get("Retry-After", "") if response is not None else ""
            time.sleep(max(2 ** (attempt + 1), int(retry) if retry.isdigit() else 0))
        finally:
            tmp.unlink(missing_ok=True)
    raise ValueError("tries must be positive")


TRADES = "phields/a-share-l2-trades"
TRADE_REV = "15ed072d141cb7064e3bceea91e0cc4b8540e143"
TRADE_CALENDAR = Object(TRADES, TRADE_REV, "metadata/ticker_calendar.parquet", 3158578,
                        "016243367388004cf409dbda0af8a298696ffc8cdf598c1afe7421f29989599e")
