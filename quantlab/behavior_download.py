"""Fetch the three immutable event streams for the May 2026 replay."""
import hashlib
import requests
from .book_history import ROOT, REPO, REV

DIGESTS = {
    "SHOrder": "c4eb238c2a0b072f716b1723a1efa1b77d820b708955619a73136895c005ff34",
    "SZOrder": "2162079530e7026feb766a88af8dcd67b87d5c87c7e0312068d710891f335e17",
    "Transaction": "e4ad4ad45b4dd2b23d19f1158cd859ba91400aefdc724eb1d3f96f46d3f3e43b",
}


def valid(path,digest):
    if not path.exists():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()==digest


def download():
    for name, digest in DIGESTS.items():
        path = ROOT/"TickData"/(name+".parquet")
        path.parent.mkdir(parents=True,exist_ok=True)
        if valid(path,digest):
            continue
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/TickData/{path.name}"
        tmp = path.with_suffix(".tmp")
        with requests.get(url,stream=True,timeout=120) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1024*1024):
                    f.write(chunk)
        if not valid(tmp,digest):
            raise ValueError(f"{name} 校验失败")
        tmp.replace(path)


if __name__=="__main__":
    download()
