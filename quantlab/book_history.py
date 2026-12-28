"""Download public Mirro-Ex snapshots at a fixed revision."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time

import requests

ROOT = Path(__file__).resolve().parents[1]/"data/research/book"
REPO = "cooronxon/AShareTickData"
REV = "cf50faff46a1118524c83b386f32e47d710441f4"


def download():
    import duckdb
    response = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}", timeout=20)
    response.raise_for_status()
    names = [x["rfilename"] for x in response.json()["siblings"]
             if re.fullmatch(r"L1_snapshot/2026-05-\d\d/\d{6}\.XSH[EG]\.parquet",x["rfilename"])]
    if len(names) != 108:
        raise ValueError(f"历史样本清单异常 {len(names)}/108")

    def get(name):
        path = ROOT/name
        if path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                r = requests.get(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}",timeout=30)
                r.raise_for_status()
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(r.content)
                with duckdb.connect() as conn:
                    n, bad = conn.execute("""select count(*),count(*) filter(where
                        code is distinct from ? or ts is null or
                        strftime(epoch_ms(ts)+interval 8 hour,'%Y-%m-%d') <> ?)
                        from read_parquet(?)""",[path.stem,path.parent.name,str(tmp)]).fetchone()
                if not n or bad:
                    raise ValueError(name)
                tmp.replace(path)
                return
            except (requests.RequestException, duckdb.Error, ValueError):
                if attempt == 2:
                    return name
                time.sleep(2**attempt)

    with ThreadPoolExecutor(3) as pool:
        failed = list(filter(None,pool.map(get,names)))
    if failed:
        raise RuntimeError(f"未完成 {len(failed)} 个文件，重跑可续传 {failed[:3]}")


if __name__ == "__main__":
    download()
