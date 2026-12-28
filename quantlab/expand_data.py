from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
import duckdb

ROOT=Path(__file__).resolve().parents[1]/'data/research/expanded'
BASE='https://huggingface.co/datasets/qinglengfengbao/ashare-market-base/resolve/9000debd4042a5438a97e1b3a323156407213b55/base/'
SIZES={'daily':288733817,'valuation':315908654,'adj_factor':737338,'stock_basic':88722,'index_daily':511008}

def fetch(name):
    out=ROOT/(name+'.parquet')
    if not out.exists() or out.stat().st_size!=SIZES[name]:
        tmp=out.with_suffix('.tmp')
        with requests.get(BASE+out.name,stream=True,timeout=120) as r:
            r.raise_for_status()
            with tmp.open('wb') as f:
                for chunk in r.iter_content(1024**2):
                    f.write(chunk)
        if tmp.stat().st_size!=SIZES[name]:
            raise ValueError(name)
        tmp.replace(out)
    with duckdb.connect() as db:
        print(name,db.read_parquet(str(out)).limit(1).df().to_string(index=False),flush=True)

if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,SIZES))
