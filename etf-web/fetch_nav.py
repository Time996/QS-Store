"""Cache public Eastmoney fund disclosures locally without executing provider JS."""
import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'data/etf-history'


def codes():
    report = json.loads((ROOT/'reports/report_data.json').read_text())
    core = {x['symbol'] for x in report['snapshot']['candidates'] if x['asset_type']=='etf'}
    with (ROOT/'reports/full_market_scores.csv').open(encoding='utf-8-sig') as f:
        return sorted(core | {x['symbol'] for x in csv.DictReader(f) if x['asset_type']=='etf'})


def fetch(code, holdings=False):
    if not re.fullmatch('[0-9]{6}', code):
        raise ValueError(code)
    dest = CACHE/(code+('.html' if holdings else '.js'))
    if dest.exists():
        return
    for i in range(2):
        try:
            time.sleep(.4+i)
            url=f'{code}.html' if holdings else f'pingzhongdata/{code}.js'
            res=requests.get('https://fund.eastmoney.com/'+url,timeout=18)
            res.raise_for_status()
            if holdings and ('ccmx_'+code).encode() not in res.content:
                raise ValueError('holdings mismatch')
            if not holdings and not re.search(rb'fS_code\s*=\s*"'+code.encode()+rb'"',res.content):
                raise ValueError('fund code mismatch')
            tmp=dest.with_suffix('.tmp')
            tmp.write_bytes(res.content)
            tmp.replace(dest)
            return
        except (ValueError,requests.RequestException) as e:
            if i:
                print(code, str(e)[:90],flush=True)


if __name__=='__main__':
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,codes()))
        list(pool.map(lambda code:fetch(code, True),codes()))
    print(len(list(CACHE.glob('*.js'))),len(codes()))
