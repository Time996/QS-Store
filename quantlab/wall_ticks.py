"""Extract 002130 from the pinned public calendar. Read only needed Parquet ranges."""
import argparse
from datetime import date
from concurrent.futures import ThreadPoolExecutor, as_completed
from tempfile import TemporaryFile
import io
import time
import requests
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from .public_sample import ROOT, TRADES

BASE = 'https://huggingface.co/datasets/phields/'+TRADES+'/'
OUT = ROOT/'002130'


def get(session,url,spec):
    for retry in range(3):
        try:
            with session.get(url, headers={'Range':'bytes='+spec},stream=True,timeout=55) as r:
                if r.status_code==404:
                    raise FileNotFoundError(url)
                if r.status_code!=206:
                    raise ValueError(str(r.status_code))
                span,total=r.headers['Content-Range'].split()[1].split('/')
                a,b=map(int,span.split('-'))
                if not spec.startswith('-') and span!=spec:
                    raise ValueError('Range mismatch')
                buf=r.content
                if len(buf)!=b-a+1:
                    raise ValueError('Truncated response')
                return a,int(total),buf
        except (requests.RequestException,ValueError):
            if retry==2:
                raise
            time.sleep(2**retry)


def offset(col):
    return col.dictionary_page_offset or col.data_page_offset


def part(session,url,remaining):
    a,size,tail=get(session,url,'-131072')
    meta=pq.read_metadata(io.BytesIO(tail))
    candidates=[]
    for i in range(meta.num_row_groups):
        g=meta.row_group(i)
        s=g.column(0).statistics
        if s.min<='002130'<=s.max:
            candidates.append(i)
    with TemporaryFile() as f:
        f.write(b'PAR1')
        f.seek(a)
        f.write(tail)
        f.flush()
        reader=pq.ParquetFile(f,metadata=meta,pre_buffer=False)
        for i in candidates:
            g=meta.row_group(i)
            first=g.column(0)
            last=g.column(g.num_columns-1)
            start=offset(first)
            stop=offset(last)+last.total_compressed_size
            def load(x,y):
                pos,_,data=get(session,url,f'{x}-{y-1}')
                f.seek(pos)
                f.write(data)
                f.flush()
            if len(candidates)>1:
                load(start,start+first.total_compressed_size)
                tickers=reader.read_row_group(i,columns=['ticker'],use_threads=False)
                if not pc.any(pc.equal(tickers['ticker'],'002130')).as_py():
                    continue
            load(start,stop)
            data=reader.read_row_group(i,use_threads=False)
            rows=data.filter(pc.equal(data['ticker'],'002130'))
            if len(rows):
                yield rows
                remaining-=len(rows)
                if remaining<=0:
                    return


def extract(entry):
    day=entry['trade_date']
    target=OUT/(day+'.parquet')
    n=entry['row_count']
    if target.exists() and pq.read_metadata(target).num_rows==n:
        return 'cached'
    pieces=[]
    with requests.Session() as session:
        for i in range(6):
            url=BASE+f'data/l2_trades/trade_date={day}/code_prefix=00/part-{i:05}.parquet'
            pieces.extend(part(session,url,n-sum(map(len,pieces))))
            if sum(map(len,pieces))>=n:
                break
    ticks=pa.concat_tables(pieces)
    if len(ticks)!=n or pc.count_distinct(ticks['tran_id']).as_py()!=n:
        raise ValueError(f'{len(ticks)}/{n} or duplicate trade IDs')
    tmp=target.with_suffix('.tmp')
    pq.write_table(ticks.sort_by([('time_s','ascending'),('tran_id','ascending')]),tmp,compression='zstd')
    tmp.replace(target)
    return n


def calendar():
    path=ROOT/'l2_trades.pq'
    if not path.exists():
        r=requests.get(BASE+'metadata/ticker_calendar.parquet',timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
    return pq.read_table(path,filters=[('ticker','=','002130')]).to_pylist()


def run(until=None):
    OUT.mkdir(exist_ok=True,parents=True)
    entries=calendar()
    if until is not None:
        entries=[row for row in entries if date.fromisoformat(row['trade_date'])<=until]
    errors=[]
    with ThreadPoolExecutor(6) as pool:
        futures={pool.submit(extract,e):e['trade_date'] for e in reversed(entries)}
        for future in as_completed(futures):
            day=futures[future]
            try:
                print(day,future.result(),flush=True)
            except Exception as exc:
                errors.append(day)
                print(day,'ERROR',type(exc).__name__,str(exc)[:160],flush=True)
    if errors:
        raise RuntimeError(f'{len(errors)} days incomplete')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--until', type=date.fromisoformat, help='Last allowed session, YYYY-MM-DD')
    run(parser.parse_args().until)
