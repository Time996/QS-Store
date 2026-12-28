"""Select only row groups covering 002130 from the published depth partitions."""
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryFile
import io
import time
import requests
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pandas as pd
from .public_sample import ROOT,DEPTH

BASE='https://huggingface.co/datasets/phields/'+DEPTH+'/'
DEST=ROOT/'depth_002130'


def read_range(url,interval):
    for attempt in range(3):
        try:
            with requests.get(url,headers={'Range':'bytes='+interval},timeout=45,stream=True) as r:
                r.raise_for_status()
                if r.status_code!=206:
                    raise ValueError('range unavailable')
                a,size = r.headers['Content-Range'].split('/')
                begin,end = map(int,a.split()[1].split('-'))
                if interval[0]!='-' and (begin,end)!=tuple(map(int,interval.split('-'))):
                    raise ValueError('range mismatch')
                buf=r.content
                if len(buf)!=end-begin+1:
                    raise ValueError('short range')
                return buf,int(size)
        except (requests.RequestException,ValueError):
            if attempt==2:
                raise
            time.sleep(1+attempt)


def select(url):
    tail,size=read_range(url,'-131072')
    length=int.from_bytes(tail[-8:-4],'little')+8
    if length>len(tail):
        tail,size=read_range(url,f'-{length}')
    meta=pq.read_metadata(io.BytesIO(tail))
    groups=[]
    with TemporaryFile() as f:
        f.write(b'PAR1')
        f.seek(size-len(tail))
        f.write(tail)
        for i in range(meta.num_row_groups):
            g=meta.row_group(i)
            s=g.column(0).statistics
            if s and not s.min<='002130'<=s.max:
                continue
            groups.append(i)
            cols=[g.column(j) for j in range(g.num_columns)]
            offsets=[c.dictionary_page_offset or c.data_page_offset for c in cols]
            start=min(offsets)
            stop=max(a+c.total_compressed_size for a,c in zip(offsets,cols))
            buf,_=read_range(url,f'{start}-{stop-1}')
            f.seek(start)
            f.write(buf)
        if not groups:
            return None
        f.seek(0)
        table=pq.ParquetFile(f).read_row_groups(groups,use_threads=False)
        return table.filter(pc.equal(table['ticker'],'002130')).to_pandas()


def fetch(task):
    day,kind,paths=task
    file=DEST/f'{day}_{kind}.parquet'
    if file.exists():
        return True
    try:
        if len(paths)==128:
            data=pd.read_parquet(io.BytesIO(requests.get(BASE+paths[2130%128],timeout=45).content))
            data=data[data.ticker=='002130']
        else:
            data=select(BASE+paths[2130%len(paths)])
        if data is None or data.empty:
            raise ValueError('missing ticker')
        if kind=='snapshots':
            tr=pq.read_table(ROOT/'002130'/f'{day}.parquet',columns=['volume']).to_pandas()
            if data.cumulative_volume.max()!=tr.volume.sum():
                raise ValueError('volume mismatch')
        data.to_parquet(file,index=False)
        print(day,kind,len(data),flush=True)
        return True
    except Exception as e:
        print(day,kind,'ERROR',str(e)[:160],flush=True)


def run():
    DEST.mkdir(exist_ok=True,parents=True)
    url='https://huggingface.co/api/datasets/phields/'+DEPTH.replace('/resolve/','/revision/')
    names=sorted(x['rfilename'] for x in requests.get(url,timeout=20).json()['siblings'])
    tasks=[]
    for day in sorted({x.split('trade_date=')[1][:10] for x in names if x.startswith('serving_v1/l2_snapshots/')}):
        if day>'2026-12-18' or not (ROOT/'002130'/f'{day}.parquet').exists():
            continue
        for kind in ['snapshots','orders']:
            paths=[x for x in names if x.startswith(f'serving_v1/l2_{kind}/trade_date={day}/code_prefix=00/')]
            if paths:
                print('plan',day,kind,len(paths),flush=True)
                tasks.append((day,kind,paths))
    with ThreadPoolExecutor(4) as pool:
        outcomes=list(pool.map(fetch,tasks))
    if not tasks or not all(outcomes):
        raise RuntimeError('incomplete depth download')
    audit()


def audit():
    rows=[]
    for path in sorted(DEST.glob('*_snapshots.parquet')):
        date=path.name[:10]
        if date>'2026-12-18':
            continue
        b=pd.read_parquet(path).sort_values('time_ms')
        o=pd.read_parquet(DEST/f'{date}_orders.parquet')
        t=pd.read_parquet(ROOT/'002130'/f'{date}.parquet')
        if not all(f.ticker.eq('002130').all() for f in [b,o,t]):
            raise ValueError('invalid symbol')
        rows.append(dict(date=date,snapshots=len(b),trades=len(t),orders=len(o),
            adds=o.event_type.eq('ADD').sum(),cancels=o.event_type.eq('CANCEL').sum(),
            volume=t.volume.sum(),snapshot_volume=b.cumulative_volume.iloc[-1],
            snapshot_count=b.trade_count.iloc[-1],duplicate_time=b.time_ms.duplicated().sum()))
    result=pd.DataFrame(rows)
    if not result.volume.eq(result.snapshot_volume).all():
        raise ValueError('snapshot volume mismatch')
    report=ROOT.parents[2]/'reports'/'evidence'
    report.mkdir(exist_ok=True,parents=True)
    result.to_csv(report/'coverage.csv',index=False)
    print(result.sum(numeric_only=True))
    print('matching trade counts',result.trades.eq(result.snapshot_count).sum())


if __name__=='__main__':
    run()
