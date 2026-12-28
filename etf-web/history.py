"""Local ETF NAV database and dated, descriptive portfolio disclosures."""
import json
import re
import sqlite3
import pandas as pd
from fetch_nav import CACHE, codes, ROOT

END='2026-12-10'
OUT=ROOT/'etf-web'
DB=CACHE/'history.sqlite'


def field(text,key):
    match=re.search(r'var\s+'+key+r'\s*=\s*',text)
    if not match:
        raise ValueError(key)
    return json.JSONDecoder().raw_decode(text[match.end():])[0]


def holdings(text):
    section=text.split("id='position_shares'",1)[-1].split('</li>',1)[0]
    date=re.search(r'持仓截止日期[:：]\s*([\d-]+)',section)
    if not date or date[1]>END:
        return None
    rows=re.findall(r"""unify/r/\d+\.(\d{6})" title="([^"]+)">[^<]+</a>\s*</td>\s*<td class="alignRight bold">([\d.]+)%""",section)
    if not rows or len(set(x[0] for x in rows))!=len(rows):
        return None
    weights=[[code,name,float(v)] for code,name,v in rows]
    total=re.search(r'sum-num.>([\d.]+)%',section)
    if not total or abs(sum(r[2] for r in weights)-float(total[1]))>.1:
        return None
    return dict(date=date[1],stocks=weights)


def parse(code):
    text=(CACHE/(code+'.js')).read_text()
    if field(text,'fS_code')!=code:
        raise ValueError(code)
    raw=pd.DataFrame(field(text,'Data_netWorthTrend'))
    dates=(pd.to_datetime(raw.x,unit='ms',utc=True)+pd.Timedelta(hours=8)).dt.strftime('%Y-%m-%d')
    frame=pd.DataFrame(dict(date=dates, code=code, nav=raw.y, ret=raw.equityReturn/100))
    frame=frame[frame.date.between('2020-01-01',END)]
    if frame.date.duplicated().any() or not frame.date.is_monotonic_increasing or (frame.nav<=0).any():
        raise ValueError(code)
    flow=field(text,'Data_buySedemption')
    series={x['name']:x['data'] for x in flow['series']}
    quarters=[]
    for i,date in enumerate(flow['categories']):
        if date<=END:
            values=[series[k][i] for k in ('期间申购','期间赎回','总份额')]
            if all(isinstance(v,(int,float)) for v in values):
                quarters.append([date,*values])
    path=CACHE/(code+'.html')
    details=holdings(path.read_text()) if path.exists() else None
    return frame,dict(code=code,name=field(text,'fS_name'),quarters=quarters,holdings=details)


def build():
    frames,info=zip(*(parse(code) for code in codes()))
    f=pd.concat(frames,ignore_index=True)
    print(f.shape,f.isna().sum(),f.ret.abs().max(),f.date.max())
    print(f.loc[f.ret.abs()>.12].head())
    print('holdings',sum(bool(x['holdings']) for x in info))
    with sqlite3.connect(DB) as db:
        f.to_sql('daily',db,index=False,if_exists='replace')
        db.execute('create unique index daily_key on daily(code,date)')
        pd.DataFrame([dict(code=x['code'],payload=json.dumps(x,ensure_ascii=False)) for x in info]).to_sql(
            'disclosures',db,index=False,if_exists='replace')


if __name__=='__main__':
    build()
