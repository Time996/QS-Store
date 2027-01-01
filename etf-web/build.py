"""Build an offline ETF page using only the Python standard library."""
import json
from batch import market, diagnostic_batches, audit
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def extract(report):
    snapshot = report['snapshot']
    strategy = report['strategies']['etf_rotation']
    rows = [x for x in snapshot['candidates'] if x['asset_type'] == 'etf']
    curve = [[r[k] for k in ('date', 'strategy', 'benchmark')] for r in strategy['equity']]
    date = snapshot['date']
    if not rows or len(set(x['symbol'] for x in rows)) != len(rows):
        raise ValueError('缺少 ETF 或代码重复')
    if len(curve) < 2 or date != curve[-1][0] or date != report['meta']['as_of']:
        raise ValueError('快照与净值日期不一致')
    if any(a[0] >= b[0] for a, b in zip(curve, curve[1:])):
        raise ValueError('净值日期未严格递增')
    if any(not math.isfinite(n) or n <= 0 for _, *values in curve for n in values):
        raise ValueError('净值异常')
    for i, key in enumerate(('metrics', 'benchmark_metrics'), 1):
        if not math.isclose(curve[-1][i]/curve[0][i]-1, strategy[key]['full']['total_return'], abs_tol=1e-6):
            raise ValueError('累计收益与净值不一致')
    return dict(date=date, rows=rows, curve=curve, regime=snapshot['regime'],
                holdings=strategy['latest_holdings'], benchmark=report['meta']['benchmark_name'])


def render():
    source = ROOT.parent / 'reports/report_data.json'
    report = json.loads(source.read_text(encoding='utf-8-sig'))
    data = extract(report)
    data.update(market=market(source.parent, data['date']), factor_batches=diagnostic_batches(source.parent, report),
                audit=audit(source.parent, report['strategies']['etf_rotation']))
    data['study'] = json.loads((ROOT/'rotation.json').read_text(encoding='utf8'))
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    template = (ROOT / 'page.html.in').read_text(encoding='utf8')
    for name in ('desk.js', 'desk.css', 'desk.html'):
        template = template.replace('__'+name+'__', (ROOT/name).read_text(encoding='utf8'))
    return template.replace('__DATA__', raw.replace('<', r'\u003c'))


if __name__ == '__main__':
    (ROOT / 'index.html').write_text(render(), encoding='utf8')
