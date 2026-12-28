"""Join archived ETF snapshots and reconcile the rotation ledger."""
import csv
import json
import math
from collections import Counter


def records(root, stem):
    with (root / (stem + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
        return [r for r in csv.DictReader(stream) if r.get('asset_type', 'etf') == 'etf']


def number(value):
    if value in ('', None):
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('非有限数值')
    return value


def indexed(rows, date):
    result = {}
    for r in rows:
        code = r['symbol']
        if not code or code in result or r['as_of'] != date:
            raise ValueError(f'重复代码、空代码或日期不一致 {code}')
        result[code] = r
    return result


def market(root, date):
    universe = indexed(records(root, 'full_market_universe'), date)
    deep = indexed(records(root, 'full_market_scores'), date)
    meta = json.loads((root/'full_market_summary.json').read_text(encoding='utf-8-sig'))['meta']
    if (not deep.keys() <= universe.keys() or meta['as_of'] != date or
            (len(universe), len(deep)) != (meta['n_etf_total'], meta['n_etf_scored'])):
        raise ValueError('全市场覆盖数量或日期异常')
    result = []
    for code, r in universe.items():
        score = deep.get(code, {})
        factors = json.loads(score.get('factors_json') or '{}')
        group = r['asset_class'].replace('excluded_', '').replace('a_equity', 'A股权益')
        result.append(dict(code=code, name=r['name'], group=group, exchange=r['exchange'],
                           price=number(r['price']), change=number(r['pct_chg']),
                           amount=number(r['amount_cny']), score=number(score.get('composite')),
                           trend=number(score.get('trend')), risk=number(score.get('risk')),
                           **{k: number(factors.get(k, {}).get('raw')) for k in
                              ('ret_20', 'ret_60', 'ret_120', 'vol_60', 'max_drawdown_120')}))
    return result


def diagnostics(root, report):
    result = []
    for stem, family in [('factor', '内置'), ('classic_factors', '经典'),
                         ('alpha101', 'Alpha101'), ('alpha158', 'Alpha158')]:
        if stem == 'factor':
            meta = report['factor_ic']
            entries = records(root, 'factor_ic')
        else:
            archive = json.loads((root/(stem+'_library.json')).read_text(encoding='utf-8-sig'))
            meta = archive['meta']['evaluation']
            entries = [x for x in archive['ic_rows'] if x['asset_type']=='etf']
        if (meta['end'] != report['meta']['as_of'] or meta['horizon_days'] != 5
                or not meta['frequency'].startswith('weekly')):
            raise ValueError('因子检验口径不一致 ' + stem)
        for r in entries:
            t = number(r['t_stat'])
            if t is None:
                continue
            result.append(dict(name=r.get('label') or r.get('name') or r['code'], family=family,
                               ic=number(r['mean_ic']), ir=number(r['ic_ir']), t=t,
                               ratio=number(r['positive_ratio']), n=int(r['n_obs']),
                               p=math.erfc(abs(t)/math.sqrt(2))))
    ceiling = 0
    for i, row in enumerate(sorted(result, key=lambda r: r['p'])):
        ceiling = max(ceiling, min(1, (len(result)-i)*row['p']))
        row['holm'] = ceiling
    return result


def audit(root, strategy):
    equity = records(root, 'backtest_etf_rotation_equity')
    curve = strategy['equity']
    if len(equity) != len(curve) or not equity:
        raise ValueError('净值长度不一致')
    for x, y in zip(equity, curve):
        if x['date'] != y['date'] or any(not math.isclose(float(x[k]), y[k], abs_tol=1e-10)
                                         for k in ('strategy', 'benchmark', 'exposure', 'drawdown')):
            raise ValueError('净值与归档不一致 ' + x['date'])
    trades = records(root, 'backtest_etf_rotation_trades')
    def signature(r):
        return (r['date'], r['signal_date'], r['symbol'], r['side'],
                round(float(r['trade_value']), 6), round(float(r['cost']), 6))
    if Counter(map(signature, trades)) != Counter(map(signature, strategy['trades'])):
        raise ValueError('交易记录不一致')
    summary = strategy['summary']
    if len(trades) != summary['trades'] or not math.isclose(
            sum(float(r['cost']) for r in trades), summary['total_cost'], abs_tol=.01):
        raise ValueError('交易成本异常')
    days = {r['date'] for r in curve}
    if any(r['date'] not in days or r['date'] <= r['signal_date'] for r in trades):
        raise ValueError('执行日期异常')
    returns = [r for r in records(root, 'backtest_summary') if r['strategy']=='etf_rotation'
               and r['period']=='full' and r['series']=='strategy']
    if len(returns)!=1 or not math.isclose(float(returns[0]['total_return']),
                                            curve[-1]['strategy']/curve[0]['strategy']-1, abs_tol=1e-8):
        raise ValueError('回测汇总与序列不符')
    return dict(days=len(days), cost=summary['total_cost'], trades=len(trades),
                ledger=[[r['date'], r['symbol'], r['name'], r['side'], float(r['trade_value']),
                         float(r['cost']), r['signal_date']] for r in trades])
