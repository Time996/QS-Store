import json
import math
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from build import ROOT, extract
from batch import audit, indexed, market, diagnostics

root = ROOT.parent/'reports'
report = json.loads((root/'report_data.json').read_text(encoding='utf8'))
strategy = report['strategies']['etf_rotation']


class BatchTests(unittest.TestCase):
    def test_duplicate_or_stale(self):
        r = dict(symbol='510300', as_of='2026-12-22')
        with self.assertRaises(ValueError):
            indexed([r, r], r['as_of'])
        with self.assertRaises(ValueError):
            indexed([r], '2026-12-21')

    def test_coverage(self):
        meta = json.loads((root/'full_market_summary.json').read_text(encoding='utf-8-sig'))['meta']
        date = extract(report)['date']
        self.assertEqual(meta['as_of'], date)
        items = market(root, date)
        self.assertGreater(meta['n_etf_scored'], 0)
        self.assertEqual(len({r['code'] for r in items}), meta['n_etf_total'])
        self.assertEqual(sum(r['score'] is not None for r in items), meta['n_etf_scored'])

    def test_incorrect_market_count_is_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            meta = dict(as_of='2024-01-02', n_etf_total=2, n_etf_scored=1)
            (folder/'full_market_summary.json').write_text(json.dumps(dict(meta=meta)), encoding='utf8')
            for stem in ('full_market_universe', 'full_market_scores'):
                (folder/(stem+'.csv')).write_text('symbol,as_of\n510300,2024-01-02\n', encoding='utf8')
            with self.assertRaisesRegex(ValueError, '全市场覆盖'):
                market(folder, meta['as_of'])

    def test_archived_factor_dates(self):
        date = report['meta']['as_of']
        self.assertEqual(report['factor_ic']['end'], date)
        for stem in ('classic_factors', 'alpha101', 'alpha158'):
            archive = json.loads((root/(stem+'_library.json')).read_text(encoding='utf-8-sig'))
            if archive['meta']['evaluation']['end'] != date:
                with self.assertRaisesRegex(ValueError, '因子检验口径不一致 ' + stem):
                    diagnostics(root, report)
                return
        self.assertTrue(diagnostics(root, report))

    def test_correction(self):
        # A rolling archive can have different cutoffs. Use one fixed clock
        # to check Holm's denominator across all four sources independently.
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            meta = dict(start='2023-01-01', end='2024-01-02', frequency='weekly', horizon_days=5)
            summary = dict(meta=dict(as_of=meta['end']), factor_ic=meta)
            (folder/'factor_ic.csv').write_text(
                'label,asset_type,t_stat,mean_ic,ic_ir,positive_ratio,n_obs\n'
                'builtin,etf,3,0.1,0.2,0.5,40\n', encoding='utf8')
            for stem, t in zip(('classic_factors', 'alpha101', 'alpha158'), (-4, 3, 0)):
                row = dict(label=stem, asset_type='etf', t_stat=t, mean_ic=.1, ic_ir=.2,
                           positive_ratio=.5, n_obs=40)
                archive = dict(meta=dict(evaluation=meta),
                               ic_rows=[row, dict(row, asset_type='stock'), dict(row, t_stat=None)])
                (folder/(stem+'_library.json')).write_text(json.dumps(archive), encoding='utf8')
            rows = sorted(diagnostics(folder, summary), key=lambda r:r['p'])
            self.assertEqual([r['t'] for r in rows], [-4, 3, 3, 0])
            p4, p3 = (math.erfc(t/math.sqrt(2)) for t in (4, 3))
            for row, expected in zip(rows, [4*p4, 3*p3, 3*p3, 1.]):
                self.assertAlmostEqual(row['holm'], expected)

    def test_trade_change(self):
        s = deepcopy(strategy)
        s['trades'][0]['cost'] += 1
        with self.assertRaisesRegex(ValueError, '交易记录'):
            audit(root, s)

    def test_equity_change(self):
        s = deepcopy(strategy)
        s['equity'][100]['strategy'] += .01
        with self.assertRaisesRegex(ValueError, '净值与归档'):
            audit(root, s)


if __name__ == '__main__':
    unittest.main()
