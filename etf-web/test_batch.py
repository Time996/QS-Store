import json
import unittest
from copy import deepcopy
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
        items = market(root, extract(report)['date'])
        self.assertEqual(len(items), 1755)
        self.assertEqual(sum(r['score'] is not None for r in items), 85)

    def test_correction(self):
        rows = sorted(diagnostics(root, report), key=lambda r:r['p'])
        self.assertEqual(len(rows), 201)
        self.assertAlmostEqual(rows[0]['holm'], rows[0]['p']*len(rows))
        self.assertTrue(all(a['holm']<=b['holm']<=1 for a,b in zip(rows,rows[1:])))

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
