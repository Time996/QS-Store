import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from batch import diagnostic_batches, diagnostics


class FactorBatchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.meta = dict(start='2022-01-03', end='2024-03-29', frequency='weekly', horizon_days=5)
        builtin = dict(label='builtin', asset_type='etf', t_stat=3, mean_ic=.1,
                       ic_ir=.2, positive_ratio=.5, n_obs=40)
        self.report = dict(meta=dict(as_of=self.meta['end']),
                           factor_ic=dict(self.meta, rows=[builtin], factor_rows=[]))
        (self.root/'factor_ic.csv').write_text(
            'label,asset_type,t_stat,mean_ic,ic_ir,positive_ratio,n_obs\n'
            'builtin,etf,3,0.1,0.2,0.5,40\n', encoding='utf8')
        for stem in ('classic_factors', 'alpha101', 'alpha158'):
            self.library(stem, end='2024-02-29')

    def library(self, stem, **changes):
        row = dict(label=stem, asset_type='etf', t_stat=3, mean_ic=.1, ic_ir=.2,
                   positive_ratio=.5, n_obs=40)
        archive = dict(meta=dict(evaluation=dict(self.meta, **changes)), ic_rows=[row])
        (self.root/(stem+'_library.json')).write_text(json.dumps(archive), encoding='utf8')

    def test_separate_intervals_only(self):
        with self.assertRaisesRegex(ValueError, 'classic_factors'):
            diagnostics(self.root, self.report)
        periods = diagnostic_batches(self.root, self.report)
        self.assertEqual([(b['end'], len(b['rows'])) for b in periods],
                         [('2024-03-29', 1), ('2024-02-29', 3)])
        for n, batch in zip((1, 3), periods):
            for r in batch['rows']:
                self.assertAlmostEqual(r['holm'], n*r['p'])

    def test_start_date_is_part_of_the_period(self):
        self.library('classic_factors', start='2023-01-03')
        self.assertEqual(len(diagnostic_batches(self.root, self.report)), 3)
        with self.assertRaisesRegex(ValueError, 'classic_factors'):
            diagnostics(self.root, self.report)

    def test_undated_csv_must_agree_with_dated_snapshot(self):
        self.report['factor_ic']['rows'][0]['n_obs'] -= 1
        with self.assertRaisesRegex(ValueError, '内置因子统计与快照不一致'):
            diagnostic_batches(self.root, self.report)

    def test_bad_archive_must_not_become_a_new_batch(self):
        for change in (dict(end='2024-04-30'), dict(start='2025-07-01'),
                       dict(horizon_days=10), dict(frequency='daily')):
            with self.subTest(change=change):
                self.library('alpha101', **change)
                with self.assertRaisesRegex(ValueError, 'alpha101'):
                    diagnostic_batches(self.root, self.report)
        self.report['meta']['as_of'] = '2024-04-30'
        with self.assertRaisesRegex(ValueError, '不一致 factor'):
            diagnostic_batches(self.root, self.report)


if __name__ == '__main__':
    unittest.main()
