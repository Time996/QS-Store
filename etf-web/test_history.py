import unittest
from history import field, holdings


class HistoryTest(unittest.TestCase):
    def test_json_only(self):
        self.assertEqual(field('var nav = [1,2];ignored()', 'nav'), [1,2])
        with self.assertRaises(ValueError):
            field('var nav = run()', 'nav')

    def test_holdings(self):
        html = """id='position_shares'><a href="//quote.eastmoney.com/unify/r/0.300308" title="中际旭创">中际旭创</a>
        </td><td class="alignRight bold">3.56%</td><span class="sum-num">3.56%</span>持仓截止日期: 2026-09-30</li>"""
        self.assertEqual(holdings(html)['stocks'][0][0], '300308')
        self.assertIsNone(holdings(html.replace('3.56','5.56',1)))
        self.assertIsNone(holdings(html.replace('09-30','12-31')))


if __name__=='__main__':
    unittest.main()
