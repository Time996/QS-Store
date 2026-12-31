import unittest

import pandas as pd

from quantlab.wealth.dashboard import render_page
from quantlab.wealth.contracts import layer_status


class DashboardTests(unittest.TestCase):
    def test_render_page_contains_required_sections(self):
        monthly = pd.DataFrame([
            {"ym": "2025-01", "date": "2025-01-31", "hhi_mcap": 0.03, "hhi_mcap_pct36": 0.5, "hhi_mcap_state": "mid",
             "hhi_mcap_d1": 0.01, "hhi_mcap_d3": 0.02, "hhi_mcap_watch_down": False, "hhi_mcap_confirmed_down": False,
             "hhi_amt20": 0.02, "hhi_amt20_pct36": 0.4, "hhi_amt20_state": "mid", "hhi_amt20_d1": 0.0,
             "hhi_amt20_d3": 0.01, "hhi_amt20_watch_down": False, "hhi_amt20_confirmed_down": False,
             "top1_industry": "银行", "top1_mcap": 0.1, "cr3_mcap": 0.2, "top1_amt20_industry": "电子",
             "top1_mcap_changed": False, "top1_ret_changed": True, "ret_rank_corr_1m": 0.1, "top3_mcap_turnover": 0.1},
            {"ym": "2025-02", "date": "2025-02-28", "hhi_mcap": 0.031, "hhi_mcap_pct36": 0.9, "hhi_mcap_state": "high",
             "hhi_mcap_d1": 0.01, "hhi_mcap_d3": 0.03, "hhi_mcap_watch_down": False, "hhi_mcap_confirmed_down": False,
             "hhi_amt20": 0.021, "hhi_amt20_pct36": 0.85, "hhi_amt20_state": "high", "hhi_amt20_d1": 0.01,
             "hhi_amt20_d3": 0.02, "hhi_amt20_watch_down": False, "hhi_amt20_confirmed_down": False,
             "top1_industry": "银行", "top1_mcap": 0.1, "cr3_mcap": 0.2, "top1_amt20_industry": "电子",
             "top1_mcap_changed": False, "top1_ret_changed": True, "ret_rank_corr_1m": 0.1, "top3_mcap_turnover": 0.1},
        ])
        breadth = pd.DataFrame([
            {"ym": "2025-01", "ret_cw": 0.01, "ret_ew": 0.0, "median_ret": -0.01, "up_ratio": 0.4,
             "top10_contrib": 0.001, "top10_share": 0.1, "partial": False},
            {"ym": "2025-02", "ret_cw": 0.02, "ret_ew": 0.01, "median_ret": 0.0, "up_ratio": 0.5,
             "top10_contrib": 0.002, "top10_share": 0.1, "partial": False},
        ])
        industry = pd.DataFrame([
            {"ym": "2025-02", "industry": "银行", "w_mcap": 0.2, "w_amt": 0.1, "ret": 0.01, "n": 40},
            {"ym": "2025-02", "industry": "电子", "w_mcap": 0.1, "w_amt": 0.3, "ret": -0.02, "n": 100},
        ])
        status = layer_status()
        html = render_page(monthly, breadth, industry, None, status)
        for text in ["财富结构与制度风险评价台", "HHI_mcap", "股权风险溢价", "投资者实际收益", "参考架构与前沿文献", "不进 alpha 因子库"]:
            self.assertIn(text, html)
        self.assertIn("<svg", html)


if __name__ == "__main__":
    unittest.main()
