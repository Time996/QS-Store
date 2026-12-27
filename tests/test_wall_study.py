import unittest
import numpy as np
import pandas as pd
from quantlab.wall_study import daily, signals, simulate, FACTORS


class WallStudyTests(unittest.TestCase):
    def test_same_order_and_auction(self):
        f=pd.DataFrame(dict(time_s=[34200,34200,34201,34202,52201,53820],
            tran_id=range(6),price_x10000=[100000]*6,volume=[30000,30000,100,200,500,80000],
            buy_order_id=[1,1,2,3,4,5],sale_order_id=[8,9,10,11,12,13],side=list('BBBBSS')))
        r=daily(f)
        self.assertEqual(r['large_orders'],1)
        self.assertEqual(r['large_flow'],1)
        self.assertEqual(r['runs'],1)
        self.assertEqual(r['late_flow'],-1)

    def test_past_only(self):
        dates=pd.bdate_range('2026-04-01',periods=45).strftime('%Y-%m-%d')
        df=pd.DataFrame({k:np.arange(45) for k in FACTORS},index=dates)
        a=signals(df)
        self.assertEqual(a.combined.notna().sum(),5)
        self.assertEqual(a.combined.iloc[40],1)
        df.iloc[42:]=-10
        pd.testing.assert_frame_equal(signals(df).iloc[:42],a.iloc[:42])

    def test_real_calendar_and_nonoverlap(self):
        dates=pd.bdate_range('2026-09-01',periods=9).strftime('%Y-%m-%d')
        prices=pd.DataFrame({'close':[100,101,102,103,104,105,106,107,108]},index=dates)
        score=pd.Series(1.,index=dates[[0,2,4,8]])
        trades=simulate(prices,score,3,.001,dates[0],dates[-1])
        self.assertEqual(len(trades),2)
        self.assertEqual(trades[0]['entry'],dates[1])
        self.assertEqual(trades[0]['exit'],dates[4])
        self.assertAlmostEqual(trades[0]['net'],104/101*.999/1.001-1)

    def test_limit_block(self):
        dates=pd.bdate_range('2026-09-01',periods=5).strftime('%Y-%m-%d')
        prices=pd.DataFrame({'close':[10,11,11,9.9,10]},index=dates)
        trades=simulate(prices,pd.Series(1.,index=dates[:2]),1,.001,dates[0],dates[-1])
        self.assertEqual(len(trades),1)
        self.assertEqual(trades[0]['exit'],dates[4])

    def test_equity_matches_trades_even_with_reentry(self):
        from quantlab.wall_study import mark_to_market
        dates=pd.bdate_range('2026-09-01',periods=5).strftime('%Y-%m-%d')
        prices=pd.DataFrame({'close':[10,10.1,10.3,10.2,10.4]},index=dates)
        trades=simulate(prices,pd.Series(1.,index=dates),1,.001,dates[0],dates[-1])
        equity,drawdown,held=mark_to_market(prices.close,trades,.001)
        self.assertEqual(held,3)
        self.assertLess(drawdown,0)
        self.assertAlmostEqual(equity.iloc[-1],np.prod([1+t['net'] for t in trades]))
