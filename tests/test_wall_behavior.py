import unittest
import pandas as pd
import numpy as np
from quantlab.wall_behavior import account, decisions, classify, LABELS


class TestPositions(unittest.TestCase):
    def test_hold_and_fees(self):
        px=pd.Series([10.,10.,10.5,10.2,10.],index=list('abcde'))
        log=account(px,{'a':.25,'c':-.5,'d':-.25})
        self.assertAlmostEqual(log.actual.iloc[0],.75)
        self.assertEqual(log.trade.iloc[1],0)
        self.assertAlmostEqual(log.actual.iloc[2],.25)
        self.assertAlmostEqual(log.actual.iloc[3],0)
        np.testing.assert_allclose(log.nav,log.cash+log.units*log.price)

    def test_blocked_both_sides(self):
        px=pd.Series([10.,10.,11.,9.9])
        log=account(px,{1:.25,2:-.25})
        self.assertEqual(log.blocked.tolist(),[False,True,True])
        self.assertAlmostEqual(log.units.iloc[0],log.units.iloc[-1])

    def test_memory(self):
        counts=pd.DataFrame(0.,index=range(6),columns=LABELS)
        counts.iloc[:3,[0,3]]=1
        counts.iloc[4]=np.nan
        counts.iloc[5,1]=1
        self.assertEqual(decisions(counts).delta.tolist(),[0,0,.5,0,0,0])

    def test_confirm_before_close(self):
        df=pd.DataFrame(dict(amount=[1,3,2],flow=[0,.4,-.3],open=[10]*3,
            low=[9.9]*3,high=[10,10.3,10.3],close=[10,10.2,9.9]),
            index=pd.MultiIndex.from_tuples([(0,0),(0,1),(0,2)]))
        self.assertEqual(classify(df)['上破回落'],1)
        df.index=pd.MultiIndex.from_tuples([(0,0),(0,1),(0,3)])
        self.assertEqual(classify(df)['上破回落'],0)
