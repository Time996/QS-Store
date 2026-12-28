import unittest
import pandas as pd
from quantlab.behavior import replay
from quantlab.behavior_test import evaluate, FACTORS


class BehaviorTests(unittest.TestCase):
    def test_partial_fill_cancel_refill(self):
        t = 6000000  # 09:40 Shanghai
        events = [(t,100,100,1,1,0),(t,101,100,-1,2,0),
                  (t+100,100,60,2,1,3),(t+200,100,20,1,4,0),
                  (t+300,0,40,0,1,0)]
        stats = replay(events,iter([]))
        self.assertAlmostEqual(stats["fast_cancel_skew"],-40/120)
        self.assertAlmostEqual(stats["refill_skew"],20/60)
        self.assertEqual(stats["active_flow"],-1)
        self.assertEqual(stats["overdraw"],0)

    def test_five_level_snapshot(self):
        t = 6000000
        events = [(t,100-i,200,1,i,0) for i in range(5)]
        events += [(t,101+i,100,-1,i+5,0) for i in range(5)]
        snap = (t,)+tuple(x for row in events for x in row[1:3])
        events.append((t+1,0,100,0,5,0))
        stats = replay(events,iter([snap]))
        self.assertEqual(stats["depth_match"],1)
        self.assertEqual(stats["best_match"],1)

    def test_limit_and_execution(self):
        prices = pd.DataFrame([(d,c,100 if c!='a' or d==0 else 110,1)
                              for d in range(3) for c in "abc"],
                              columns=["date","code","close","volume"])
        panel = pd.DataFrame(dict(date=0,code=list("abc"),**{k:[3,2,1] for k in FACTORS}))
        ledger = evaluate(panel,prices,1,.001)
        row = ledger.iloc[-1]
        self.assertEqual(row.entry,1)
        self.assertEqual(row.blocked,1)
        self.assertEqual(row.holdings,"b")
        self.assertAlmostEqual(row.net,-.001)
