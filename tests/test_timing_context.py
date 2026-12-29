from datetime import date
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa

from quantlab.timing.context import MASK, add_batch, empty, features, roster_keys
from quantlab.timing.market_clock import additions, MEASURES
from quantlab.timing.neighbors import choose, correlations

DAY = date(2022,1,4)


def roster():
    return pd.DataFrame(dict(month="2022-01", first=pd.Timestamp(DAY), asof=pd.Timestamp("2021-12-31"),
                             code=["000001","600001"],kind=["peer","matched"]))


def grid(later=1500):
    # Two valid names. The target, a Beijing stock, and one lacking an active 09:45 are excluded.
    px = np.full((5,49),1000,np.int32)
    px[:2,3]=[1010,990]
    px[:2,5]=[1015,980]
    px[:2,6]=[1020,970]
    px[:,7:]=later
    diff = np.diff(px,axis=1,prepend=np.int32(0))
    return pa.record_batch({
        "symbol":["SZ000001","SH600001","SZ002130","BJ920010","SZ300001"],
        "date":pa.array([DAY]*5,type=pa.date32()),
        "traded_mask":pa.array([MASK+(int(later>2000)<<36)]*4+[MASK-8],type=pa.uint64()),
        "delta_fen":pa.FixedSizeListArray.from_arrays(pa.array(diff.ravel()),49)
    })


class PointInTimeBasket(unittest.TestCase):
    def test_constituents_require_prior_month_and_disjoint_membership(self):
        for invalid in [roster().assign(asof=pd.Timestamp("2022-01-03")),
                        roster().assign(code=["000001","000001"]),roster().assign(code=["002130","000002"])]:
            with self.assertRaises(ValueError):
                roster_keys(invalid,"002130",k=1)
        with self.assertRaises(ValueError):
            roster_keys(roster(),"002130",k=2)

    def test_clock_causality_and_inactive_bar(self):
        groups = roster_keys(roster(),"002130",k=1)
        a,b = empty(),empty()
        add_batch(a,grid(),groups,"002130")
        add_batch(b,grid(9000),groups,"002130")
        np.testing.assert_array_equal(a,b)
        day = features(a,pd.DatetimeIndex([DAY]),k=1).iloc[0]
        self.assertEqual(day.market_count,2)
        self.assertTrue(np.isnan(day.market_r25))  # Insufficient breadth must never be interpolated.
        self.assertAlmostEqual(day.peer_r25,.02)
        self.assertAlmostEqual(day.matched_r25,-.03)
        self.assertEqual(day.peer_up_run,1)
        self.assertEqual(day.matched_down_run,1)
        self.assertEqual(day.peer_up_tail,1)

    def test_batch_order_and_duplicate_defense(self):
        groups = roster_keys(roster(),"002130",k=1)
        x=grid()
        a,b=empty(),empty()
        add_batch(a,x,groups,"002130")
        add_batch(b,x.slice(1),groups,"002130")
        add_batch(b,x.slice(0,1),groups,"002130")
        np.testing.assert_array_equal(a,b)
        add_batch(b,x,groups,"002130")
        with self.assertRaises(ValueError):
            features(b,pd.DatetimeIndex([DAY]),k=1)

    def test_shape_matched_controls_have_no_future_input(self):
        rng = np.random.default_rng(39)
        x = pd.DataFrame({g+"_"+m:rng.normal(size=300)
                          for m in MEASURES for g in ["peer","matched","market"]})
        a = additions(x)
        x.iloc[200:] += 20
        b = additions(x)
        for key in a:
            self.assertEqual(a[key].shape,(300,18))
            np.testing.assert_array_equal(a[key][:200], b[key][:200])
        self.assertFalse(a["zero"].any())
        self.assertFalse(a["market"][:,9:].any())
        np.testing.assert_array_equal(a["matched"][:,:9],a["peer"][:,:9])
        self.assertFalse(np.array_equal(a["matched"][:,9:],a["peer"][:,9:]))

    def test_partial_history_st_and_anchor_exclusion(self):
        rng=np.random.default_rng(8)
        m=rng.normal(size=120)*.01
        r=rng.normal(size=(120,8))*.01 + m[:,None]
        r[:,1]=r[:,0]
        r[:40,2]=np.nan
        self.assertTrue(np.isnan(correlations(r,0)[2]))
        codes=pd.Index([f"{n:06d}" for n in range(8)])
        amounts=np.full_like(r,1e8)
        st=np.zeros_like(r)
        st[-1,3]=1
        chosen=choose(codes,codes[0],r,amounts,st,m,k=2)
        self.assertEqual(chosen.code.iloc[0],codes[1])
        self.assertEqual(chosen.code.nunique(),4)
        self.assertTrue(set(chosen.code).isdisjoint(codes[[0,2,3]]))
        self.assertIsNone(choose(codes,codes[0],r,amounts,st,m,k=3))
        with self.assertRaises(ValueError):
            choose(codes,codes[0],r[:119],amounts,st,m,k=1)
