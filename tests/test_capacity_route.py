import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.book import Book
from quantlab.crossmarket.capacity import experiments
from quantlab.crossmarket.capacity_audit import reconcile
from quantlab.crossmarket.route import Route
from quantlab.timing.execution import Assumptions, cost
from tests.test_crossmarket_book import day


def route(q, price=None):
    q = np.array(q, dtype=int)
    p = np.full(q.shape, 10.) if price is None else np.asarray(price,dtype=float)
    return Route(tuple(range(606,606+q.shape[1])),p,q,q>0,q>0)


class MinuteExecutionTests(unittest.TestCase):
    def test_no_credit_from_future_sale(self):
        b = Book(2,Assumptions(capital=10000,band=0.))
        b.shares[0], b.cash = 1000, 0.
        # The buy only has a market at minute one. Sale happens later.
        b.step(day(n=2), {1:.99}, record=True, router=route([[0,20000],[30000,0]]))
        self.assertTrue((b.shares == 0).all())
        self.assertEqual(b.children[0][2],607)
        self.assertEqual(b.rows[0]["blocked_buy"],1)
        self.assertGreater(b.cash,9000)

    def test_daily_budget_not_reused_and_price_does_not_resize(self):
        b = Book(1,Assumptions(capital=20000,band=0.))
        d = day(n=1)
        d.adv[0] = 500000.
        b.step(d,{0:.8},record=True,router=route([[6000,6000,6000]]))
        self.assertEqual(b.shares[0],500)
        self.assertEqual([t[4] for t in b.children],[300,200])
        self.assertEqual(b.trades[0][2],1600)
        self.assertAlmostEqual(b.rows[0]["fee"],sum(cost(z,500000.,5,b.cfg) for z in (3000,2000)))
        self.assertEqual(b.rows[0]["partial"],1)
        c = Book(1,Assumptions(capital=20000,band=0.))
        c.step(day(n=1),{0:.5},record=True,router=route([[40000]],[[9.2]]))
        self.assertEqual(c.shares[0],1000)
        self.assertAlmostEqual(c.rows[0]["buy_done"],10000)
        self.assertAlmostEqual(c.trades[0][-2],9200)

    def test_blocked_then_unlocked_and_odd_lot(self):
        b = Book(1)
        b.shares[0], b.cash = 137, 9000.
        tape = route([[6000,2000,800]])
        tape.sales[0,0] = False
        b.step(day(n=1),{},record=True,router=tape)
        self.assertEqual([t[4] for t in b.children],[-100,-37])
        self.assertFalse(b.pending)
        self.assertAlmostEqual(b.rows[0]["peak_participation"],.05)

    def test_cost_and_retry_without_reversing(self):
        b = Book(1,Assumptions(capital=2000,band=0.))
        b.step(day(n=1),{0:1.},router=route([[12000]]))
        self.assertEqual(b.shares[0],100)
        b.step(day(1,n=1),{},router=route([[1000]]))
        self.assertEqual(b.pending,{0})
        b.step(day(2,n=1),router=route([[2000]]))
        self.assertFalse(b.pending)
        self.assertAlmostEqual(b.cash+b.result().fee.sum(),2000)

    def test_auditor_catches_funding_and_tape_errors(self):
        one = dict(date="2020-01-01",model="x")
        fills = pd.DataFrame([dict(**one,minute=606,sid=0,order=100,filled=100,value=1000.,fee=5.),
                              dict(**one,minute=607,sid=1,order=-100,filled=-100,value=-1100.,fee=5.)])
        curves = pd.DataFrame([dict(**one,cash=110.)])
        with self.assertRaises(ArithmeticError):
            reconcile(fills,curves)
        with self.assertRaises(ValueError):
            reconcile(fills.iloc[::-1],curves)
        with self.assertRaises(ValueError):
            reconcile(pd.concat([fills,fills]),curves)

    def test_scenario_key_uniqueness(self):
        keys = [s.key for s in experiments()]
        self.assertEqual(len(keys),68)
        self.assertEqual(len(keys),len(set(keys)))
