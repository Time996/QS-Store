import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.accounts import Accounts, METHODS, allocation
from quantlab.crossmarket.book import Book
from quantlab.crossmarket.names import matched
from quantlab.signal_quality import sharpe
from tests.test_crossmarket_book import day


class AccountTests(unittest.TestCase):
    def test_equal_to_independent_serial_books(self):
        bank = Accounts(4, strategies=1)
        books = [Book(4, bank.cfg) for _ in range(4)]
        rng = np.random.default_rng(81)
        for i in range(80):
            target = rng.choice([.1,.5,.9,0.], (1,4)) if i%4 == 0 else None
            if i == 0:
                target = np.full((1,4), .5)
            d = day(i)
            d.buy[:] = rng.uniform(size=4) > .1
            d.sell[:] = rng.uniform(size=4) > .25
            d.execution[:] += rng.normal(0, .17, 4)
            d.mark[:] += rng.normal(0, .23, 4)
            d.adv[:] = rng.uniform(1.e7, 3.e8, 4)
            if i == 20:
                d.ratio[:] = [1.1, 1.045254, 1., 1.56]
            bank.step(d, target)
            for j,b in enumerate(books):
                b.step(d, None if target is None else {j: target[0,j]})
                self.assertAlmostEqual(b.previous, bank.nav[0,j], places=5)
                self.assertEqual(b.shares[j], bank.shares[0,j])
        stats = bank.summary(["a","b","c","d"], methods=("one",))
        np.testing.assert_allclose(stats.sharpe, [sharpe(b.result().ret) for b in books], rtol=1.e-7)

    def test_three_states_and_hysteresis(self):
        f = pd.DataFrame(dict(sid=[0,1,2], fusion=[.81,-.62,.3], network=[-.9,0,.9],
                              turnover_control=[0.,.95,-.7]))
        weight, memory = allocation(f, 4, np.zeros(4, bool))
        np.testing.assert_allclose(weight[METHODS.index("fusion")], [.9,.1,.5,0.])
        f.loc[1,"fusion"] = -.1
        w, memory = allocation(f, 4, memory)
        self.assertEqual(w[-1,1], .1)
        f.loc[1,"fusion"] = 0.
        w, _ = allocation(f, 4, memory)
        self.assertEqual(w[-1,1], .55)

    def test_first_entry_delisting_and_volume(self):
        bank = Accounts(4)
        bank.step(day())
        qty, _, _ = bank.step(day(1), np.full((len(METHODS),4), .5), np.array([0.,2000.,6000.,1.e7]))
        np.testing.assert_array_equal(qty[0,:3], [0,100,300])
        d = day(2)
        d.terminal[2] = True
        bank.step(d)
        bank.step(day(3))
        self.assertEqual(bank.days[2], 2)
        self.assertEqual(bank.days[1], 3)
        self.assertTrue((bank.shares[:,2] == 0).all())
        self.assertEqual(matched(bank.summary(["a","b","c","d"]), 3).names.min(), 3)


if __name__ == "__main__":
    unittest.main()
