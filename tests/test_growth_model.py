import unittest

import numpy as np
import pandas as pd
import torch

from quantlab.timing.growth_model import Allocator, EXPERTS, PROXY_RATE, fit, loss, net_proxy, walk
from quantlab.timing.growth_signals import observe
from tests.test_growth_signals import panel


class GrowthTrainingTests(unittest.TestCase):
    def test_test_year_prices_never_enter_annual_fit(self):
        d, market = panel()
        state = observe(d, market)
        start = "2015-01-01"
        dates = d.loc[start:].index
        original, audit = walk(d, state, start, seeds=(19,), epochs=2)
        self.assertEqual(audit.fits.iloc[0], 1)
        self.assertGreater(audit.train.iloc[0], 500)
        self.assertEqual(pd.Timestamp(audit.label_end.iloc[0]).year, 2014)
        self.assertEqual(audit.forecasts.iloc[0], len(dates))
        self.assertTrue(original.weight.between(0, 1).all())
        np.testing.assert_allclose(original.filter(like="mix_").sum(axis=1), 1., atol=1.e-6)
        expected = (original.filter(like="mix_").to_numpy() * state.experts.loc[dates].to_numpy()).sum(axis=1)
        np.testing.assert_allclose(original.weight, expected, atol=1.e-6)
        # 10:06 is never part of a 10:00 observation, even on the last forecast date.
        d.loc[dates, "px606"] *= np.linspace(.5, 3., len(dates))
        test, updated = walk(d, observe(d, market), start, seeds=(19,), epochs=2)
        pd.testing.assert_frame_equal(test, original, check_exact=True)
        pd.testing.assert_frame_equal(updated, audit, check_exact=True)

    def test_insufficient_history_keeps_denominator_and_marks_neutral_fallback(self):
        d, market = panel(190)
        d.loc[d.index[-3], "coverage"] = 29
        signal, audit = walk(d, observe(d, market), d.index[0], seeds=(19,), epochs=1)
        self.assertEqual(len(signal), len(d))
        self.assertEqual(audit.fits.sum(), 0)
        self.assertEqual(audit.fallback_days.sum(), signal.weight.count())
        self.assertTrue(signal.weight.dropna().eq(.5).all())
        self.assertTrue(signal.mix_half.dropna().eq(1.).all())
        self.assertTrue(np.isnan(signal.weight.iloc[-3]))
        with self.assertRaises(ValueError):
            walk(d, observe(d, market), "2020-01-01")

    def test_growth_proxy_ignores_nonadjacent_training_rows(self):
        weight = torch.tensor([.2, .35, .5], dtype=torch.float64)
        moves = torch.tensor([.02, .03, -.45], dtype=torch.float64)
        positions = torch.tensor([0, 1, 4])
        result = net_proxy(weight, moves, positions)
        restored = .2 * 1.02 / (1. + .2 * .02)
        self.assertAlmostEqual(result.item(), .35 * .03 - PROXY_RATE * abs(.35 - restored))
        with self.assertRaises(ValueError):
            loss(torch.zeros((3, 3)), torch.zeros((3, 3)), weight, moves, positions * 2)

    def test_joint_loss_trains_both_heads_and_rejects_label_overlap(self):
        torch.manual_seed(4)
        model = Allocator(5)
        x = torch.randn(30, 5)
        actions = torch.rand(30, len(EXPERTS))
        truth = torch.randn(30, 3)
        move = .02 * torch.randn(30)
        pred, weight, gates = model(x, actions)
        np.testing.assert_allclose(gates.detach().sum(dim=1), np.ones(30), atol=1.e-6)
        loss(pred, truth, weight, move, torch.arange(30)).backward()
        for head in (model.labels, model.router, model.shared[0]):
            self.assertGreater(head.weight.grad.abs().sum().item(), 0.)
        with self.assertRaises(ValueError):
            fit(x, actions, truth, move, np.arange(7), np.arange(26, 30), 19, 1)
